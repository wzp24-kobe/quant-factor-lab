"""因子有效性检验与分层回测。

流程
----
1. 在每月最后一个交易日冻结因子值；
2. 用「下一持有期」的真实收益做标签；
3. 计算 Rank IC 序列，得到 IC 均值 / ICIR / t 值；
4. 按因子值分 5 层，等权持有，检验单调性并构造多空组合；
5. 输出净值曲线与绩效指标。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from scipy import stats

from .config import ANNUAL_TRADING_DAYS, MIN_STOCKS_PER_DATE, N_QUANTILES, RISK_FREE_RATE

log = logging.getLogger(__name__)


def forward_returns(ret_panel: pd.DataFrame, rebal_dates) -> pd.DataFrame:
    """每个调仓日对应的「下一期」个股累计收益。"""
    rebal = pd.DatetimeIndex(sorted(rebal_dates))
    out = {}
    for i in range(len(rebal) - 1):
        t0, t1 = rebal[i], rebal[i + 1]
        seg = ret_panel.loc[(ret_panel.index > t0) & (ret_panel.index <= t1)]
        if seg.empty:
            continue
        out[t0] = (1 + seg.fillna(0.0)).prod() - 1
    return pd.DataFrame(out).T


def factor_ic(factor_panel: pd.DataFrame, fwd: pd.DataFrame, rebal_dates) -> pd.Series:
    """逐期 Rank IC（Spearman）。"""
    ics = {}
    for t in fwd.index:
        if t not in factor_panel.index:
            continue
        f = factor_panel.loc[t].dropna()
        r = fwd.loc[t].dropna()
        common = f.index.intersection(r.index)
        if len(common) < MIN_STOCKS_PER_DATE:
            continue
        ic, _ = stats.spearmanr(f.loc[common], r.loc[common])
        if not np.isnan(ic):
            ics[t] = ic
    return pd.Series(ics, name="ic").sort_index()


def ic_summary(ic: pd.Series) -> dict:
    n = len(ic)
    mean, sd = ic.mean(), ic.std()
    icir = mean / sd if sd else np.nan
    return {
        "期数": n,
        "IC均值": mean,
        "IC标准差": sd,
        "ICIR": icir,
        "t值": icir * np.sqrt(n) if sd else np.nan,
        "IC>0占比": (ic > 0).mean(),
    }


def quantile_backtest(
    factor_panel: pd.DataFrame,
    fwd: pd.DataFrame,
    n_quantiles: int = N_QUANTILES,
    agg: str = "mean",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """分层回测。

    参数
    ----
    agg : {"mean", "median"}
        组内收益聚合方式。等权均值会被组内极端个股（单月翻倍）主导，
        中位数口径用于稳健性检验，两者结合才能判断因子是"真有效"
        还是"靠几只暴涨股撑起来的"。

    返回
    ----
    group_ret : index=调仓日, columns=Q1..Qn（Qn 为因子值最高层）
    detail    : 每层持仓只数，用于诊断
    """
    dates = sorted(set(factor_panel.index) & set(fwd.index))
    rows, counts = {}, {}
    for t in dates:
        f = factor_panel.loc[t].dropna()
        r = fwd.loc[t].dropna()
        common = f.index.intersection(r.index)
        if len(common) < MIN_STOCKS_PER_DATE:
            continue
        f, r = f.loc[common], r.loc[common]
        # rank + 等频分层，避免 qcut 在重复值上报错
        ranks = f.rank(method="first")
        groups = pd.qcut(ranks, n_quantiles, labels=[f"Q{i+1}" for i in range(n_quantiles)])
        row, cnt = {}, {}
        for g in groups.cat.categories:
            mask = groups == g
            vals = r[mask]
            row[g] = vals.mean() if agg == "mean" else vals.median()
            cnt[g] = int(mask.sum())
        rows[t] = row
        counts[t] = cnt

    group_ret = pd.DataFrame(rows).T.sort_index()
    detail = pd.DataFrame(counts).T.sort_index()
    group_ret.index.name = "date"
    detail.index.name = "date"
    return group_ret, detail


def long_short_series(group_ret: pd.DataFrame) -> pd.Series:
    """多空组合：最高层 - 最低层，月度收益。"""
    hi, lo = group_ret.columns[-1], group_ret.columns[0]
    ls = group_ret[hi] - group_ret[lo]
    ls.name = "long_short"
    return ls


def nav_from_returns(r: pd.Series) -> pd.Series:
    return (1 + r.fillna(0)).cumprod()


def max_drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def perf_stats(r: pd.Series, periods_per_year: int = 12, rf: float = RISK_FREE_RATE) -> dict:
    """月频收益序列的绩效指标。"""
    r = r.dropna()
    if r.empty:
        return {}
    n = len(r)
    total = float((1 + r).prod() - 1)
    ann_ret = (1 + total) ** (periods_per_year / n) - 1
    ann_vol = float(r.std() * np.sqrt(periods_per_year))
    nav = nav_from_returns(r)
    mdd = max_drawdown(nav)
    sharpe = (ann_ret - rf) / ann_vol if ann_vol else np.nan
    calmar = ann_ret / abs(mdd) if mdd else np.nan
    return {
        "累计收益": total,
        "年化收益": ann_ret,
        "年化波动": ann_vol,
        "夏普比率": sharpe,
        "最大回撤": mdd,
        "卡玛比率": calmar,
        "月度胜率": float((r > 0).mean()),
        "月均收益": float(r.mean()),
        "最好月份": float(r.max()),
        "最差月份": float(r.min()),
        "样本月数": n,
    }


def turnover_by_group(group_ret: pd.DataFrame, detail: pd.DataFrame) -> pd.Series:
    """各层持仓数量的稳定性代理（只数变化率）。"""
    return (detail.diff().abs().sum() / detail.sum()).mean()


def top_holdings(
    factor_panel: pd.DataFrame,
    fwd: pd.DataFrame,
    n_quantiles: int = N_QUANTILES,
) -> list[tuple[pd.Timestamp, set[str]]]:
    """逐期最高层（Q5）持仓股票集合，用于计算真实换手率。"""
    dates = sorted(set(factor_panel.index) & set(fwd.index))
    out = []
    for t in dates:
        f = factor_panel.loc[t].dropna()
        r = fwd.loc[t].dropna()
        common = f.index.intersection(r.index)
        if len(common) < MIN_STOCKS_PER_DATE:
            continue
        f = f.loc[common]
        ranks = f.rank(method="first")
        groups = pd.qcut(ranks, n_quantiles, labels=[f"Q{i+1}" for i in range(n_quantiles)])
        out.append((t, set(f.index[(groups == groups.cat.categories[-1]).to_numpy()])))
    return out


def compute_turnover(holdings: list[tuple[pd.Timestamp, set[str]]]) -> pd.Series:
    """逐期换手率 = 1 - 与上期持仓的重合比例（0 表示完全不动）。"""
    vals, idx = [], []
    for i in range(1, len(holdings)):
        prev, cur = holdings[i - 1][1], holdings[i][1]
        if not cur:
            continue
        vals.append(1 - len(prev & cur) / len(cur))
        idx.append(holdings[i][0])
    return pd.Series(vals, index=pd.DatetimeIndex(idx), name="turnover")


def net_of_cost(ret: pd.Series, turnover: pd.Series, one_way: float) -> pd.Series:
    """扣除交易成本后的净收益。

    换手率 t 意味着"卖出 t 比例的旧持仓 + 买入 t 比例的新持仓"，
    所以单期成本 = t × 2 × 单边费率。
    """
    to = turnover.reindex(ret.index).fillna(0.0)
    return ret - to * 2 * one_way


def buffered_backtest(
    factor_panel: pd.DataFrame,
    fwd: pd.DataFrame,
    n_quantiles: int = N_QUANTILES,
    buffer_ratio: float = 2.0,
    step: int = 1,
    exclude: pd.DataFrame | None = None,
) -> dict:
    """带缓冲区、可季度调仓、可剔除不可买股票的多头组合回测。

    为什么需要这个函数：纯排序换仓的月换手接近 70%，扣完成本就吃掉大半超额。
    真实组合管理不会每月推倒重来，而是"没坏就不动"——
    只要老持仓还待在前 ``buffer_ratio`` 倍的分层宽度内，就继续持有。

    参数
    ----
    buffer_ratio : 缓冲带宽度（相对单层宽度的倍数），1.0 表示无缓冲
    step         : 调仓间隔（期数），3 表示季度调仓
    exclude      : 布尔面板，True 表示该股票当日不可买入（如涨停/停牌）

    返回
    ----
    dict: ``ret`` 逐期收益、``turnover`` 换手率、``size`` 持仓数
    """
    dates = sorted(set(factor_panel.index) & set(fwd.index))
    rets, turns, sizes, idx = [], [], [], []
    prev: set[str] = set()
    months = 0

    i = 0
    while i < len(dates):
        block = dates[i : i + step]
        if not block:
            break
        t = block[0]
        f = factor_panel.loc[t].dropna()
        if exclude is not None and t in exclude.index:
            f = f[~exclude.loc[t].reindex(f.index).fillna(False).astype(bool)]
        if len(f) < MIN_STOCKS_PER_DATE:
            i += step
            continue

        # 多期持有：把 step 期的前向收益复合起来
        seg = fwd.reindex(index=block, columns=f.index)
        if seg.isna().all(axis=1).any():
            i += step
            continue
        r_block = (1 + seg.fillna(0.0)).prod() - 1

        ranked = f.sort_values(ascending=False)
        k = max(int(len(ranked) / n_quantiles), 5)
        pool_n = min(int(k * buffer_ratio), len(ranked))

        if prev and buffer_ratio > 1:
            pool = set(ranked.index[:pool_n])
            chosen = [c for c in ranked.index if c in prev and c in pool][:k]
            for c in ranked.index:
                if len(chosen) >= k:
                    break
                if c not in chosen:
                    chosen.append(c)
        else:
            chosen = list(ranked.index[:k])

        rets.append(float(r_block.reindex(chosen).mean()))
        sizes.append(len(chosen))
        turns.append(1 - len(prev & set(chosen)) / len(chosen) if prev else 1.0)
        idx.append(t)
        months += len(block)
        prev = set(chosen)
        i += step

    return {
        "ret": pd.Series(rets, index=pd.DatetimeIndex(idx), name="ret"),
        "turnover": pd.Series(turns, index=pd.DatetimeIndex(idx), name="turnover"),
        "size": pd.Series(sizes, index=pd.DatetimeIndex(idx), name="size"),
        "months": months,
    }


def annualize(period_ret: pd.Series, months: int) -> float:
    """把逐期收益折算成年化（几何）：按实际覆盖的月数折算，保证不同调仓频率可比。"""
    if len(period_ret) == 0 or months <= 0:
        return np.nan
    nav = float((1 + period_ret).prod())
    return nav ** (12 / months) - 1 if nav > 0 else np.nan
