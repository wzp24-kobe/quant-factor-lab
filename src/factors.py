"""数据清洗与因子构建。

全部因子只使用 t 日及之前的信息，且以「截面」形式在月末快照上计算，
严格避免未来数据泄露（look-ahead bias）。
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

# A 股单日涨跌幅理论上限：主板 10%、创业板/科创板 20%，ST 5%。
# 留 5 个百分点余量后仍超出的，判定为复权因子不连续（数据问题），而非真实行情。
DAILY_RET_LIMIT = 0.25
MIN_PRICE = 0.5
MIN_HISTORY = 130  # 因子预热所需最少交易日


def clean_prices(raw: pd.DataFrame) -> pd.DataFrame:
    """基础清洗：去重、排序、剔除零成交与异常价格。

    注意：复权跳变不在这里处理。按行删除会破坏时间序列的连续性
    （删掉跳变当天，次日的收益仍然是被污染的），统一放到 ``build_price_panels``
    里在收益率层面修正。
    """
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"])

    before = len(df)
    df = df[df["close"].notna() & (df["close"] > MIN_PRICE) & (df["volume"] > 0)]
    log.info("清洗：剔除无效行情 %d 行（%.2f%%）", before - len(df), (before - len(df)) / max(before, 1) * 100)
    return df.reset_index(drop=True)


def to_panel(df: pd.DataFrame, field: str) -> pd.DataFrame:
    """长表 -> 宽表（index=交易日, columns=股票代码）。"""
    return df.pivot(index="date", columns="code", values=field).sort_index()


def build_price_panels(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """构造面板，并在收益率层面修正复权跳变。

    做法：把超过 A 股涨跌停上限的日收益截断到阈值，再用修正后的收益
    重新累乘出连续价格序列。这样既不丢股票、也不会让假的暴涨暴跌
    污染因子和组合收益。
    """
    panels = {f: to_panel(df, f) for f in ["close", "volume", "amount", "turnover"]}
    close = panels["close"].ffill()

    raw_ret = close.pct_change(fill_method=None)
    n_bad = int((raw_ret.abs() > DAILY_RET_LIMIT).sum().sum())
    if n_bad:
        log.info("复权修正：截断 %d 个超限日收益（|涨跌| > %.0f%%）", n_bad, DAILY_RET_LIMIT * 100)

    ret = raw_ret.clip(-DAILY_RET_LIMIT, DAILY_RET_LIMIT).fillna(0.0)
    base = close.apply(lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
    close_adj = (1 + ret).cumprod().mul(base, axis=1)

    panels["close_ffill"] = close
    panels["close_adj"] = close_adj
    panels["ret"] = ret
    return panels


def build_factors(panels: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """构建 8 个经典价量因子（保留经济学原始方向，方向由 IC 检验决定）。"""
    close = panels["close_adj"]
    ret = panels["ret"]
    volume = panels["volume"]
    amount = panels["amount"]
    turnover = panels["turnover"]

    factors: dict[str, pd.DataFrame] = {}

    # 动量：中期强者恒强
    factors["momentum_120"] = close / close.shift(120) - 1
    factors["momentum_20"] = close / close.shift(20) - 1

    # 短期反转（取负号，值越高代表近期跌得越多）
    factors["reversal_5"] = -(close / close.shift(5) - 1)

    # 低波动异象
    factors["volatility_20"] = ret.rolling(20, min_periods=15).std() * np.sqrt(244)

    # 流动性 / 交易热度
    factors["turnover_20"] = turnover.rolling(20, min_periods=15).mean()
    factors["amount_20"] = np.log1p(amount.rolling(20, min_periods=15).mean())

    # 彩票偏好：极端单日涨幅越高，后续越容易被高估
    factors["max_ret_20"] = ret.rolling(20, min_periods=15).max()

    # 量价背离
    factors["pv_corr_20"] = volume.rolling(20, min_periods=15).corr(ret)

    # 数据可用性过滤：历史长度不足的样本置为缺失
    valid_rows = close.notna().cumsum() >= MIN_HISTORY
    for name, f in factors.items():
        factors[name] = f.where(valid_rows)
        factors[name] = factors[name].replace([np.inf, -np.inf], np.nan)

    log.info("因子构建完成: %s", ", ".join(factors))
    return factors


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """每个自然月的最后一个交易日。"""
    s = pd.Series(index, index=index)
    return s.groupby([index.year, index.month]).max().values


def cross_section_zscore(frame: pd.DataFrame) -> pd.DataFrame:
    """截面标准化（去极值 + z-score），用于多因子合成。"""
    def _one(row: pd.Series) -> pd.Series:
        v = row.dropna()
        if len(v) < 10:
            return row * np.nan
        lo, hi = v.quantile(0.02), v.quantile(0.98)
        v = v.clip(lo, hi)
        sd = v.std()
        if not sd or np.isnan(sd):
            return row * np.nan
        return (row.clip(lo, hi) - v.mean()) / sd

    return frame.apply(_one, axis=1)


def neutralize(
    frame: pd.DataFrame,
    size: pd.DataFrame,
    industry: dict[str, str] | None = None,
    min_stocks: int = 50,
    min_group: int = 5,
) -> pd.DataFrame:
    """行业 + 市值双重中性化。

    第一步：行业内去均值（行业中性）。样本数不足 ``min_group`` 的小行业直接剔除，
    因为只有一两只股票的行业无法可靠剥离行业效应，混进"其他"桶只会制造假中性。
    第二步：对规模因子做截面 OLS 取残差（市值中性）。

    分两步而不是一次性放哑变量回归，是因为 A 股行业市值分布极度不均，
    一次回归在小行业上等价于过拟合；先组内去均值更稳健。
    """
    out = frame.copy() * np.nan
    for t in frame.index:
        y = frame.loc[t].dropna()
        s = size.loc[t].dropna()
        common = y.index.intersection(s.index)
        if len(common) < min_stocks:
            continue
        y = y.loc[common]

        # --- 行业中性 ---
        if industry:
            labels = pd.Series({c: industry.get(c, "其他") for c in common})
            counts = labels.value_counts()
            small = set(counts[counts < min_group].index)
            keep = ~labels.isin(small)          # 小行业直接剔除，避免混成一桶造成假中性
            labels = labels[keep]
            y = y.loc[keep]
            y = y - y.groupby(labels).transform("mean")

        # --- 市值中性 ---
        s2 = s.loc[y.index].to_numpy(dtype=float)
        design = np.column_stack([np.ones(len(s2)), s2])
        coef, *_ = np.linalg.lstsq(design, y.to_numpy(dtype=float), rcond=None)
        out.loc[t, y.index] = y.to_numpy(dtype=float) - design @ coef
    return out
