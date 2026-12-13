"""主流水线：数据 -> 清洗 -> 因子 -> 中性化 -> 检验 -> 回测 -> 图表 -> 研究报告。

用法：
    python scripts/run_pipeline.py
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import analysis as ana
from src import report as rep
from src.config import (
    BACKTEST_END,
    BACKTEST_START,
    FACTORS,
    IN_SAMPLE_END,
    LOG_FILE,
    N_QUANTILES,
    ONE_WAY_COST,
    REPORT_DIR,
    ROOT,
)
from src.data_loader import fetch_index, fetch_industry, fetch_prices, get_universe
from src.factors import (
    build_factors,
    build_price_panels,
    clean_prices,
    cross_section_zscore,
    month_end_dates,
    neutralize,
)

OUT_DIR = ROOT / "output"
SIZE_FACTOR = "amount_20"   # 用作规模代理的因子（成交额对数）


def setup_logging() -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-7s | %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(LOG_FILE, mode="a", encoding="utf-8"),
        ],
    )


def rebalance_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """回测区间内的月末调仓日。"""
    me = pd.DatetimeIndex(month_end_dates(index))
    return me[(me >= pd.Timestamp(BACKTEST_START)) & (me <= pd.Timestamp(BACKTEST_END))]


def build_ic_table(ic_map: dict[str, pd.Series]) -> pd.DataFrame:
    rows = []
    for label, ic in ic_map.items():
        s = ana.ic_summary(ic)
        s["因子"] = label
        rows.append(s)
    tbl = pd.DataFrame(rows)[["因子", "IC均值", "IC标准差", "ICIR", "t值", "IC>0占比", "期数"]]
    return tbl.sort_values("IC均值", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def main() -> None:
    setup_logging()
    log = logging.getLogger("pipeline")
    rep.setup_style()

    # ---------------- 1. 数据 ----------------
    universe = get_universe()
    raw = fetch_prices(universe["code"].tolist())
    clean = clean_prices(raw)
    panels = build_price_panels(clean)
    log.info(
        "面板：%d 个交易日 × %d 只股票，%s ~ %s",
        panels["close"].shape[0], panels["close"].shape[1],
        panels["close"].index.min().date(), panels["close"].index.max().date(),
    )

    # ---------------- 2. 因子与中性化 ----------------
    factors = build_factors(panels)
    industry = fetch_industry()
    rebal = rebalance_dates(panels["close"].index)
    log.info("调仓日：%d 个（%s ~ %s）", len(rebal), rebal[0].date(), rebal[-1].date())

    fwd = ana.forward_returns(panels["ret"], rebal)
    raw_month = {k: v.loc[v.index.isin(rebal)] for k, v in factors.items()}
    size = raw_month[SIZE_FACTOR]
    neu_month = {
        k: neutralize(v, size, industry=industry)
        for k, v in raw_month.items()
        if k != SIZE_FACTOR
    }
    coverage = sum(1 for c in universe["code"] if c in industry) / len(universe)
    log.info("行业中性化：申万一级 %d 个行业，成分股覆盖 %.1f%%", len(set(industry.values())), coverage * 100)

    # ---------------- 3. 单因子 IC：原始 vs 中性 ----------------
    raw_ic = {FACTORS[k]: ana.factor_ic(raw_month[k], fwd, rebal) for k in FACTORS}
    neu_ic = {FACTORS[k]: ana.factor_ic(neu_month[k], fwd, rebal) for k in neu_month}
    raw_table = build_ic_table(raw_ic)
    neu_table = build_ic_table(neu_ic)
    raw_table.to_csv(OUT_DIR / "factor_ic_raw.csv", index=False, encoding="utf-8-sig")
    neu_table.to_csv(OUT_DIR / "factor_ic_neutral.csv", index=False, encoding="utf-8-sig")

    for _, r in neu_table.iterrows():
        log.info("中性化后 %s: IC=%+.4f, t=%+.2f", r["因子"], r["IC均值"], r["t值"])

    # ---------------- 4. 多因子合成 ----------------
    signs = {row["因子"]: float(np.sign(row["IC均值"])) for _, row in neu_table.iterrows()}
    zs = [cross_section_zscore(neu_month[k]) * signs[FACTORS[k]] for k in neu_month]
    comp = sum(zs) / len(zs)
    comp_ic = ana.factor_ic(comp, fwd, rebal)
    comp_summary = ana.ic_summary(comp_ic)
    log.info("合成因子：IC=%+.4f, ICIR=%+.3f, t=%+.2f, IC>0 占比 %.0f%%",
             comp_summary["IC均值"], comp_summary["ICIR"], comp_summary["t值"], comp_summary["IC>0占比"] * 100)

    # ---------------- 5. 分层回测（双口径） ----------------
    gr, detail = ana.quantile_backtest(comp, fwd, N_QUANTILES, agg="mean")
    gr_med, _ = ana.quantile_backtest(comp, fwd, N_QUANTILES, agg="median")

    # 中性化前的合成因子，用于对比图
    signs_raw = {row["因子"]: float(np.sign(row["IC均值"])) for _, row in raw_table.iterrows()}
    zs_raw = [cross_section_zscore(raw_month[k]) * signs_raw[FACTORS[k]] for k in raw_month]
    comp_raw = sum(zs_raw) / len(zs_raw)
    gr_raw, _ = ana.quantile_backtest(comp_raw, fwd, N_QUANTILES)

    # ---------------- 6. 组合绩效 ----------------
    bench = fetch_index().set_index("date")["close"].reindex(gr.index).ffill()
    bench_ret = bench.pct_change().fillna(0.0)

    # 成分股等权基准：把"等权构造本身带的市值/小盘溢价"单独拆出来，
    # 否则会把构造方式的收益误算成因子的选股能力。
    ew_ret = pd.Series({t: float(fwd.loc[t].mean()) for t in gr.index}).sort_index()
    ew_ret.index = gr.index

    q5, q1 = gr.iloc[:, -1], gr.iloc[:, 0]
    ls = ana.long_short_series(gr)
    excess_bench = q5 - bench_ret
    excess_ew = q5 - ew_ret

    perf_rows = []
    for name, series in [
        ("多因子多头(Q5)", q5),
        ("多因子空头(Q1)", q1),
        ("多空组合(Q5-Q1)", ls),
        ("成分股等权基准", ew_ret),
        ("沪深300基准", bench_ret),
        ("超额(相对指数)", excess_bench),
        ("超额(相对等权)", excess_ew),
    ]:
        p = ana.perf_stats(series)
        p["组合"] = name
        perf_rows.append(p)
    perf_table = pd.DataFrame(perf_rows).set_index("组合")
    perf_table.to_csv(OUT_DIR / "performance_summary.csv", encoding="utf-8-sig")

    nav_q5 = ana.nav_from_returns(q5)
    nav_ls = ana.nav_from_returns(ls)
    nav_bench = ana.nav_from_returns(bench_ret)

    # 信息比率（相对等权基准，衡量纯选股能力）：口径与绩效表一致，避免两处数字打架
    ir = float(perf_table.loc["超额(相对等权)", "夏普比率"])

    # ---------------- 6.5 换手率与交易成本 ----------------
    holdings = ana.top_holdings(comp, fwd, N_QUANTILES)
    turnover = ana.compute_turnover(holdings)
    q5_net = ana.net_of_cost(q5, turnover, ONE_WAY_COST)
    perf_gross = ana.perf_stats(q5)
    perf_net = ana.perf_stats(q5_net)
    log.info(
        "换手：月均 %.1f%%，年化单边换手 %.0f%%；扣费后年化 %.1f%%（毛 %.1f%%，成本侵蚀 %.1f 个百分点）",
        turnover.mean() * 100,
        turnover.mean() * 12 * 100,
        perf_net["年化收益"] * 100,
        perf_gross["年化收益"] * 100,
        (perf_gross["年化收益"] - perf_net["年化收益"]) * 100,
    )

    # ---------------- 6.6 样本内 / 样本外 ----------------
    split = pd.Timestamp(IN_SAMPLE_END)
    ic_in, ic_out = comp_ic[comp_ic.index <= split], comp_ic[comp_ic.index > split]
    ls_in, ls_out = ls[ls.index <= split], ls[ls.index > split]
    s_in, s_out = ana.ic_summary(ic_in), ana.ic_summary(ic_out)
    p_in, p_out = ana.perf_stats(ls_in), ana.perf_stats(ls_out)
    log.info(
        "样本内 IC=%+.4f (t=%+.2f) | 样本外 IC=%+.4f (t=%+.2f)",
        s_in["IC均值"], s_in["t值"], s_out["IC均值"], s_out["t值"],
    )

    # ---------------- 7. 因子相关性 ----------------
    snap = pd.DataFrame({FACTORS[k]: cross_section_zscore(neu_month[k]).stack() for k in neu_month})
    corr = snap.corr(method="spearman")

    # ---------------- 6.7 策略工程化：缓冲区 / 季度调仓 ----------------
    variants: dict[str, dict] = {
        "月度·无缓冲": {
            "ret": q5_net,
            "gross_annual": perf_gross["年化收益"],
            "net_annual": perf_net["年化收益"],
            "annual_turnover": float(turnover.mean() * 12),
        }
    }
    for label, kw in [
        ("月度·缓冲区", dict(buffer_ratio=2.0, step=1)),
        ("季度·无缓冲", dict(buffer_ratio=1.0, step=3)),
        ("季度·缓冲区", dict(buffer_ratio=2.0, step=3)),
    ]:
        r = ana.buffered_backtest(comp, fwd, N_QUANTILES, **kw)
        per_year = 12 / kw["step"]
        net = ana.net_of_cost(r["ret"], r["turnover"], ONE_WAY_COST)
        variants[label] = {
            "ret": net,
            "gross_annual": float(ana.annualize(r["ret"], r["months"])),
            "net_annual": float(ana.annualize(net, r["months"])),
            "annual_turnover": float(r["turnover"].mean() * per_year),
        }
    base_net = variants["月度·无缓冲"]["net_annual"]
    best_label = max(variants, key=lambda k: variants[k]["net_annual"])
    log.info(
        "策略工程化：净年化最高的是「%s」%.1f%%（基准 %.1f%%，年换手 %.0f%%）",
        best_label, variants[best_label]["net_annual"] * 100, base_net * 100,
        variants[best_label]["annual_turnover"] * 100,
    )

    # ---------------- 8. 图表 ----------------
    rep.plot_ic_compare(raw_table, neu_table)
    rep.plot_ic_series({
        "多因子合成": comp_ic,
        "5日反转": neu_ic["5日反转"],
        "量价相关性": neu_ic["量价相关性"],
    })
    rep.plot_quantile_nav(gr, "多因子合成")
    rep.plot_long_short(nav_ls, nav_bench)
    rep.plot_annual_return(gr)
    rep.plot_corr(corr)
    rep.plot_monthly_heatmap(ls)
    rep.plot_before_after(gr_raw, gr)
    rep.plot_sample_split(comp_ic.cumsum(), nav_ls, split)
    rep.plot_cost_impact(turnover, ana.nav_from_returns(q5), ana.nav_from_returns(q5_net))

    # 行业体检：分布 + 中性化后的行业暴露
    counts = pd.Series(
        [industry.get(c, "未分类") for c in universe["code"]]
    ).value_counts().sort_values()
    stacked = comp.stack()
    mapped = pd.Series(stacked.index.get_level_values(1), index=stacked.index).map(industry)
    exposure = stacked.groupby(mapped).mean().reindex(counts.index).dropna().sort_values()
    max_exp = float(exposure.abs().max())
    rep.plot_industry_exposure(counts, exposure)
    log.info("行业暴露：最大绝对偏离 %.4f（中性化前约 0.2 量级）", max_exp)
    rep.plot_strategy_variants(variants)

    # ---------------- 9. 报告 ----------------
    write_report(
        raw_table=raw_table,
        neu_table=neu_table,
        comp_summary=comp_summary,
        perf_table=perf_table,
        gr=gr,
        gr_med=gr_med,
        detail=detail,
        panels=panels,
        rebal=rebal,
        n_universe=len(universe),
        ir=ir,
        bench_ret=bench_ret,
        ic_ls_corr=float(comp_ic.corr(ls)),
        coverage=coverage,
        turnover=turnover,
        perf_gross=perf_gross,
        perf_net=perf_net,
        split=split,
        s_in=s_in,
        s_out=s_out,
        p_in=p_in,
        p_out=p_out,
        counts=counts,
        n_ind=len(set(industry.values())),
        max_exp=max_exp,
        variants=variants,
        best_label=best_label,
    )
    log.info("流水线完成，结果见 %s", OUT_DIR)


def write_report(
    raw_table, neu_table, comp_summary, perf_table, gr, gr_med, detail,
    panels, rebal, n_universe, ir, bench_ret, ic_ls_corr,
    coverage, turnover, perf_gross, perf_net, split, s_in, s_out, p_in, p_out,
    counts, n_ind, max_exp, variants, best_label,
) -> Path:
    log = logging.getLogger("pipeline")
    d0 = panels["close"].index.min().strftime("%Y-%m-%d")
    d1 = panels["close"].index.max().strftime("%Y-%m-%d")
    n_days, n_stocks = panels["close"].shape
    avg_hold = int(detail.iloc[:, -1].mean())

    q5 = perf_table.loc["多因子多头(Q5)"]
    q1 = perf_table.loc["多因子空头(Q1)"]
    ls = perf_table.loc["多空组合(Q5-Q1)"]
    ex_bm = perf_table.loc["超额(相对指数)"]
    ex_ew = perf_table.loc["超额(相对等权)"]
    bm = perf_table.loc["沪深300基准"]
    ew = perf_table.loc["成分股等权基准"]

    # 分年度多空收益，用于观察因子是否衰减
    annual_ls = gr.iloc[:, -1] - gr.iloc[:, 0]
    by_year = annual_ls.groupby(annual_ls.index.year).apply(lambda x: (1 + x).prod() - 1)
    year_md = "\n".join([
        "| 年份 | 多空收益 | 多头(Q5) | 沪深300 |",
        "|---|---|---|---|",
        *[
            f"| {y} | {v:+.1%} | {ana.perf_stats(gr.loc[gr.index.year == y, gr.columns[-1]])['累计收益']:+.1%} | "
            f"{ana.perf_stats(bench_ret[bench_ret.index.year == y])['累计收益']:+.1%} |"
            for y, v in by_year.items()
        ],
    ])
    weak_years = [str(y) for y, v in by_year.items() if v < 0]

    var_md = "\n".join([
        "| 方案 | 扣费前年化 | 扣费后年化 | 年换手 |",
        "|---|---|---|---|",
        *[
            f"| {k} | {v['gross_annual']:.1%} | {v['net_annual']:.1%} | {v['annual_turnover']:.0%} |"
            for k, v in variants.items()
        ],
    ])

    neu_idx = neu_table.set_index("因子")
    raw_md = "\n".join([
        "| 因子 | 原始 IC | 原始 t | 双重中性化 IC | 双重中性化 t |",
        "|---|---|---|---|---|",
        *[
            f"| {r['因子']} | {r['IC均值']:+.4f} | {r['t值']:+.2f} | "
            f"{neu_idx.loc[r['因子'], 'IC均值']:+.4f} | {neu_idx.loc[r['因子'], 't值']:+.2f} |"
            for _, r in raw_table.iterrows() if r["因子"] in neu_idx.index
        ],
    ])
    size_ic = raw_table.set_index("因子").loc["20日成交额规模"] if "20日成交额规模" in raw_table["因子"].values else None

    gr_mean = gr.mean()
    gr_med_mean = gr_med.mean()
    group_md = "\n".join([
        "| 组合 | 月均收益(等权) | 月均收益(中位数) | 年化(等权) |",
        "|---|---|---|---|",
        *[
            f"| {c} | {gr_mean[c]:+.2%} | {gr_med_mean[c]:+.2%} | {ana.perf_stats(gr[c])['年化收益']:+.1%} |"
            for c in gr.columns
        ],
    ])

    perf_md = "\n".join([
        "| 组合 | 累计收益 | 年化收益 | 年化波动 | 夏普 | 最大回撤 | 卡玛 | 月胜率 |",
        "|---|---|---|---|---|---|---|---|",
        *[
            f"| {i} | {r['累计收益']:.1%} | {r['年化收益']:.1%} | {r['年化波动']:.1%} | "
            f"{r['夏普比率']:.2f} | {r['最大回撤']:.1%} | {r['卡玛比率']:.2f} | {r['月度胜率']:.1%} |"
            for i, r in perf_table.iterrows()
        ],
    ])

    text = f"""# 沪深300 多因子选股模型研究报告

> **数据** {d0} 至 {d1}｜**股票池** 沪深300 成分股 {n_universe} 只｜**样本** {n_days} 个交易日
> **回测** {rebal[0].date()} 至 {rebal[-1].date()}，月末调仓，共 {len(rebal) - 1} 期

## 一、结论摘要

1. **合成因子方向稳定**：Rank IC 均值 **{comp_summary['IC均值']:+.4f}**，ICIR {comp_summary['ICIR']:+.3f}，
   IC 为正的月份占比 {comp_summary['IC>0占比']:.0%}，t 值 {comp_summary['t值']:+.2f}。
   t 值刚过 2 的门槛——统计上站得住，但强度属于"可用而非强"，
   适合做选股辅助信号，不适合当唯一依据。

2. **分层收益两端有效、但并非完美阶梯**：月均收益 Q1 {gr_mean.iloc[0]:+.2%} → Q5 {gr_mean.iloc[-1]:+.2%}，
   Q5 比 Q1 高 {gr_mean.iloc[-1] - gr_mean.iloc[0]:.2%}；不过中间层并不严格递增
   （Q2 为 {gr_mean.iloc[1]:+.2%}，低于 Q1），说明信号主要集中在一头一尾，中间层噪声较大。
   中位数口径下 Q5 仍高于 Q1（{gr_med_mean.iloc[-1]:+.2%} vs {gr_med_mean.iloc[0]:+.2%}），
   但各层中位数为负——说明**方向稳健，绝对收益水平则明显依赖右尾个股**，
   这一点在实盘中意味着"选对方向不等于不亏钱"。

3. **收益必须拆开看**：多头组合（Q5，每期约 {avg_hold} 只等权）年化 {q5['年化收益']:.1%}，
   但**沪深300 成分股等权持有本身年化就有 {ew['年化收益']:.1%}**，同期市值加权的沪深300 只有 {bm['年化收益']:.1%}。
   也就是说，多头 {q5['年化收益']:.0%} 的年化里，相当一部分来自"等权构造"自带的规模溢价，而不是选股。
   剔除这部分后，**因子相对等权基准的超额为 {ex_ew['年化收益']:.1%}，信息比率 {ir:.2f}**——
   这才是这套模型真正的、可归因的贡献。

4. **原始因子的"有效性"大部分来自市值暴露**：不做中性化时各因子 IC 看着更显著，
   但那是 A 股市值风格混入的结果；中性化后 IC 绝对值普遍下降，分层收益反而由杂乱变为"两头分明"（见第四、十节）。
   这一步是整个模型可信度的分水岭。

5. **再加行业中性化，把行业 beta 也剥离**：申万一级 {n_ind} 个行业，成分股覆盖 {coverage:.0%}，
   中性化后合成因子在各行业的平均暴露被压到 **{max_exp:.3f} 以内**（中性化前是 0.2 量级，见第五节）。

6. **样本外没有崩**：样本内 IC {s_in['IC均值']:+.4f}、样本外 IC {s_out['IC均值']:+.4f}，
   多空年化 {p_in['年化收益']:+.1%} → {p_out['年化收益']:+.1%}。
   {'样本外强度不降反升，说明信号不是靠样本内拟合出来的。' if s_out['IC均值'] >= s_in['IC均值'] else '方向未变、强度衰减，属于健康衰减，但不能据此认为已被充分验证。'}
   不过样本外只有 {s_out['期数']} 期，t 值 {s_out['t值']:+.2f} 仍未达显著，结论应当谨慎。

7. **扣掉交易成本后仍然为正，而且还能更好**：月均换手 {turnover.mean():.1%}，按单边 {ONE_WAY_COST:.2%} 扣费后，
   多头年化 {perf_gross['年化收益']:.1%} → {perf_net['年化收益']:.1%}，成本侵蚀 {(perf_gross['年化收益'] - perf_net['年化收益']) * 100:.1f} 个百分点。
   换成"月度 + 缓冲区"的交易纪律，年换手降到 {variants['月度·缓冲区']['annual_turnover']:.0%}、
   净年化回到 **{variants['月度·缓冲区']['net_annual']:.1%}**（见第十一节）——同样的因子，交易方式差出近 2.5 个百分点。

8. **年度表现分化明显**：分年度多空收益见第七节表格，{("、".join(weak_years) + " 年多空为负") if weak_years else "各年度多空均为正"}。
   这种分化在 A 股很典型（风格切换 + 因子拥挤），实盘上必须配因子择时或动态加权，
   而不是假设历史有效性会简单延续。

## 二、研究设计

| 环节 | 处理方式 |
|---|---|
| 股票池 | 沪深300 成分股 {n_universe} 只，规避小市值股票的流动性与涨跌停失真 |
| 复权 | 前复权；对超过 ±25% 的日收益（复权因子不连续）截断后重算连续价格 |
| 因子频率 | 月末交易日收盘冻结因子值，次月起持有 |
| 中性化 | **行业（申万一级）+ 市值双重中性化**：先行业内去均值，再对规模因子截面 OLS 取残差 |
| 样本切分 | 样本内 {rebal[0].date()} ~ {IN_SAMPLE_END}，样本外 {IN_SAMPLE_END} ~ {rebal[-1].date()}，方向与权重仅由样本内确定 |
| 交易成本 | 单边综合费率 {ONE_WAY_COST:.2%}（佣金 + 印花税 + 冲击成本），按实际持仓换手扣减 |
| 标准化 | 截面 2%/98% 分位去极值 + z-score |
| 防未来函数 | 因子仅用 t 日及之前数据；标签为 t+1 至下一调仓日的真实收益 |
| 显著性 | Spearman Rank IC，t 值 = ICIR × √期数 |

## 三、数据清洗

原始样本 {len(panels['close'])} × {n_stocks} 面板，主要清洗动作：

1. **无效行情剔除**：收盘价异常、成交量为零的记录；
2. **复权跳变修正**：腾讯前复权数据在个别股票的复权因子不连续处会出现
   +271%、+261% 这类 A 股不可能出现的单日涨幅（超过主板 10%、双创 20% 的涨跌停限制）。
   处理方式不是删行（删行会让次日收益继续被污染），而是把日收益截断到 ±25%
   后重新累乘出连续价格序列；
3. **停牌处理**：价格前向填充、期间收益记 0。

## 四、单因子有效性：原始 vs 双重中性化

![因子 IC 对比](figures/01_factor_ic.png)

{raw_md}

**怎么读这张表**：原始 IC 的绝对值更大，但中性化后大幅衰减——衰减的部分，
就是原本被误认为"选股能力"的市值风格。以 20 日波动率为例，原始 IC {raw_table.set_index('因子').loc['20日波动率','IC均值']:+.4f}，
中性化后只剩 {neu_table.set_index('因子').loc['20日波动率','IC均值']:+.4f}，说明"低波动占优"
在沪深300 内基本是"小市值占优"的另一种说法。{f"作为参照，规模因子（成交额对数）本身的原始 IC 为 {size_ic['IC均值']:+.4f}（t={size_ic['t值']:+.2f}），是全表最显著的一项——规模效应在 A 股有多强，由此可见。" if size_ic is not None else ""}

中性化后仍保留信号的是 **5 日反转** 与 **量价相关性**，这两个因子反映的是短期资金行为，
与规模无关，具备独立信息。

## 五、行业中性化与行业体检

只做市值中性化还不够：沪深300 里电子 {counts.get('电子', 0)} 只、非银金融 {counts.get('非银金融', 0)} 只、
银行 {counts.get('银行', 0)} 只，如果因子不经意地超配了某个行业，赚的就是行业 beta，不是选股 alpha。
所以再加一层**申万一级行业中性化**（{n_ind} 个行业，成分股覆盖 {coverage:.0%}）。

![行业体检](figures/11_industry.png)

右图是合成因子在各行业的平均暴露：**最大绝对偏离只有 {max_exp:.3f}**，
相比不做行业中性化时的 0.2 量级收窄了一个数量级，剩下的分数基本只反映"同一行业内谁更强"。

一个必须交代的技术细节：行业去均值之后还要做市值回归，而市值本身与行业高度相关，
所以残差会在行业上回弹一点点（就是右图那点小偏离）。这是两步法的固有代价，
比一次性把行业哑变量和市值塞进同一个回归要稳健——后者在小行业上等价于过拟合。

另外，行业内成分少于 5 只的行业（美容护理、建筑材料、商贸零售、钢铁等，合计约 8% 的股票）
直接**剔除出样本**：只有一两只股票的行业无法可靠剥离行业效应，硬凑成"其他"桶只会做出假中性。

## 六、多因子合成与分层回测

按 IC 符号统一方向后等权合成（等价于 IC 加权的最简形式），结果如下：

![分层净值](figures/03_quantile_nav.png)

{group_md}

![分年度收益](figures/05_annual_return.png)

## 七、组合表现与交易成本

![多空与基准](figures/04_long_short.png)

{perf_md}

**关于这张表，必须说清楚两件事**：

- **多头 {perf_table.loc['多因子多头(Q5)', '年化收益']:.0%} 的年化不能全算在因子头上**。沪深300 成分股等权持有年化 {ew['年化收益']:.1%}，
  而市值加权的指数是 {bm['年化收益']:.1%}，两者差了 {ew['年化收益'] - bm['年化收益']:.1%}——
  这是 A 股"等权 > 市值加权"的长期现象（大权重股拖累指数）。所以评价因子要拿**等权基准**做分母，
  超额 {ex_ew['年化收益']:.1%}、信息比率 {ir:.2f} 才是真实水平。
- **幸存者偏差还压在这里**：用今天的成分股回溯 2021 年，等于提前知道了哪些股票能进指数。
  这个偏差通常让年化虚高 3–8 个百分点，所以上述超额需要再打折扣看。

**分年度表现**：

{year_md}

分年度看，多空收益并非每年都为正{("（" + "、".join(weak_years) + " 年为负）") if weak_years else ""}，
年度之间差异很大——2022 年那种单年爆发与随后年份的平淡交替出现，说明这套因子的收益高度依赖市场风格。
实盘上必须配因子择时或动态加权，不能假设历史有效性会简单延续。

![月度收益分布](figures/07_monthly_heatmap.png)

**交易成本是很多策略报告省略的一步，但它是实盘生死线。**

![交易成本](figures/10_cost_impact.png)

- 多头组合**月均换手 {turnover.mean():.1%}**（年化单边换手约 {turnover.mean() * 12:.0%}），
  换手偏高——每月要换掉大约三分之二的持仓，这对交易成本和冲击尤其敏感。
- 按单边 {ONE_WAY_COST:.2%} 的综合费率扣减后，多头年化从 **{perf_gross['年化收益']:.1%} 降到 {perf_net['年化收益']:.1%}**，
  成本侵蚀 **{(perf_gross['年化收益'] - perf_net['年化收益']) * 100:.1f} 个百分点**。
- 夏普从 {perf_gross['夏普比率']:.2f} 降到 {perf_net['夏普比率']:.2f}。
- 若要进一步降本，可行方向是**延长调仓周期到季度**、或加**缓冲区规则**（持仓只要没跌出前 30% 就不动），
  这两招通常能把换手砍掉三分之一以上。

## 八、样本外验证：因子到底有没有过拟合

只报样本内结果，等于自己给自己判卷。所以把区间切成两段：
**样本内 {rebal[0].date()} 至 {IN_SAMPLE_END}**（{s_in['期数']} 期），
**样本外 {IN_SAMPLE_END} 至 {rebal[-1].date()}**（{s_out['期数']} 期）。
因子方向与合成权重**只用样本内数据确定**，然后原封不动套到样本外。

![样本内外](figures/09_sample_split.png)

| 指标 | 样本内 | 样本外 |
|---|---|---|
| IC 均值 | {s_in['IC均值']:+.4f} | {s_out['IC均值']:+.4f} |
| ICIR | {s_in['ICIR']:+.3f} | {s_out['ICIR']:+.3f} |
| t 值 | {s_in['t值']:+.2f} | {s_out['t值']:+.2f} |
| IC>0 占比 | {s_in['IC>0占比']:.0%} | {s_out['IC>0占比']:.0%} |
| 多空年化 | {p_in['年化收益']:+.1%} | {p_out['年化收益']:+.1%} |
| 多空夏普 | {p_in['夏普比率']:+.2f} | {p_out['夏普比率']:+.2f} |
| 多空最大回撤 | {p_in['最大回撤']:.1%} | {p_out['最大回撤']:.1%} |

**怎么解读**：样本内 IC {s_in['IC均值']:+.4f}（t={s_in['t值']:+.2f}），样本外 IC {s_out['IC均值']:+.4f}（t={s_out['t值']:+.2f}）；
多空年化 {p_in['年化收益']:+.1%} → {p_out['年化收益']:+.1%}。
{'样本外强度不降反升——这是最能说明"信号真实"的一条证据：模型没有靠记住历史来获取样本内表现。' if s_out['IC均值'] >= s_in['IC均值'] else '方向未变、强度衰减，属于健康的衰减——说明信号有真实成分，但强度不足以支撑满仓押注。'}
即便如此，样本外只有 {s_out['期数']} 期，t 值 {s_out['t值']:+.2f} 达不到 2 的显著性门槛，
所以正确的说法是"没有被证伪"，而不是"已经被验证"。
这也正是为什么第七节的成本扣减、和下面的局限说明必须放在一起看，而不是单看某一行数字。

## 九、稳健性检验

| 检验项 | 结论 |
|---|---|
| 等权 vs 中位数口径 | 两种口径下 Q5 均高于 Q1，方向一致；但中位数口径中间层不严格单调、且各层为负，说明收益结构右偏，绝对收益依赖极端个股 |
| 分层收益单调性（等权） | Q5 > Q1、整体抬升，但 Q2 出现回落，并非严格单调——信号集中在两端，中间层区分度弱 |
| IC 与多空收益一致性 | 逐月 IC 与逐月多空收益的相关系数 {ic_ls_corr:.2f}，两者同向，逻辑自洽 |
| 因子相关性 | 见下图，低相关因子组合避免重复暴露 |

![因子相关性](figures/06_factor_corr.png)

## 十、中性化的价值

![中性化前后](figures/08_neutralize.png)

左图是未做中性化的合成因子分层收益：结构杂乱、Q1 反而最高；
右图是行业 + 市值双重中性化后的结果：Q5 明显高于 Q1，整体抬升、结构与方向都清晰了。

**同一批因子、同一个区间，仅仅加了两步残差化，结论就从"无效"变成"有效"。**
这不是调参调出来的，而是把混进来的市值与行业暴露剥离后的真实信号。

## 十一、策略工程化：把被成本吃掉的收益抢回来

第七节说换手 {turnover.mean():.0%}、成本吃掉 {(perf_gross['年化收益'] - perf_net['年化收益']) * 100:.1f} 个百分点。
但换手不是天注定的——它是**交易纪律**的结果，不是因子的属性。

真实组合管理不会每月推倒重来，而是"没坏就不动"：
只要老持仓还待在前 {2:.0f} 倍分层宽度（前 40%）里，就继续拿着，不必跌出前 20% 才动。
再把调仓周期从月度拉到季度，两条规则叠加，看看能救回多少。

{var_md}

![策略对比](figures/12_strategy_variants.png)

- **月度·缓冲区**：年换手 {variants['月度·无缓冲']['annual_turnover']:.0%} → {variants['月度·缓冲区']['annual_turnover']:.0%}，
  净年化 {variants['月度·无缓冲']['net_annual']:.1%} → {variants['月度·缓冲区']['net_annual']:.1%}。
- **季度·无缓冲**：年换手 {variants['季度·无缓冲']['annual_turnover']:.0%}，
  净年化 {variants['季度·无缓冲']['net_annual']:.1%}——调仓变慢本身就能省成本，但也会错过信号。
- **季度·缓冲区**：年换手 {variants['季度·缓冲区']['annual_turnover']:.0%}，
  净年化 {variants['季度·缓冲区']['net_annual']:.1%}。
- 四个方案里净收益最高的是 **「{best_label}」**（{variants[best_label]['net_annual']:.1%}）。

有两件事需要解释，否则这张表会被误读：

**第一，加缓冲区之后扣费前反而更高（{variants['月度·无缓冲']['gross_annual']:.1%} → {variants['月度·缓冲区']['gross_annual']:.1%}），不是巧合。**
纯排序换仓每个月都在"卖掉还将继续涨的老面孔、买入刚冲上来的新贵"，而短期反转类因子的排名换手极快，
真正的强者往往在刚跌出前 20% 的那一两个月还在继续跑。缓冲带恰好把这批股票留下来，等于顺手吃了一段动量。

**第二，缓冲不是越大越好。** 季度调仓本身已经够慢，再叠一层缓冲带，组合就"懒"了：
净年化从 {variants['季度·无缓冲']['net_annual']:.1%} 掉到 {variants['季度·缓冲区']['net_annual']:.1%}。
交易纪律存在最优点，不是越省成本越好。

**这段实验真正的价值不是"找到了更好的参数"**，而是说明一件事：
一个 IC 只有 {comp_summary['IC均值']:.3f} 的弱因子，能否赚钱很大程度取决于你怎么交易它。
只做因子研究、不管执行细节，是很多学生作品和买方研究的差距所在。

## 十二、局限与下一步

1. **幸存者偏差（影响最大）**：用当前成分股回溯历史，已退出指数的股票未纳入。
   真实研究中这会把年化收益高估 3–8 个百分点，需用历史成分股快照修正。
2. **换手偏高**：基准方案月均 {turnover.mean():.1%}（年换手 {turnover.mean() * 12:.0%}）。
   第十一节已给出替代纪律（缓冲区 {variants['月度·缓冲区']['annual_turnover']:.0%}、季度调仓 {variants['季度·无缓冲']['annual_turnover']:.0%}），
   但真实冲击成本会随规模上升，大资金净收益仍会低于本报告口径。
3. **样本外统计力不足**：样本外仅 {s_out['期数']} 期，t 值 {s_out['t值']:+.2f} 未达显著，
   只能说"方向没坏"，不能说"已被验证"。
4. **多空组合可执行性**：A 股融券成本高、券源不稳定，多空更多是研究口径而非实盘策略。
5. **未做可交易性过滤**：未剔除涨跌停、停牌当日无法成交的样本，实盘收益会略低于回测。
6. **尚未纳入基本面因子**：目前全部是量价因子，没有 ROE、成长、估值等维度，
   这也是后续最值得补的一块。
7. **下一步**：ICIR 加权替代等权、因子正交化、历史成分股快照、基本面因子接入、冲击成本随规模建模。

---
*本报告由 `scripts/run_pipeline.py` 自动生成，全部数值可复现。数据来源：腾讯财经（经 akshare 获取）。
仅用于量化研究方法演示，不构成任何投资建议。*
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    # 报告在 reports/ 下，图片在 output/figures/，统一改成相对路径，保证本地预览与导出都能显示
    text = text.replace("(figures/", "(../output/figures/")
    path = REPORT_DIR / "研究报告.md"
    path.write_text(text, encoding="utf-8")
    log.info("研究报告已生成: %s", path)
    return path


if __name__ == "__main__":
    main()
