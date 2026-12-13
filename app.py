"""沪深300 多因子研究 · 交互式 Demo（Streamlit）

本地运行：
    streamlit run app.py

三个页面：
1. 研究结论   —— 直接读流水线产出的绩效表与图表
2. 个股透视   —— 任选一只成分股，看它的因子值在 300 只里的位置
3. 策略实验   —— 实时切换中性化方式 / 缓冲带 / 调仓周期，重跑分层回测
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src import analysis as ana  # noqa: E402
from src.config import BACKTEST_END, BACKTEST_START, N_QUANTILES, ONE_WAY_COST  # noqa: E402
from src.data_loader import fetch_industry, fetch_prices, get_universe  # noqa: E402
from src.factors import (  # noqa: E402
    build_factors,
    build_price_panels,
    clean_prices,
    cross_section_zscore,
    month_end_dates,
    neutralize,
)

st.set_page_config(page_title="沪深300 多因子研究", page_icon="📈", layout="wide")

FACTOR_LABELS = {
    "momentum_120": "120日动量",
    "momentum_20": "20日动量",
    "reversal_5": "5日反转",
    "volatility_20": "20日波动率",
    "turnover_20": "20日平均换手",
    "amount_20": "20日成交额规模",
    "max_ret_20": "20日最大单日涨幅",
    "pv_corr_20": "量价相关性",
}


# ----------------------------------------------------------------------------
# 数据层（全部缓存，首次加载约 5–15 秒）
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner="加载行情与因子…")
def load_panels():
    universe = get_universe()
    prices = fetch_prices(universe["code"].tolist())
    clean = clean_prices(prices)
    panels = build_price_panels(clean)
    factors = build_factors(panels)
    industry = fetch_industry()
    return panels, factors, industry


@st.cache_data(show_spinner="构建合成因子…")
def build_composite(use_industry: bool):
    panels, factors, industry = load_panels()
    me = pd.DatetimeIndex(month_end_dates(panels["close"].index))
    rebal = me[(me >= pd.Timestamp(BACKTEST_START)) & (me <= pd.Timestamp(BACKTEST_END))]
    fwd = ana.forward_returns(panels["ret"], rebal)
    raw = {k: v.loc[v.index.isin(rebal)] for k, v in factors.items()}
    size = raw["amount_20"]
    neu = {
        k: neutralize(v, size, industry=industry if use_industry else None)
        for k, v in raw.items()
        if k != "amount_20"
    }
    table = pd.DataFrame(
        [dict(因子=k, **ana.ic_summary(ana.factor_ic(v, fwd, rebal))) for k, v in neu.items()]
    )
    signs = {r["因子"]: (1.0 if r["IC均值"] > 0 else -1.0) for _, r in table.iterrows()}
    zs = [cross_section_zscore(neu[k]) * signs[k] for k in neu]
    comp = sum(zs) / len(zs)
    return comp, fwd, table


@st.cache_data(show_spinner="回测中…")
def run_backtest(use_industry: bool, buffer_ratio: float, step: int):
    comp, fwd, _ = build_composite(use_industry)
    res = ana.buffered_backtest(
        comp, fwd, N_QUANTILES, buffer_ratio=buffer_ratio, step=step
    )
    net = ana.net_of_cost(res["ret"], res["turnover"], ONE_WAY_COST)
    per_year = 12 / step
    return {
        "gross": res["ret"],
        "net": net,
        "turnover": res["turnover"],
        "months": res["months"],
        "per_year": per_year,
        "gross_annual": ana.annualize(res["ret"], res["months"]),
        "net_annual": ana.annualize(net, res["months"]),
        "annual_turnover": float(res["turnover"].mean() * per_year),
        "sharpe": float(net.mean() / net.std() * np.sqrt(12)) if net.std() else np.nan,
        "mdd": ana.max_drawdown(ana.nav_from_returns(net)),
    }


# ----------------------------------------------------------------------------
# 页面一：研究结论
# ----------------------------------------------------------------------------
def page_summary():
    st.title("沪深300 多因子选股模型")
    st.caption(
        "300 只成分股 · 2020-01 至 2026-12 · 月末调仓 · "
        "行业+市值双重中性化 · 已扣交易成本"
    )

    perf_path = ROOT / "output" / "performance_summary.csv"
    fig_dir = ROOT / "output" / "figures"

    if not perf_path.exists():
        st.warning("还没跑流水线，先执行 `python scripts/run_pipeline.py`。")
        return

    perf = pd.read_csv(perf_path, index_col=0)
    q5 = perf.loc["多因子多头(Q5)"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("多头组合年化", f"{q5['年化收益']:.1%}", help="等权、月末调仓、未扣成本")
    c2.metric("相对等权超额", f"{perf.loc['超额(相对等权)', '年化收益']:.1%}")
    c3.metric("夏普比率", f"{q5['夏普比率']:.2f}")
    c4.metric("最大回撤", f"{q5['最大回撤']:.1%}")

    st.markdown(
        """
> **结论先说**：这不是一个能直接拿去实盘的高收益策略。
> 它的价值在于把每一笔收益都拆到了来源——多头 17.5% 的年化里，13.3% 是"等权持有成分股"本身，
> 真正能归因于选股的只有 4.6%。很多"高收益"策略报告，就是靠混淆这两笔账做出来的。
"""
    )

    left, right = st.columns(2)
    with left:
        st.subheader("分层组合净值")
        p = fig_dir / "03_quantile_nav.png"
        if p.exists():
            st.image(str(p), use_container_width=True)
    with right:
        st.subheader("中性化前后")
        p = fig_dir / "08_neutralize.png"
        if p.exists():
            st.image(str(p), use_container_width=True)

    st.subheader("绩效明细")
    st.dataframe(
        perf.style.format(
            {
                "累计收益": "{:.1%}",
                "年化收益": "{:.1%}",
                "年化波动": "{:.1%}",
                "夏普比率": "{:.2f}",
                "最大回撤": "{:.1%}",
                "卡玛比率": "{:.2f}",
                "月度胜率": "{:.1%}",
            }
        ),
        use_container_width=True,
    )

    st.subheader("样本内外对比")
    p = fig_dir / "09_sample_split.png"
    if p.exists():
        st.image(str(p), use_container_width=True)
    st.caption("因子方向只用样本内数据确定，样本外原样套用——这条是判断有没有过拟合的关键。")


# ----------------------------------------------------------------------------
# 页面二：个股透视
# ----------------------------------------------------------------------------
def page_stock():
    st.title("个股因子透视")
    st.caption("任选一只成分股，看它 8 个因子的历史走势，以及最新一期在 300 只里的排名位置。")

    panels, factors, _ = load_panels()
    codes = sorted(panels["close"].columns)
    code = st.selectbox("成分股代码", codes, index=codes.index("600519") if "600519" in codes else 0)

    close = panels["close"][code].dropna()
    ret = panels["ret"][code].dropna()

    c1, c2, c3 = st.columns(3)
    c1.metric("最新收盘", f"{close.iloc[-1]:.2f}")
    c2.metric("近一年收益", f"{(close.iloc[-1] / close.iloc[-244] - 1):.1%}" if len(close) > 244 else "—")
    c3.metric("近一年波动", f"{ret.tail(244).std() * np.sqrt(252):.1%}")

    st.subheader("价格与成交量")
    chart = pd.DataFrame(
        {"收盘价": close.tail(500), "成交额(亿)": (panels["amount"][code].tail(500) / 1e8)}
    )
    st.line_chart(chart, height=280)

    st.subheader("因子时序（已标准化）")
    pick = st.multiselect(
        "选择要看的因子",
        list(FACTOR_LABELS.values()),
        default=["5日反转", "20日波动率", "20日平均换手"],
    )
    inv = {v: k for k, v in FACTOR_LABELS.items()}
    series = {}
    for label in pick:
        z = cross_section_zscore(factors[inv[label]])[code].tail(500)
        series[label] = z
    if series:
        st.line_chart(pd.DataFrame(series), height=300)
        st.caption("z 值 = 该股票当日因子在 300 只成分股中的横截面标准分，0 表示处于中位。")

    st.subheader("最新一期排名")
    last = max(factors["momentum_20"].index)
    rows = []
    for key, label in FACTOR_LABELS.items():
        v = factors[key].loc[last].dropna()
        if code not in v.index or len(v) < 20:
            continue
        pct = float((v < v[code]).mean())
        rows.append(
            {
                "因子": label,
                "原始值": float(v[code]),
                "在 300 只中的分位": pct,
                "解读": "偏高" if pct > 0.67 else ("偏低" if pct < 0.33 else "居中"),
            }
        )
    st.dataframe(
        pd.DataFrame(rows).style.format({"原始值": "{:.4f}", "在 300 只中的分位": "{:.0%}"}),
        use_container_width=True,
    )
    st.caption(f"数据截至 {pd.Timestamp(last).date()}")


# ----------------------------------------------------------------------------
# 页面三：策略实验
# ----------------------------------------------------------------------------
def page_lab():
    st.title("策略实验室")
    st.caption("实时切换中性化方式、缓冲带宽度、调仓周期，重跑分层回测并扣减交易成本。")

    c1, c2, c3, c4 = st.columns(4)
    use_ind = c1.toggle("行业中性化", value=True, help="申万一级行业内去均值；关闭则只做市值中性化")
    use_buffer = c2.toggle("启用缓冲区", value=True, help="老持仓未跌出前 40% 就继续持有")
    step = c3.select_slider("调仓周期", options=[1, 2, 3, 6], value=1,
                            format_func=lambda x: f"{x} 个月")
    c4.metric("单边费率", f"{ONE_WAY_COST:.2%}")

    buffer_ratio = 2.0 if use_buffer else 1.0
    res = run_backtest(use_ind, buffer_ratio, step)

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("扣费前年化", f"{res['gross_annual']:.1%}")
    m2.metric("扣费后年化", f"{res['net_annual']:.1%}",
              delta=f"{(res['net_annual'] - res['gross_annual']) * 100:.1f} pp")
    m3.metric("年换手", f"{res['annual_turnover']:.0%}")
    m4.metric("扣费后夏普", f"{res['sharpe']:.2f}")

    nav_g = (1 + res["gross"]).cumprod()
    nav_n = (1 + res["net"]).cumprod()
    st.line_chart(pd.DataFrame({"扣费前": nav_g, "扣费后": nav_n}), height=340)

    st.subheader("逐期换手率")
    st.bar_chart(res["turnover"], height=200)

    st.markdown(
        f"""
**这一页想说明的事**：同一个因子，换个交易纪律就是另一个结果。
当前配置覆盖 {res['months']} 个月，共 {len(res['net'])} 个持有期，最大回撤 {res['mdd']:.1%}。
缓冲带能显著压低换手，但拉长调仓周期也会错过信号——最优点需要试出来，不能拍脑袋。
"""
    )
    if step >= 3 and use_buffer:
        st.info("季度调仓加缓冲带通常「太懒」，净收益反而不如只用一个。可以对比试试。")


# ----------------------------------------------------------------------------
PAGES = {
    "研究结论": page_summary,
    "个股透视": page_stock,
    "策略实验室": page_lab,
}

with st.sidebar:
    st.markdown("## 📈 多因子研究")
    st.caption("沪深300 · 8 因子 · 双重中性化")
    choice = st.radio("导航", list(PAGES), label_visibility="collapsed")
    st.divider()
    st.markdown(
        """
**技术栈**  
Python · pandas · numpy · scipy · matplotlib · Streamlit

**数据**  
腾讯财经日线 + 申万行业分类（经 akshare）

*仅供研究方法演示，不构成投资建议。*
"""
    )

PAGES[choice]()
