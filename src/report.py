"""图表输出：统一视觉风格，保证每张图能直接放进研究报告或 PPT。"""
from __future__ import annotations

import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd

from .config import FIG_DIR, FIG_DPI, FONT_CANDIDATES

log = logging.getLogger(__name__)

# 配色：低饱和专业色板
C_MAIN = "#1f3864"
C_ACCENT = "#c00000"
C_UP = "#c0392b"
C_DOWN = "#2e8b57"
C_GREY = "#8c8c8c"
SEQ = ["#1f3864", "#2e5f9e", "#5b8fc9", "#a8c4e0", "#d6e2f0"]


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.sans-serif": FONT_CANDIDATES,
            "font.family": "sans-serif",
            "axes.unicode_minus": False,
            "figure.dpi": 110,
            "savefig.dpi": FIG_DPI,
            "axes.edgecolor": "#cccccc",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#eaeaea",
            "grid.linewidth": 0.7,
            "axes.axisbelow": True,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.titlecolor": "#1a1a1a",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
        }
    )


def _save(fig, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    log.info("图表已保存: %s", path.name)
    return path


def _pct_axis(ax, decimals: int = 0):
    ax.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"{v*100:.{decimals}f}%"))


def plot_ic_bars(ic_table: pd.DataFrame, path_name: str = "01_factor_ic.png") -> Path:
    """各因子 Rank IC 均值 + t 值。"""
    df = ic_table.sort_values("IC均值")
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = [C_ACCENT if v < 0 else C_MAIN for v in df["IC均值"]]
    bars = ax.barh(df["因子"], df["IC均值"], color=colors, height=0.6)
    ax.axvline(0, color="#333333", lw=0.9)
    for bar, t in zip(bars, df["t值"]):
        w = bar.get_width()
        ax.text(
            w + (0.003 if w >= 0 else -0.003),
            bar.get_y() + bar.get_height() / 2,
            f"{w:+.3f}  (t={t:+.1f})",
            va="center",
            ha="left" if w >= 0 else "right",
            fontsize=8.5,
            color="#444444",
        )
    ax.set_title("因子 Rank IC 均值与显著性", pad=14)
    ax.set_xlabel("月度 Rank IC 均值（|t| > 2 视为显著）")
    ax.set_xlim(df["IC均值"].min() * 1.45, df["IC均值"].max() * 1.45)
    ax.grid(axis="y", visible=False)
    return _save(fig, path_name)


def plot_ic_series(ic_dict: dict[str, pd.Series], path_name: str = "02_ic_series.png") -> Path:
    """选定因子的 IC 时序与累计 IC。"""
    n = len(ic_dict)
    fig, axes = plt.subplots(n, 2, figsize=(12, 2.6 * n), squeeze=False)
    for i, (name, ic) in enumerate(ic_dict.items()):
        ax1, ax2 = axes[i]
        ax1.bar(ic.index, ic.values, width=20, color=np.where(ic.values >= 0, C_MAIN, C_ACCENT), alpha=0.85)
        ax1.axhline(0, color="#333333", lw=0.8)
        ax1.axhline(ic.mean(), color="#e08a1e", lw=1.2, ls="--", label=f"均值 {ic.mean():+.3f}")
        ax1.set_title(f"{name}｜逐月 Rank IC", fontsize=11)
        ax1.legend(loc="upper left")

        cum = ic.cumsum()
        ax2.plot(cum.index, cum.values, color=C_MAIN, lw=1.6)
        ax2.fill_between(cum.index, 0, cum.values, color=C_MAIN, alpha=0.12)
        ax2.set_title(f"{name}｜累计 IC", fontsize=11)
    fig.suptitle("因子信息系数（IC）时间序列", fontsize=14, fontweight="bold", y=1.005)
    return _save(fig, path_name)


def plot_quantile_nav(
    group_ret: pd.DataFrame, factor_label: str, path_name: str = "03_quantile_nav.png"
) -> Path:
    """分层组合净值曲线（Q1 最低 → Q5 最高）。"""
    fig, ax = plt.subplots(figsize=(10, 5.4))
    navs = (1 + group_ret).cumprod()
    labels = list(navs.columns)
    for i, col in enumerate(labels):
        color = SEQ[min(i, len(SEQ) - 1)]
        lw = 2.2 if col in (labels[0], labels[-1]) else 1.3
        ax.plot(navs.index, navs[col], color=color, lw=lw, label=f"{col}（{navs[col].iloc[-1]:.2f}）")
    ax.set_title(f"{factor_label}｜五分层组合净值（等权，月度调仓）", pad=12)
    ax.set_ylabel("净值（起点 = 1）")
    ax.legend(loc="upper left", ncol=2)
    ax.axhline(1, color="#999999", lw=0.8, ls=":")
    return _save(fig, path_name)


def plot_long_short(nav_ls: pd.Series, nav_bench: pd.Series, path_name: str = "04_long_short.png") -> Path:
    """多空组合净值与回撤。"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"height_ratios": [2.2, 1]}
    )
    ax1.plot(nav_ls.index, nav_ls.values, color=C_ACCENT, lw=2.0, label=f"多空组合（{nav_ls.iloc[-1]:.2f}）")
    ax1.plot(nav_bench.index, nav_bench.values, color=C_GREY, lw=1.4, label=f"沪深300（{nav_bench.iloc[-1]:.2f}）")
    ax1.axhline(1, color="#999999", lw=0.8, ls=":")
    ax1.set_title("多空组合 vs 基准指数｜净值对比", pad=12)
    ax1.legend(loc="upper left")

    dd = nav_ls / nav_ls.cummax() - 1
    ax2.fill_between(dd.index, dd.values, 0, color=C_ACCENT, alpha=0.25)
    ax2.plot(dd.index, dd.values, color=C_ACCENT, lw=1.1)
    ax2.set_title("多空组合回撤", fontsize=11)
    _pct_axis(ax2)
    return _save(fig, path_name)


def plot_ic_compare(orig: pd.DataFrame, neu: pd.DataFrame, path_name: str = "01_factor_ic.png") -> Path:
    """中性化前后 IC 对比（分组柱状图）。"""
    # 规模因子被用作中性化基准，不进入对比（中性化后恒为 0）
    shared = set(neu["因子"])
    factors = [f for f in orig["因子"] if f in shared]
    o = orig.set_index("因子").loc[factors]
    n = neu.set_index("因子").loc[factors]
    x = np.arange(len(factors))
    w = 0.38

    fig, ax = plt.subplots(figsize=(11, 5.2))
    b1 = ax.bar(x - w / 2, o["IC均值"], w, label="原始因子", color="#a8c4e0")
    b2 = ax.bar(x + w / 2, n["IC均值"], w, label="双重中性化后", color=C_MAIN)
    ax.axhline(0, color="#333333", lw=0.9)
    for bars, tbl in [(b1, o), (b2, n)]:
        for bar, (_, row) in zip(bars, tbl.iterrows()):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + (0.0025 if h >= 0 else -0.0025),
                f"{row['IC均值']:+.3f}\nt={row['t值']:+.1f}",
                ha="center",
                va="bottom" if h >= 0 else "top",
                fontsize=7.2,
                color="#333333",
            )
    ax.set_xticks(x, factors, fontsize=8.6, rotation=12)
    ax.set_ylabel("月度 Rank IC 均值")
    ax.set_title("因子有效性：原始 vs 双重中性化（行业 + 市值）", pad=14)
    ax.legend(loc="upper right", ncol=2)
    ax.grid(axis="x", visible=False)
    lo = min(o["IC均值"].min(), n["IC均值"].min())
    hi = max(o["IC均值"].max(), n["IC均值"].max())
    pad = (hi - lo) * 0.35 + 0.005
    ax.set_ylim(lo - pad, hi + pad)
    return _save(fig, path_name)


def plot_before_after(gr_before: pd.DataFrame, gr_after: pd.DataFrame, path_name: str = "08_neutralize.png") -> Path:
    """中性化前后分层月均收益对比。"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, gr, title in [
        (axes[0], gr_before, "中性化前"),
        (axes[1], gr_after, "行业+市值双重中性化后"),
    ]:
        m = gr.mean()
        colors = SEQ[: len(m)]
        bars = ax.bar(m.index, m.values, color=colors, width=0.62)
        for b, v in zip(bars, m.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v*100:.2f}%", ha="center",
                    va="bottom" if v >= 0 else "top", fontsize=8.5)
        ax.axhline(0, color="#333333", lw=0.8)
        ax.set_title(f"{title}｜分层月均收益", fontsize=11)
        _pct_axis(ax, 1)
        ax.grid(axis="x", visible=False)
    fig.suptitle("双重中性化前后的分层收益结构", fontsize=13, fontweight="bold")
    return _save(fig, path_name)


def plot_sample_split(
    cum_ic: pd.Series,
    nav_ls: pd.Series,
    split_date: pd.Timestamp,
    path_name: str = "09_sample_split.png",
) -> Path:
    """样本内 / 样本外表现对比：累计 IC 与多空净值分段着色。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    for ax, series, title, ylab in [
        (axes[0], cum_ic, "累计 IC", "累计 Rank IC"),
        (axes[1], nav_ls, "多空组合净值", "净值"),
    ]:
        inside = series[series.index <= split_date]
        outside = series[series.index > split_date]
        ax.plot(inside.index, inside.values, color=C_MAIN, lw=2.0, label="样本内")
        if len(outside):
            # 承接上一段末值，避免断线
            bridge = pd.concat([inside.tail(1), outside])
            ax.plot(bridge.index, bridge.values, color=C_ACCENT, lw=2.0, label="样本外")
        ax.axvline(split_date, color="#888888", ls="--", lw=1.1)
        ax.set_title(title, fontsize=12)
        ax.set_ylabel(ylab)
        ax.legend(loc="upper left")
    axes[1].axhline(1, color="#999999", lw=0.8, ls=":")
    fig.suptitle("样本内 vs 样本外：因子是否过拟合的试金石", fontsize=13.5, fontweight="bold")
    return _save(fig, path_name)


def plot_cost_impact(
    turnover: pd.Series,
    nav_gross: pd.Series,
    nav_net: pd.Series,
    path_name: str = "10_cost_impact.png",
) -> Path:
    """换手率与交易成本对净值的侵蚀。"""
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(10.5, 6.2), sharex=True, gridspec_kw={"height_ratios": [1, 2]}
    )
    ax1.bar(turnover.index, turnover.values, width=22, color="#8fa8c8")
    ax1.axhline(turnover.mean(), color=C_ACCENT, ls="--", lw=1.2, label=f"均值 {turnover.mean():.1%}")
    ax1.set_title("逐期换手率", fontsize=12)
    ax1.legend(loc="upper left")
    _pct_axis(ax1)

    ax2.plot(nav_gross.index, nav_gross.values, color=C_MAIN, lw=1.8,
             label=f"毛收益净值（{nav_gross.iloc[-1]:.2f}）")
    ax2.plot(nav_net.index, nav_net.values, color=C_ACCENT, lw=1.8,
             label=f"扣费后净值（{nav_net.iloc[-1]:.2f}）")
    ax2.axhline(1, color="#999999", lw=0.8, ls=":")
    ax2.set_title("交易成本对多头组合净值的侵蚀（Q5）", fontsize=12)
    ax2.legend(loc="upper left")
    return _save(fig, path_name)


def plot_industry_exposure(
    industry_counts: pd.Series,
    factor_by_industry: pd.Series,
    path_name: str = "11_industry.png",
) -> Path:
    """行业分布与因子在各行业的暴露（中性化效果的可视化体检）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 0.9 + 0.34 * len(industry_counts)))

    ax1.barh(industry_counts.index[::-1], industry_counts.values[::-1], color=C_MAIN, height=0.62)
    ax1.set_title("股票池行业分布（只数）", fontsize=12)
    ax1.grid(axis="y", visible=False)
    for y, v in enumerate(industry_counts.values[::-1]):
        ax1.text(v, y, f" {v}", va="center", fontsize=8)

    colors = [C_ACCENT if v < 0 else C_MAIN for v in factor_by_industry.values[::-1]]
    ax2.barh(factor_by_industry.index[::-1], factor_by_industry.values[::-1], color=colors, height=0.62)
    ax2.axvline(0, color="#333333", lw=0.9)
    ax2.set_title("合成因子在各行业的平均暴露（中性化后应接近 0）", fontsize=12)
    ax2.grid(axis="y", visible=False)
    fig.suptitle("行业中性化体检", fontsize=13.5, fontweight="bold")
    return _save(fig, path_name)


def plot_strategy_variants(
    variants: dict[str, dict],
    path_name: str = "12_strategy_variants.png",
) -> Path:
    """策略工程化对比：缓冲区 / 季度调仓对净值与换手的影响。"""
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(13.2, 5.0), gridspec_kw={"width_ratios": [1.55, 1]}
    )

    palette = ["#1f3864", "#2e75b6", "#c00000", "#e69138"]
    for (label, d), color in zip(variants.items(), palette):
        nav = (1 + d["ret"]).cumprod()
        ax1.plot(nav.index, nav.values, lw=1.9, color=color,
                 label=f"{label}（净年化 {d['net_annual']:.1%}）")
    ax1.axhline(1, color="#999999", lw=0.8, ls=":")
    ax1.set_title("不同交易纪律下的净值（已扣成本）", fontsize=12)
    ax1.set_ylabel("净值")
    ax1.legend(loc="upper left", fontsize=9)

    labels = list(variants.keys())
    x = np.arange(len(labels))
    w = 0.36
    ax2.bar(x - w / 2, [variants[k]["gross_annual"] for k in labels], w,
            label="扣费前", color="#8fa8c8")
    ax2.bar(x + w / 2, [variants[k]["net_annual"] for k in labels], w,
            label="扣费后", color=C_ACCENT)
    for i, k in enumerate(labels):
        ax2.text(i - w / 2, variants[k]["gross_annual"] + 0.004,
                 f"{variants[k]['gross_annual']:.1%}", ha="center", va="bottom", fontsize=8)
        ax2.text(i + w / 2, variants[k]["net_annual"] + 0.004,
                 f"{variants[k]['net_annual']:.1%}", ha="center", va="bottom", fontsize=8,
                 color=C_ACCENT, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(
        [f"{k}\n换手 {variants[k]['annual_turnover']:.0%}" for k in labels], fontsize=8.5
    )
    ax2.set_ylim(0, max(v["gross_annual"] for v in variants.values()) * 1.28)
    ax2.set_ylabel("年化收益")
    ax2.set_title("年化收益：成本吃掉多少", fontsize=12)
    ax2.legend(loc="upper right", fontsize=9, framealpha=0.9)
    _pct_axis(ax2)

    fig.suptitle("同一批因子，换个交易纪律就换一个结果", fontsize=13.5, fontweight="bold")
    fig.tight_layout()
    return _save(fig, path_name)


def plot_annual_return(group_ret: pd.DataFrame, path_name: str = "05_annual_return.png") -> Path:
    """各层分年度收益热力图。"""
    annual = group_ret.groupby(group_ret.index.year).apply(lambda x: (1 + x).prod() - 1)
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    data = annual.T.values
    vmax = np.nanmax(np.abs(data))
    im = ax.imshow(data, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(annual.index)), annual.index)
    ax.set_yticks(range(len(annual.columns)), annual.columns)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if not np.isnan(data[i, j]):
                ax.text(j, i, f"{data[i, j]*100:.1f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if abs(data[i, j]) > vmax * 0.55 else "#222222")
    ax.set_title("五分层组合分年度收益", pad=12)
    ax.grid(False)
    fig.colorbar(im, ax=ax, format=mtick.PercentFormatter(1.0), shrink=0.85)
    return _save(fig, path_name)


def plot_corr(corr: pd.DataFrame, path_name: str = "06_factor_corr.png") -> Path:
    """因子截面相关性热力图。"""
    fig, ax = plt.subplots(figsize=(7.6, 6.2))
    im = ax.imshow(corr.values, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(corr)), corr.index)
    for i in range(len(corr)):
        for j in range(len(corr)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(corr.values[i, j]) > 0.55 else "#222222")
    ax.set_title("因子相关性矩阵（月度截面 Rank 相关）", pad=12)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.85)
    return _save(fig, path_name)


def plot_monthly_heatmap(ls_ret: pd.Series, path_name: str = "07_monthly_heatmap.png") -> Path:
    """多空组合月度收益热力图（年 × 月）。"""
    df = ls_ret.to_frame("r")
    df["year"] = df.index.year
    df["month"] = df.index.month
    pivot = df.pivot_table(index="year", columns="month", values="r", aggfunc="first")
    pivot = pivot.reindex(columns=range(1, 13))

    fig, ax = plt.subplots(figsize=(9, 1.1 + 0.62 * len(pivot)))
    vmax = np.nanmax(np.abs(pivot.values))
    im = ax.imshow(pivot.values, cmap="RdYlGn_r", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(12), [f"{m}月" for m in range(1, 13)])
    ax.set_yticks(range(len(pivot)), pivot.index)
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            v = pivot.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.1f}", ha="center", va="center", fontsize=8,
                        color="white" if abs(v) > vmax * 0.55 else "#222222")
    ax.set_title("多空组合月度收益（%）", pad=12)
    ax.grid(False)
    fig.colorbar(im, ax=ax, format=mtick.PercentFormatter(1.0), shrink=0.9)
    return _save(fig, path_name)
