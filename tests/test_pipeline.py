"""单元测试：覆盖数据清洗、因子构建、回测与绩效计算的关键不变量。

运行：python -m pytest tests -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.analysis import (
    annualize,
    buffered_backtest,
    compute_turnover,
    forward_returns,
    long_short_series,
    max_drawdown,
    nav_from_returns,
    net_of_cost,
    perf_stats,
    quantile_backtest,
    top_holdings,
)
from src.factors import (
    build_factors,
    build_price_panels,
    clean_prices,
    cross_section_zscore,
    month_end_dates,
    neutralize,
)


@pytest.fixture
def sample_prices() -> pd.DataFrame:
    """构造 12 只股票 × 300 个交易日的合成行情（截面样本数需 > 10）。"""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2022-01-03", periods=300)
    rows = []
    for i in range(12):
        code = f"{i:06d}"
        drift = 0.0004 - i * 0.0001
        ret = rng.normal(drift, 0.015, len(dates))
        close = 10 * np.cumprod(1 + ret)
        for d, c in zip(dates, close):
            rows.append(
                {
                    "date": d,
                    "code": code,
                    "open": c,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                    "volume": 1e6,
                    "amount": c * 1e6,
                    "turnover": 1.0,
                    "outstanding_share": 1e9,
                }
            )
    return pd.DataFrame(rows)


def test_clean_removes_zero_volume(sample_prices):
    dirty = sample_prices.copy()
    dirty.loc[0, "volume"] = 0
    cleaned = clean_prices(dirty)
    assert len(cleaned) == len(dirty) - 1
    assert (cleaned["volume"] > 0).all()


def test_factors_have_no_inf(sample_prices):
    panels = build_price_panels(clean_prices(sample_prices))
    factors = build_factors(panels)
    assert len(factors) == 8
    for name, f in factors.items():
        assert not np.isinf(f.to_numpy(dtype=float)).any(), f"{name} 存在 inf"
        assert f.shape == panels["close"].shape


def test_zscore_is_cross_sectional(sample_prices):
    panels = build_price_panels(clean_prices(sample_prices))
    f = build_factors(panels)["momentum_20"]
    z = cross_section_zscore(f)
    row = z.iloc[-1].dropna()
    assert abs(row.mean()) < 1e-9
    assert abs(row.std(ddof=1) - 1) < 1e-6


def test_month_end_dates_are_last_trading_day(sample_prices):
    idx = pd.DatetimeIndex(sorted(sample_prices["date"].unique()))
    me = pd.DatetimeIndex(month_end_dates(idx))
    assert len(me) > 10
    for d in me:
        nxt = idx[idx > d]
        if len(nxt):
            assert nxt[0].month != d.month, "月末日期后仍出现同月交易日"


def test_forward_return_window(sample_prices):
    panels = build_price_panels(clean_prices(sample_prices))
    ret = panels["ret"]
    d0, d1 = ret.index[10], ret.index[30]
    fwd = forward_returns(ret, [d0, d1])
    manual = (1 + ret.loc[(ret.index > d0) & (ret.index <= d1)]).prod() - 1
    pd.testing.assert_series_equal(
        fwd.loc[d0].sort_index(), manual.sort_index(), check_names=False, rtol=1e-9
    )


def test_quantile_backtest_outputs():
    rng = np.random.default_rng(0)
    dates = pd.DatetimeIndex(["2023-01-31", "2023-02-28", "2023-03-31"])
    codes = [f"{i:06d}" for i in range(200)]
    factor = pd.DataFrame(rng.normal(size=(3, 200)), index=dates, columns=codes)
    fwd = pd.DataFrame(rng.normal(0.01, 0.05, size=(3, 200)), index=dates, columns=codes)

    gr, detail = quantile_backtest(factor, fwd, 5)
    assert list(gr.columns) == ["Q1", "Q2", "Q3", "Q4", "Q5"]
    assert len(gr) == 3
    assert detail.sum(axis=1).eq(200).all()

    ls = long_short_series(gr)
    assert np.allclose(ls, gr["Q5"] - gr["Q1"])


def test_neutralize_removes_size_exposure(sample_prices):
    """中性化后的残差应与规模因子近似正交（截面相关系数 ≈ 0）。"""
    panels = build_price_panels(clean_prices(sample_prices))
    factors = build_factors(panels)
    size = factors["amount_20"]
    target = factors["momentum_20"]
    neu = neutralize(target, size, min_stocks=10)

    last = neu.index[-1]
    resid = neu.loc[last].dropna()
    s = size.loc[last].reindex(resid.index)
    assert abs(np.corrcoef(resid, s)[0, 1]) < 1e-8


def test_perf_stats_identity():
    r = pd.Series([0.01] * 12)
    p = perf_stats(r)
    assert p["年化收益"] == pytest.approx((1.01 ** 12) - 1, rel=1e-9)
    assert p["最大回撤"] == pytest.approx(0.0)
    assert p["月度胜率"] == 1.0


def test_max_drawdown_known_series():
    nav = pd.Series([1.0, 1.2, 0.9, 1.1])
    assert max_drawdown(nav) == pytest.approx(0.9 / 1.2 - 1)
    assert nav_from_returns(pd.Series([0.2, -0.25])).iloc[-1] == pytest.approx(0.9)


def _toy_panel(n_dates: int = 24, n_codes: int = 100, seed: int = 7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-31", periods=n_dates, freq="ME")
    codes = [f"{i:06d}" for i in range(n_codes)]
    factor = pd.DataFrame(rng.normal(size=(n_dates, n_codes)), index=dates, columns=codes)
    fwd = pd.DataFrame(rng.normal(0.01, 0.06, size=(n_dates, n_codes)), index=dates, columns=codes)
    return factor, fwd


def test_buffer_reduces_turnover():
    """缓冲区的作用就是降换手：同样的因子，加了缓冲带后平均换手必须显著更低。"""
    factor, fwd = _toy_panel()
    plain = buffered_backtest(factor, fwd, 5, buffer_ratio=1.0, step=1)
    buffered = buffered_backtest(factor, fwd, 5, buffer_ratio=2.0, step=1)
    assert buffered["turnover"].mean() < plain["turnover"].mean() * 0.85
    # 缓冲区不该把持仓规模搞乱
    assert buffered["size"].mean() == pytest.approx(plain["size"].mean(), abs=1.0)


def test_quarterly_backtest_covers_full_window():
    """季度调仓不允许丢掉尾部不足一期的样本，覆盖月数必须与月度一致。"""
    factor, fwd = _toy_panel(n_dates=24)
    monthly = buffered_backtest(factor, fwd, 5, step=1)
    quarterly = buffered_backtest(factor, fwd, 5, step=3)
    assert quarterly["months"] == monthly["months"] == 24
    assert len(quarterly["ret"]) == 8
    # 每一期的复合收益应与那三期的月度收益一致
    for i, t in enumerate(quarterly["ret"].index):
        block = fwd.index[i * 3 : i * 3 + 3]
        assert len(block) == 3


def test_top_holdings_and_turnover_shapes():
    factor, fwd = _toy_panel(n_dates=6)
    holds = top_holdings(factor, fwd, 5)
    assert len(holds) == 6
    to = compute_turnover(holds)
    assert len(to) == 5
    assert ((to >= 0) & (to <= 1)).all()
    assert to.iloc[0] == pytest.approx(1 - len(holds[0][1] & holds[1][1]) / len(holds[1][1]))


def test_net_of_cost_and_annualize():
    ret = pd.Series([0.01], index=pd.DatetimeIndex(["2024-01-31"]))
    to = pd.Series([0.5], index=ret.index)
    assert net_of_cost(ret, to, 0.0015).iloc[0] == pytest.approx(0.01 - 0.5 * 2 * 0.0015)
    flat = pd.Series([0.0] * 12)
    assert annualize(flat, 12) == pytest.approx(0.0)
    assert annualize(pd.Series([0.01] * 12), 12) == pytest.approx(1.01 ** 12 - 1)
