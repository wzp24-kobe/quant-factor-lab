"""全局配置：路径、股票池、时间区间、因子与回测参数。"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "cache"
FIG_DIR = ROOT / "output" / "figures"
REPORT_DIR = ROOT / "reports"

PRICE_FILE = DATA_DIR / "hs300_daily.csv.gz"
INDEX_FILE = DATA_DIR / "hs300_index.csv"
UNIVERSE_FILE = DATA_DIR / "hs300_universe.csv"
INDUSTRY_FILE = DATA_DIR / "sw_industry.csv"
LOG_FILE = ROOT / "output" / "pipeline.log"

# ---- 数据窗口 -------------------------------------------------------------
# 多抓一年做因子预热（动量因子最长回看 120 个交易日）
DATA_START = "20200101"
DATA_END = "20261231"
# 回测样本区间：预热期结束之后
BACKTEST_START = "2021-01-01"
BACKTEST_END = "2026-12-12"

BENCHMARK_INDEX = "000300"      # 沪深300
UNIVERSE_INDEX = "000300"

# ---- 因子定义 -------------------------------------------------------------
# 每个因子给出 (显示名, 方向提示)；方向在样本内用 IC 符号自动判定，不预设
FACTORS = {
    "momentum_120": "120日动量",
    "momentum_20": "20日动量",
    "reversal_5": "5日反转",
    "volatility_20": "20日波动率",
    "turnover_20": "20日平均换手",
    "amount_20": "20日成交额规模",
    "max_ret_20": "20日最大单日涨幅",
    "pv_corr_20": "量价相关性",
}

# ---- 回测参数 -------------------------------------------------------------
N_QUANTILES = 5          # 分层数
MIN_STOCKS_PER_DATE = 100  # 截面股票数下限，低于此值该期跳过
ANNUAL_TRADING_DAYS = 244
RISK_FREE_RATE = 0.02

# 样本内 / 样本外切分（用于检验因子是否过拟合）
IN_SAMPLE_END = "2024-06-30"

# 交易成本：单边综合费率（佣金 + 印花税 + 冲击成本），用于净收益估算
ONE_WAY_COST = 0.0015

# ---- 绘图 -----------------------------------------------------------------
FIG_DPI = 160
FONT_CANDIDATES = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Arial Unicode MS"]
