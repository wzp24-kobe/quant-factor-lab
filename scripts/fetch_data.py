"""数据抓取入口：python -m scripts.fetch_data 或直接运行本文件。"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

# 关闭 akshare 内部 tqdm 进度条，避免日志被刷屏
os.environ.setdefault("TQDM_DISABLE", "1")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import LOG_FILE
from src.data_loader import fetch_index, fetch_prices, get_universe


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


def main() -> None:
    setup_logging()
    log = logging.getLogger("fetch")
    universe = get_universe()
    log.info("股票池: %d 只", len(universe))
    prices = fetch_prices(universe["code"].tolist())
    log.info("行情: %d 行，%d 只", len(prices), prices["code"].nunique())
    index = fetch_index()
    log.info("基准: %d 行，%s ~ %s", len(index), index["date"].min().date(), index["date"].max().date())
    log.info("数据准备完成")


if __name__ == "__main__":
    main()
