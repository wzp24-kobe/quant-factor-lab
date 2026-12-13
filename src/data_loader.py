"""行情数据获取与本地缓存。

设计要点
--------
1. 所有外部请求都带重试与退避，避免数据源限流导致整条流水线中断；
2. 落盘为 gzip CSV，二次运行直接读缓存，可离线复现；
3. 统一列名与类型，脏数据（零成交、缺行、重复）在下游统一处理。
"""
from __future__ import annotations

import logging
import time
from typing import Iterable

import pandas as pd

from .config import (
    DATA_END,
    DATA_START,
    INDEX_FILE,
    INDUSTRY_FILE,
    PRICE_FILE,
    UNIVERSE_FILE,
    UNIVERSE_INDEX,
    BENCHMARK_INDEX,
)

log = logging.getLogger(__name__)

RETRY = 3
SLEEP = 0.4


def _ak():
    """惰性导入 akshare。

    只有真正需要联网抓数时才引入 akshare（依赖较重），
    这样只读本地缓存的 Demo / 回测环境无需安装它也能运行。
    """
    import akshare  # noqa: PLC0415

    return akshare


def to_sina_symbol(code: str) -> str:
    """6 位代码 -> 新浪格式（sh/sz 前缀）。"""
    code = str(code).zfill(6)
    if code.startswith(("6", "9")):
        return f"sh{code}"
    if code.startswith(("4", "8")):
        return f"bj{code}"
    return f"sz{code}"


def _retry(fn, *args, **kwargs):
    last = None
    for i in range(RETRY):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            last = exc
            wait = 2 ** i * 1.5
            log.warning("请求失败(%s/%s): %s，%.1fs 后重试", i + 1, RETRY, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"请求连续失败: {last}")


def get_universe() -> pd.DataFrame:
    """沪深300 成分股列表（以最近一次指数公司公布为准）。"""
    if UNIVERSE_FILE.exists():
        df = pd.read_csv(UNIVERSE_FILE, dtype={"code": str})
        log.info("成分股读缓存: %d 只", len(df))
        return df

    ak = _ak()
    raw = _retry(ak.index_stock_cons_csindex, symbol=UNIVERSE_INDEX)
    df = raw.rename(columns={"成分券代码": "code", "成分券名称": "name"})[["code", "name"]]
    df["code"] = df["code"].astype(str).str.zfill(6)
    df = df.drop_duplicates("code").reset_index(drop=True)
    UNIVERSE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(UNIVERSE_FILE, index=False, encoding="utf-8-sig")
    log.info("成分股拉取完成: %d 只", len(df))
    return df


def _fetch_one(code: str) -> pd.DataFrame:
    """单只个股前复权日线。

    数据源选用腾讯（web.ifzq.gtimg.cn）：
    - 东财 push2 接口对高频请求限流极严，几分钟内就会封 IP；
    - 新浪接口在我这里出现过长时间 hang 住不返回的问题；
    - 腾讯接口单只约 0.3~0.9s 稳定返回，且支持前复权。
    """
    ak = _ak()
    df = _retry(
        ak.stock_zh_a_hist_tx,
        symbol=to_sina_symbol(code),
        start_date=DATA_START,
        end_date=DATA_END,
        adjust="qfq",
    )
    if df is None or df.empty:
        return pd.DataFrame()

    keep = ["date", "open", "high", "low", "close", "volume", "amount", "turnover"]
    df = df[[c for c in keep if c in df.columns]].copy()
    df["code"] = code
    return df


def fetch_prices(codes: Iterable[str], force: bool = False) -> pd.DataFrame:
    """批量下载前复权日线，返回长表并落盘缓存。

    支持断点续跑：每 50 只写一次中间文件，中断后重跑会跳过已完成的股票。
    """
    codes = list(codes)
    if PRICE_FILE.exists() and not force:
        df = pd.read_csv(PRICE_FILE, dtype={"code": str}, parse_dates=["date"])
        log.info("行情读缓存: %d 行 / %d 只股票", len(df), df["code"].nunique())
        return df

    partial = PRICE_FILE.with_name("prices_partial.csv.gz")
    frames: list[pd.DataFrame] = []
    done_codes: set[str] = set()
    if partial.exists():
        prev = pd.read_csv(partial, dtype={"code": str}, parse_dates=["date"])
        frames.append(prev)
        done_codes = set(prev["code"].unique())
        log.info("检测到中间缓存，已完成 %d 只，继续", len(done_codes))

    def _flush() -> None:
        if not frames:
            return
        out = pd.concat(frames, ignore_index=True)
        out = out.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
        out.to_csv(partial, index=False, compression="gzip")

    failed = []
    todo = [c for c in codes if c not in done_codes]
    total = len(todo)
    for i, code in enumerate(todo, 1):
        try:
            one = _fetch_one(code)
            if not one.empty:
                frames.append(one)
        except Exception as exc:  # noqa: BLE001
            failed.append((code, str(exc)[:80]))
        if i % 50 == 0 or i == total:
            _flush()
            log.info("行情下载进度 %d/%d（累计 %d 只），失败 %d", i, total, len(done_codes) + i, len(failed))
        time.sleep(SLEEP)

    if not frames:
        raise RuntimeError("未获取到任何行情数据")

    df = pd.concat(frames, ignore_index=True)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(["code", "date"]).sort_values(["code", "date"])
    PRICE_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(PRICE_FILE, index=False, compression="gzip")
    partial.unlink(missing_ok=True)
    log.info("行情落盘: %d 行 / %d 只股票，失败 %d 只", len(df), df["code"].nunique(), len(failed))
    if failed:
        log.warning("失败清单(前10): %s", failed[:10])
    return df


SW_L1 = {
    "801010": "农林牧渔", "801030": "基础化工", "801040": "钢铁", "801050": "有色金属",
    "801080": "电子", "801110": "家用电器", "801120": "食品饮料", "801130": "纺织服饰",
    "801140": "轻工制造", "801150": "医药生物", "801160": "公用事业", "801170": "交通运输",
    "801180": "房地产", "801200": "商贸零售", "801210": "社会服务", "801230": "综合",
    "801710": "建筑材料", "801720": "建筑装饰", "801730": "电力设备", "801740": "国防军工",
    "801750": "计算机", "801760": "传媒", "801770": "通信", "801780": "银行",
    "801790": "非银金融", "801880": "汽车", "801890": "机械设备", "801950": "煤炭",
    "801960": "石油石化", "801970": "环保", "801980": "美容护理",
}


def fetch_industry() -> dict[str, str]:
    """申万一级行业映射（code -> 行业名）。

    逐个行业指数拉成分股，共 31 次请求。行业分类为当前时点快照，
    历史行业变更未追溯（对中性化的影响可忽略）。
    """
    if INDUSTRY_FILE.exists():
        df = pd.read_csv(INDUSTRY_FILE, dtype={"code": str})
        log.info("行业映射读缓存: %d 只", len(df))
        return dict(zip(df["code"].str.zfill(6), df["industry"]))

    ak = _ak()
    rows, failed = [], []
    for code, name in SW_L1.items():
        try:
            df = _retry(ak.index_component_sw, symbol=code)
            for c in df["证券代码"]:
                rows.append({"code": str(c).zfill(6), "industry": name})
        except Exception as exc:  # noqa: BLE001
            failed.append((name, str(exc)[:60]))
        time.sleep(SLEEP)

    if not rows:
        raise RuntimeError("行业分类获取失败")
    out = pd.DataFrame(rows).drop_duplicates("code")
    out.to_csv(INDUSTRY_FILE, index=False, encoding="utf-8-sig")
    log.info("行业映射落盘: %d 只，失败行业 %d 个", len(out), len(failed))
    return dict(zip(out["code"], out["industry"]))


def fetch_index() -> pd.DataFrame:
    """沪深300 指数日线，作回测基准。"""
    if INDEX_FILE.exists():
        return pd.read_csv(INDEX_FILE, parse_dates=["date"])

    ak = _ak()
    raw = _retry(ak.index_zh_daily_sina, symbol=f"sh{BENCHMARK_INDEX}")
    df = raw.rename(columns={"date": "date", "close": "close"})[["date", "close"]].copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[
        (df["date"] >= pd.Timestamp(DATA_START)) & (df["date"] <= pd.Timestamp(DATA_END))
    ]
    df = df.sort_values("date").reset_index(drop=True)
    df.to_csv(INDEX_FILE, index=False, encoding="utf-8-sig")
    log.info("基准指数落盘: %d 行", len(df))
    return df
