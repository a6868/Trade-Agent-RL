# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "akshare>=1.18",
#     "pyqlib",
#     "numpy",
#     "pandas",
# ]
# ///
"""Qlib A 股数据一键初始化。

功能:
1. 从 chenditc/investment_data 下载个股数据 (Qlib bin 格式)
2. 从 AKShare 补充指数和 ETF 数据
3. 验证数据完整性

用法 (使用 uv 自动管理独立环境，无需 pyproject.toml):
    uv run scripts/setup_qlib.py                    # 默认: 最新版本
    uv run scripts/setup_qlib.py --release 2026-02-14
    uv run scripts/setup_qlib.py --skip-download    # 只补充指数/ETF
    uv run scripts/setup_qlib.py --overwrite        # 覆盖已有指数/ETF
"""

from __future__ import annotations

import argparse
import json
import logging
import struct
import subprocess
import sys
import tarfile
import time
from pathlib import Path
from typing import Callable
from urllib.request import urlopen

import akshare as ak
import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── 配置 ──────────────────────────────────────────────────────

CHENDITC_REPO = "chenditc/investment_data"
DEFAULT_QLIB_DIR = "data/qlib_data/cn_data"

INDEXES: dict[str, str] = {
    "000001": "sh000001",  # 上证指数 (小写匹配 chenditc 格式)
    "000016": "sh000016",  # 上证50
    "000688": "sh000688",  # 科创50
    "399001": "sz399001",  # 深证成指
    "399006": "sz399006",  # 创业板指
    "399303": "sz399303",  # 国证2000
}

ETFS: dict[str, str] = {
    "510050": "sh510050",  # 50ETF (小写匹配 chenditc 格式)
    "510300": "sh510300",  # 沪深300ETF
    "510500": "sh510500",  # 中证500ETF
    "512100": "sh512100",  # 中证1000ETF
    "159915": "sz159915",  # 创业板ETF
    "159919": "sz159919",  # 沪深300ETF(深)
    "588000": "sh588000",  # 科创50ETF
    "588080": "sh588080",  # 科创板50ETF
    "513050": "sh513050",  # 中概互联网ETF
    "513100": "sh513100",  # 纳指ETF
    "518880": "sh518880",  # 黄金ETF
    "511010": "sh511010",  # 国债ETF
    "159869": "sz159869",  # 游戏ETF
    "512660": "sh512660",  # 军工ETF
    "512690": "sh512690",  # 酒ETF
    "515790": "sh515790",  # 光伏ETF
    "512480": "sh512480",  # 半导体ETF
    "562500": "sh562500",  # 机器人ETF
    "159632": "sz159632",  # 中证A500ETF
}


# ── 第一步: 下载 chenditc 个股数据 ───────────────────────────

def get_latest_release() -> str:
    """获取 chenditc/investment_data 最新 release tag。"""
    url = f"https://api.github.com/repos/{CHENDITC_REPO}/releases/latest"
    with urlopen(url) as resp:
        data = json.loads(resp.read())
    return data["tag_name"]


def download_chenditc(qlib_dir: Path, release: str) -> None:
    """下载并解压 chenditc/investment_data 数据。"""
    download_url = f"https://github.com/{CHENDITC_REPO}/releases/download/{release}/qlib_bin.tar.gz"
    cache_path = Path(f"/tmp/qlib_bin_{release}.tar.gz")

    if cache_path.exists():
        logger.info(f"  使用已缓存: {cache_path}")
    else:
        logger.info("  下载 qlib_bin.tar.gz (~500MB)...")
        logger.info(f"  URL: {download_url}")
        # 用 curl 下载以显示进度条
        subprocess.run(["curl", "-L", "--progress-bar", "-o", str(cache_path), download_url], check=True)

    logger.info(f"  解压到 {qlib_dir}...")
    if qlib_dir.exists():
        import shutil

        shutil.rmtree(qlib_dir)
    qlib_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(cache_path, "r:gz") as tar:
        # strip-components=1 的 Python 等价实现
        for member in tar.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) > 1:
                member.name = parts[1]
                tar.extract(member, qlib_dir)

    size_mb = sum(f.stat().st_size for f in qlib_dir.rglob("*") if f.is_file()) / 1024 / 1024
    logger.info(f"  解压完成 ({size_mb:.0f}MB)")


# ── 第 1.5 步: 将前复权价转换为实际价格 ──────────────────────


def read_bin_file(path: Path) -> tuple[int, np.ndarray]:
    """读取 Qlib bin 文件，返回 (start_index, float32 数组)。"""
    with open(path, "rb") as f:
        start_index = int(struct.unpack("<f", f.read(4))[0])
        data = np.frombuffer(f.read(), dtype=np.float32).copy()
    return start_index, data


def convert_adjusted_to_actual(qlib_dir: Path) -> None:
    """将 chenditc 的前复权价格转换为实际价格。

    chenditc/investment_data 存储的是前复权（forward-adjusted）价格，
    需要除以 $factor 还原为实际市场价格。

    转换公式: actual_price = adjusted_price / factor

    只处理有 factor.day.bin 的标的（即 chenditc 的个股数据）。
    AKShare 补充的指数/ETF factor 固定为 1.0，无需转换。
    """
    features_dir = qlib_dir / "features"
    if not features_dir.exists():
        logger.warning("  features 目录不存在，跳过价格转换")
        return

    price_fields = ["open", "high", "low", "close"]
    converted = 0
    skipped = 0

    for symbol_dir in sorted(features_dir.iterdir()):
        if not symbol_dir.is_dir():
            continue

        factor_path = symbol_dir / "factor.day.bin"
        if not factor_path.exists():
            skipped += 1
            continue

        factor_start, factor_data = read_bin_file(factor_path)

        # 跳过全 1.0 的 factor（已转换过或无需转换）
        if len(factor_data) > 0 and np.allclose(factor_data[~np.isnan(factor_data)], 1.0):
            skipped += 1
            continue

        # 转换 OHLC 价格
        for field in price_fields:
            bin_path = symbol_dir / f"{field}.day.bin"
            if not bin_path.exists():
                continue

            start_idx, price_data = read_bin_file(bin_path)

            # 对齐 factor 和 price 数据（两者应有相同的 start_index 和长度）
            if start_idx != factor_start or len(price_data) != len(factor_data):
                logger.warning(f"  {symbol_dir.name}/{field}: start_index 或长度不匹配，跳过")
                continue

            # 实际价格 = 前复权价 / factor（factor=0 或 NaN 时保留原值）
            valid = (factor_data != 0) & ~np.isnan(factor_data) & ~np.isnan(price_data)
            price_data[valid] = price_data[valid] / factor_data[valid]
            write_bin_file(price_data, start_idx, bin_path)

        # adjclose 设为转换后的 close
        close_path = symbol_dir / "close.day.bin"
        adjclose_path = symbol_dir / "adjclose.day.bin"
        if close_path.exists() and adjclose_path.exists():
            close_start, close_data = read_bin_file(close_path)
            write_bin_file(close_data, close_start, adjclose_path)

        # factor 全部设为 1.0（价格已是实际价格）
        factor_data[:] = 1.0
        write_bin_file(factor_data, factor_start, factor_path)

        converted += 1

    logger.info(f"  价格转换完成: {converted} 个标的已转换, {skipped} 个跳过")


# ── 第二步: 补充指数和 ETF (AKShare) ─────────────────────────

def load_calendar(qlib_dir: Path) -> list[str]:
    """加载 Qlib 交易日历。"""
    cal_path = qlib_dir / "calendars" / "day.txt"
    if not cal_path.exists():
        logger.error(f"日历文件不存在: {cal_path}")
        sys.exit(1)
    with open(cal_path) as f:
        dates = [line.strip() for line in f if line.strip()]
    logger.info(f"  日历: {dates[0]} ~ {dates[-1]} ({len(dates)} 个交易日)")
    return dates


def _call_with_retry(fn: Callable, *, max_retries: int = 2, initial_wait: float = 2.0, **kwargs):
    """指数退避重试：处理 AKShare 瞬时 RemoteDisconnected / 限流。

    默认 max_retries=2（尝试 2 次），失败后由上层切换到备用数据源。
    """
    for attempt in range(max_retries):
        try:
            return fn(**kwargs)
        except Exception:
            if attempt == max_retries - 1:
                raise
            wait = initial_wait * (2 ** attempt)
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _yyyymmdd_to_iso(yyyymmdd: str) -> str:
    """'20250101' -> '2025-01-01'。"""
    return f"{yyyymmdd[:4]}-{yyyymmdd[4:6]}-{yyyymmdd[6:8]}"


def _normalize_em_df(df: pd.DataFrame) -> pd.DataFrame:
    """东财端点: 中文列名 -> 英文，含 amount。"""
    df = df.rename(columns={
        "日期": "date", "开盘": "open", "收盘": "close",
        "最高": "high", "最低": "low", "成交量": "volume", "成交额": "amount",
    })
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")  # pyright: ignore[reportAttributeAccessIssue]
    return df[["date", "open", "close", "high", "low", "volume", "amount"]]  # pyright: ignore[reportReturnType]


def _normalize_sina_df(df: pd.DataFrame, start_yyyymmdd: str, end_yyyymmdd: str) -> pd.DataFrame:
    """新浪端点: [date, open, high, low, close, volume]，无 amount；返回全历史，需裁剪日期。"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    start_iso = _yyyymmdd_to_iso(start_yyyymmdd)
    end_iso = _yyyymmdd_to_iso(end_yyyymmdd)
    df = df[(df["date"] >= start_iso) & (df["date"] <= end_iso)].copy()
    df["amount"] = float("nan")  # 下游 VWAP 会 fallback 到 close
    return df[["date", "open", "close", "high", "low", "volume", "amount"]]


def _normalize_tx_df(df: pd.DataFrame, start_yyyymmdd: str, end_yyyymmdd: str) -> pd.DataFrame:
    """腾讯端点: [date, open, close, high, low, amount]，字段名中的 'amount' 实为 volume。"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
    start_iso = _yyyymmdd_to_iso(start_yyyymmdd)
    end_iso = _yyyymmdd_to_iso(end_yyyymmdd)
    df = df[(df["date"] >= start_iso) & (df["date"] <= end_iso)].copy()
    df["volume"] = df["amount"]  # 腾讯的 amount 字段实际是成交量
    df["amount"] = float("nan")
    return df[["date", "open", "close", "high", "low", "volume", "amount"]]


def _try_source(source_name: str, fn: Callable, normalizer: Callable, **fn_kwargs) -> pd.DataFrame | None:
    """调用单个数据源，成功返回 DataFrame，失败返回 None 并记录 debug 日志。"""
    try:
        df = _call_with_retry(fn, **fn_kwargs)
        if df is None or df.empty:
            logger.debug(f"    [{source_name}] 空数据")
            return None
        result = normalizer(df)
        if result.empty:
            logger.debug(f"    [{source_name}] 裁剪日期后为空")
            return None
        return result
    except Exception as e:
        logger.debug(f"    [{source_name}] 失败: {type(e).__name__}: {e}")
        return None


def fetch_index_data(ak_symbol: str, qlib_symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """按 东财 → 新浪 → 腾讯 顺序尝试获取指数日线数据。"""
    # 东财: 无前缀 symbol ("000001")
    df = _try_source(
        "东财", ak.index_zh_a_hist, _normalize_em_df,
        symbol=ak_symbol, period="daily", start_date=start_date, end_date=end_date,
    )
    if df is not None:
        logger.info("    来源: 东财")
        return df

    # 新浪: 带前缀 symbol ("sh000001")
    df = _try_source(
        "新浪", ak.stock_zh_index_daily,
        lambda d: _normalize_sina_df(d, start_date, end_date),
        symbol=qlib_symbol,
    )
    if df is not None:
        logger.info("    来源: 新浪 (fallback)")
        return df

    # 腾讯: 带前缀 symbol
    df = _try_source(
        "腾讯", ak.stock_zh_index_daily_tx,
        lambda d: _normalize_tx_df(d, start_date, end_date),
        symbol=qlib_symbol,
    )
    if df is not None:
        logger.info("    来源: 腾讯 (fallback)")
        return df

    logger.warning(f"  {qlib_symbol}: 东财/新浪/腾讯 均失败")
    return None


def fetch_etf_data(ak_symbol: str, qlib_symbol: str, start_date: str, end_date: str) -> pd.DataFrame | None:
    """按 东财 → 新浪 顺序尝试获取 ETF 日线数据（不复权）。"""
    # 东财: 无前缀 symbol ("510050")
    df = _try_source(
        "东财", ak.fund_etf_hist_em, _normalize_em_df,
        symbol=ak_symbol, period="daily",
        start_date=start_date, end_date=end_date, adjust="",
    )
    if df is not None:
        logger.info("    来源: 东财")
        return df

    # 新浪: 带前缀 symbol ("sh510050")
    df = _try_source(
        "新浪", ak.fund_etf_hist_sina,
        lambda d: _normalize_sina_df(d, start_date, end_date),
        symbol=qlib_symbol,
    )
    if df is not None:
        logger.info("    来源: 新浪 (fallback)")
        return df

    logger.warning(f"  {qlib_symbol}: 东财/新浪 均失败")
    return None


def write_bin_file(values: np.ndarray, start_index: int, path: Path) -> None:
    """将 float32 数组写入 Qlib bin 文件。

    Qlib bin 格式: [4 字节 header (start_index as float32)] + [float32 数据]
    header 存储该标的在全局日历中的起始索引。
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<f", float(start_index)))
        f.write(struct.pack(f"<{len(values)}f", *values))


def align_to_calendar(df: pd.DataFrame, calendar: list[str]) -> tuple[dict[str, np.ndarray], int]:
    """将 DataFrame 对齐到日历, 从第一条数据的日历位置开始。

    Returns:
        (fields_dict, start_index): 各字段的 float32 数组, 以及在日历中的起始索引。
    """
    date_to_idx = {d: i for i, d in enumerate(calendar)}

    first_valid_idx = len(calendar)
    for _, row in df.iterrows():
        date_val = str(row["date"])
        if date_val in date_to_idx:
            first_valid_idx = min(first_valid_idx, date_to_idx[date_val])
            break

    n = len(calendar) - first_valid_idx
    fields = {
        "open": np.full(n, np.nan, dtype=np.float32),
        "close": np.full(n, np.nan, dtype=np.float32),
        "high": np.full(n, np.nan, dtype=np.float32),
        "low": np.full(n, np.nan, dtype=np.float32),
        "volume": np.full(n, np.nan, dtype=np.float32),
        "amount": np.full(n, np.nan, dtype=np.float32),
    }

    for _, row in df.iterrows():
        date_str = str(row["date"])
        if date_str not in date_to_idx:
            continue
        idx = date_to_idx[date_str] - first_valid_idx
        if idx < 0:
            continue
        for field in fields:
            fields[field][idx] = float(row[field])

    fields["factor"] = np.ones(n, dtype=np.float32)
    vwap_raw = np.where(
        np.isnan(fields["volume"]) | (fields["volume"] == 0),
        fields["close"],
        fields["amount"] / fields["volume"] / 100,
    )
    fields["vwap"] = np.asarray(vwap_raw, dtype=np.float32)  # pyright: ignore[reportArgumentType]
    fields["change"] = np.full(n, np.nan, dtype=np.float32)
    valid = ~np.isnan(fields["close"])
    valid_indices = np.where(valid)[0]
    if len(valid_indices) > 1:
        for i in range(1, len(valid_indices)):
            curr, prev = valid_indices[i], valid_indices[i - 1]
            fields["change"][curr] = fields["close"][curr] / fields["close"][prev] - 1
    fields["adjclose"] = fields["close"].copy()

    return fields, first_valid_idx


def update_instruments(qlib_dir: Path, qlib_symbol: str, start_date: str, end_date: str) -> None:
    """追加到 instruments/all.txt (如果尚未存在)。"""
    inst_path = qlib_dir / "instruments" / "all.txt"
    existing_symbols: set[str] = set()
    if inst_path.exists():
        with open(inst_path) as f:
            for line in f:
                parts = line.strip().split("\t")
                if parts:
                    existing_symbols.add(parts[0])

    if qlib_symbol in existing_symbols:
        return

    with open(inst_path, "a") as f:
        f.write(f"{qlib_symbol}\t{start_date}\t{end_date}\n")
    logger.info(f"    追加 {qlib_symbol} 到 instruments/all.txt")


def process_symbol(
    ak_symbol: str,
    qlib_symbol: str,
    fetch_fn: Callable,
    calendar: list[str],
    qlib_dir: Path,
    overwrite: bool,
) -> bool:
    """处理单个标的: 抓取 -> 对齐 -> 写 bin -> 更新 instruments。"""
    feat_dir = qlib_dir / "features" / qlib_symbol
    if feat_dir.exists() and not overwrite:
        logger.debug(f"  {qlib_symbol} 已存在, 跳过")
        return True

    start_date = calendar[0].replace("-", "")
    end_date = calendar[-1].replace("-", "")

    logger.info(f"  {qlib_symbol} ({ak_symbol}) ...")
    df = fetch_fn(ak_symbol, qlib_symbol, start_date, end_date)
    if df is None or df.empty:
        logger.warning(f"  {qlib_symbol}: 无数据, 跳过")
        return False

    fields, start_idx = align_to_calendar(df, calendar)
    for field_name, values in fields.items():
        write_bin_file(values, start_idx, feat_dir / f"{field_name}.day.bin")

    valid_dates = df["date"].tolist()
    update_instruments(qlib_dir, qlib_symbol, min(valid_dates), max(valid_dates))

    logger.info(f"  {qlib_symbol}: {len(df)} 天, {len(fields)} 个字段")
    return True


def supplement_index_etf(qlib_dir: Path, overwrite: bool, delay: float) -> tuple[int, int]:
    """补充指数和 ETF 数据, 返回 (成功数, 失败数)。"""
    calendar = load_calendar(qlib_dir)
    success, fail = 0, 0

    logger.info(f"  补充指数 ({len(INDEXES)} 个)...")
    for ak_sym, qlib_sym in INDEXES.items():
        ok = process_symbol(ak_sym, qlib_sym, fetch_index_data, calendar, qlib_dir, overwrite)
        success += ok
        fail += not ok
        time.sleep(delay)

    logger.info(f"  补充 ETF ({len(ETFS)} 个)...")
    for ak_sym, qlib_sym in ETFS.items():
        ok = process_symbol(ak_sym, qlib_sym, fetch_etf_data, calendar, qlib_dir, overwrite)
        success += ok
        fail += not ok
        time.sleep(delay)

    return success, fail


# ── 第三步: 验证 ─────────────────────────────────────────────

def verify_data(qlib_dir: Path) -> bool:
    """验证 Qlib 数据完整性。"""
    import qlib
    qlib.init(provider_uri=str(qlib_dir), region="cn")
    from qlib.data import D

    cal = D.calendar(freq="day")
    logger.info(f"  日历: {cal[0].strftime('%Y-%m-%d')} ~ {cal[-1].strftime('%Y-%m-%d')} ({len(cal)} 个交易日)")

    inst = D.instruments("all")
    all_inst = D.list_instruments(inst, as_list=True)
    logger.info(f"  标的: {len(all_inst)} 个")

    check_list = [
        ("sh600519", "茅台"),
        ("sh000001", "上证指数"),
        ("sh000300", "沪深300"),
        ("sz399001", "深证成指"),
        ("sh510300", "沪深300ETF"),
        ("sh518880", "黄金ETF"),
    ]

    all_ok = True
    for sym, name in check_list:
        try:
            df = D.features([sym], ["$close"], start_time="2025-01-01", end_time="2099-12-31", freq="day")
            if not df.empty:
                logger.info(f"  {sym} ({name}): {len(df)} 行, 最新 {df.iloc[-1, 0]:.2f}")
            else:
                logger.warning(f"  {sym} ({name}): 无数据")
                all_ok = False
        except Exception as e:
            logger.warning(f"  {sym} ({name}): 验证失败 - {e}")
            all_ok = False

    return all_ok


# ── 主入口 ────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Qlib A 股数据一键初始化")
    parser.add_argument("--qlib-dir", default=DEFAULT_QLIB_DIR, help="Qlib 数据目录")
    parser.add_argument("--release", default="latest", help="chenditc release 版本 (如 2026-02-14)")
    parser.add_argument("--skip-download", action="store_true", help="跳过 chenditc 下载, 只补充指数/ETF")
    parser.add_argument("--overwrite", action="store_true", help="覆盖已有的指数/ETF 数据")
    parser.add_argument("--delay", type=float, default=1.0, help="AKShare 请求间隔秒数（降速避免限流）")
    args = parser.parse_args()

    qlib_dir = Path(args.qlib_dir)

    # Step 1: 下载 chenditc 数据
    if not args.skip_download:
        release = args.release
        if release == "latest":
            logger.info("[1/4] 获取最新 release...")
            release = get_latest_release()
            logger.info(f"  最新版本: {release}")
        else:
            logger.info(f"[1/4] 使用指定版本: {release}")

        logger.info("[2/4] 下载 chenditc/investment_data...")
        download_chenditc(qlib_dir, release)

        # Step 2: 将前复权价转换为实际价格
        logger.info("[2.5/4] 将前复权价转换为实际价格...")
        convert_adjusted_to_actual(qlib_dir)
    else:
        logger.info("[1/4] 跳过 chenditc 下载")
        logger.info("[2/4] 跳过")
        if not qlib_dir.exists():
            logger.error(f"数据目录不存在: {qlib_dir}")
            sys.exit(1)

    # Step 3: 补充指数和 ETF
    logger.info("[3/4] 补充指数和 ETF 数据 (AKShare)...")
    success, fail = supplement_index_etf(qlib_dir, args.overwrite, args.delay)
    logger.info(f"  {success} 成功, {fail} 失败")

    # Step 4: 验证
    logger.info("[4/4] 验证数据...")
    ok = verify_data(qlib_dir)
    if ok:
        logger.info("数据初始化完成!")
    else:
        logger.warning("部分验证未通过, 请检查日志")
        sys.exit(1)


if __name__ == "__main__":
    main()
