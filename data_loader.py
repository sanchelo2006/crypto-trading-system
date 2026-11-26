"""
Loading local historical data from the backtest_data folder.

Structure:
backtest_data/
    XRPUSDT/
        XRPUSDT_15min_2024.csv
        XRPUSDT_15min_2025.csv
    SOLUSDT/
        SOLUSDT_15min_2024.csv
    ...

CSV format: timestamp, open, high, low, close, volume
"""
from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import List, Optional, Tuple, Dict

import pandas as pd

logger = logging.getLogger(__name__)

# Project root folder
PROJECT_ROOT = Path(__file__).parent
BACKTEST_DATA_DIR = PROJECT_ROOT / "backtest_data"

# Expected columns AFTER normalization.
# In backtest_data files the time column is named datetime_utc —
# we rename it to timestamp at the loading boundary so that all the rest
# of the code (engine, tests) works with a single name.
REQUIRED_COLUMNS = {"timestamp", "open", "high", "low", "close", "volume"}
TIME_COLUMN_ALIASES = {"datetime_utc": "timestamp"}


def get_available_symbols() -> List[str]:
    """
    Returns the list of available symbols (subfolders in backtest_data).

    Returns:
        List of coin names, e.g. ["XRPUSDT", "SOLUSDT", "HYPEUSDT"]
    """
    if not BACKTEST_DATA_DIR.exists():
        logger.warning(f"Folder {BACKTEST_DATA_DIR} not found")
        return []

    symbols = []
    for item in BACKTEST_DATA_DIR.iterdir():
        if item.is_dir():
            symbols.append(item.name)
    return sorted(symbols)


# The year in the file name is the last 4 digits: XRPUSDT_15m_2023.csv -> 2023
_YEAR_RE = re.compile(r"_(\d{4})$")


def _iter_symbol_files(symbol: str) -> List[Path]:
    """All csv files of the coin, sorted by name."""
    symbol_dir = BACKTEST_DATA_DIR / symbol
    if not symbol_dir.exists():
        return []
    return sorted(symbol_dir.glob("*.csv"))


def _year_from_file(file: Path) -> Optional[int]:
    """Extracts the year from the file name, or None."""
    m = _YEAR_RE.search(file.stem)
    return int(m.group(1)) if m else None


def _find_symbol_file(symbol: str, year: int) -> Optional[Path]:
    """
    Finds the coin's csv file for the given year.
    Does not depend on the interval token in the name (15m / 15min / ...).
    If there are several candidates, prefers 15-minute files.
    """
    candidates = [
        f for f in _iter_symbol_files(symbol) if _year_from_file(f) == year
    ]
    if not candidates:
        return None

    for f in candidates:
        if "15m" in f.stem or "15min" in f.stem:
            return f
    return candidates[0]


def get_available_years(symbol: str) -> List[int]:
    """
    Returns the list of available years for the coin.

    Args:
        symbol: Coin name, e.g. "XRPUSDT"

    Returns:
        List of years, e.g. [2023, 2024, 2025]
    """
    years = [_year_from_file(f) for f in _iter_symbol_files(symbol)]
    return sorted({y for y in years if y is not None})


def load_local_data(
    symbol: str,
    year: int,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Loads local data of the coin for the given year.

    Args:
        symbol: Coin name, e.g. "XRPUSDT"
        year: Data year, e.g. 2025
        start_date: Optional start date (format "2025-01-01")
        end_date: Optional end date (format "2025-12-31")

    Returns:
        DataFrame with columns: timestamp, open, high, low, close, volume

    Raises:
        FileNotFoundError: If the file is not found
        ValueError: If the data format is invalid
    """
    file_path = _find_symbol_file(symbol, year)
    if file_path is None:
        raise FileNotFoundError(
            f"No csv file found for {symbol} for year {year} in "
            f"{BACKTEST_DATA_DIR / symbol}"
        )

    logger.info(f"Loading data: {file_path}")

    # Detect the delimiter from the first line (csv can use
    # either a comma or a tab).
    with open(file_path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    sep = "\t" if "\t" in first_line else ","

    # Read the CSV
    df = pd.read_csv(file_path, sep=sep)

    # Normalize time column names (datetime_utc -> timestamp)
    df = df.rename(
        columns={
            old: new
            for old, new in TIME_COLUMN_ALIASES.items()
            if old in df.columns
        }
    )

    # Check that all required columns are present
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {file_path}: {missing}")

    # Parse timestamps (format 2023-01-01T00:00:00+00:00)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    df = df.dropna(subset=["timestamp"])

    # Cast numeric columns
    numeric_cols = ["open", "high", "low", "close", "volume"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Drop rows with NaN
    df = df.dropna(subset=numeric_cols)

    # Sort by time
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Filter by dates if provided
    if start_date:
        df = df[df["timestamp"] >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df["timestamp"] <= pd.to_datetime(end_date)]

    logger.info(f"Loaded {len(df)} rows for {symbol} for year {year}")
    return df


def load_first_available_data(
    preferred_symbols: Optional[List[str]] = None,
) -> Tuple[str, int, pd.DataFrame]:
    """
    Loads the first available data.

    Args:
        preferred_symbols: Priority list of coins

    Returns:
        Tuple (symbol, year, DataFrame)

    Raises:
        RuntimeError: If no data is found
    """
    symbols = get_available_symbols()
    if not symbols:
        raise RuntimeError(
            f"No data in {BACKTEST_DATA_DIR}. "
            "Create subfolders with coins and CSV files."
        )

    # If there are preferred coins, look for them first
    if preferred_symbols:
        for sym in preferred_symbols:
            if sym in symbols:
                years = get_available_years(sym)
                if years:
                    df = load_local_data(sym, years[0])
                    return sym, years[0], df

    # Otherwise take the first available coin
    for sym in symbols:
        years = get_available_years(sym)
        if years:
            df = load_local_data(sym, years[0])
            return sym, years[0], df

    raise RuntimeError("Failed to load data from the available coins")

# ==================================================================
# Local-only data source for backtest and optimization.
#
# Backtest/optimization must be reproducible and fast: they read the
# CSV files in backtest_data/ and NEVER download. If the local history
# does not cover the requested period, the caller gets LocalDataError
# with an explicit "download first" message instead of a silent
# multi-minute API fetch.
#
# Live trading and the init sanity check keep using the fetcher: they
# need the freshest candles, which a static CSV cannot provide.
# ==================================================================

class LocalDataError(Exception):
    """Local backtest data is missing or does not cover the period."""


NOT_ENOUGH_MSG = "OHLCV not enough - download first!"

# Coverage tolerances. Exchange outages happen, so a small amount of
# missing candles is normal; a large hole means the file is incomplete.
EDGE_TOLERANCE_CANDLES = 4      # 1 hour at the period edges
MAX_MISSING_SHARE = 0.02        # up to 2% of the internal grid
MAX_GAP_CANDLES = 8             # a continuous hole of 2 hours is too big


def _utc(value) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _read_backtest_csv(path: Path) -> pd.DataFrame:
    """Reads one backtest CSV (comma or tab, datetime_utc or timestamp)."""
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    sep = "\t" if "\t" in first_line else ","
    df = pd.read_csv(path, sep=sep)
    df = df.rename(columns={
        old: new for old, new in TIME_COLUMN_ALIASES.items()
        if old in df.columns
    })
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {path.name}: missing columns {sorted(missing)}"
        )
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["timestamp", "open", "high", "low", "close", "volume"])
    return df[["timestamp", "open", "high", "low", "close", "volume"]]


def _select_files(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> List[Path]:
    """
    Files whose year intersects the period. A file without a year in its
    name is always included (it may hold the whole history).
    """
    years = set(range(start.year, end.year + 1))
    selected = []
    for path in _iter_symbol_files(symbol):
        year = _year_from_file(path)
        if year is None or year in years:
            selected.append(path)
    return selected


def load_backtest_candles(
    symbol: str,
    start_date,
    end_date,
    *,
    interval_minutes: int = 15,
) -> Tuple[pd.DataFrame, Dict]:
    """
    Loads candles for a backtest from backtest_data/ ONLY.

    end_date is clamped to the last CLOSED candle: a request "up to today
    23:59" cannot be covered by any file, and that is not a data defect.

    Returns (df, meta). Raises LocalDataError when coverage is insufficient.
    """
    start = _utc(start_date)
    end = _utc(end_date)
    step = pd.Timedelta(minutes=interval_minutes)

    now = pd.Timestamp.now(tz="UTC")
    last_closed = now.floor(step) - step
    effective_end = min(end, last_closed)
    clamped = effective_end < end

    if start >= effective_end:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol}: requested period "
            f"{start} -> {effective_end} is empty."
        )

    files = _select_files(symbol, start, effective_end)
    if not files:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol}: no CSV files in "
            f"{BACKTEST_DATA_DIR / symbol} for "
            f"{start:%Y-%m-%d} -> {effective_end:%Y-%m-%d}."
        )

    frames = [_read_backtest_csv(p) for p in files]
    df = pd.concat(frames, ignore_index=True)
    df = (
        df.drop_duplicates(subset=["timestamp"])
        .sort_values("timestamp")
        .reset_index(drop=True)
    )
    df = df[(df["timestamp"] >= start) & (df["timestamp"] <= effective_end)]
    df = df.reset_index(drop=True)

    names = ", ".join(p.name for p in files)
    if df.empty:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol}: files [{names}] contain no candles "
            f"inside {start} -> {effective_end}."
        )

    first = df["timestamp"].iloc[0]
    last = df["timestamp"].iloc[-1]

    if first > start + EDGE_TOLERANCE_CANDLES * step:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol} {interval_minutes}m: local history "
            f"starts {first:%Y-%m-%d %H:%M} UTC, but {start:%Y-%m-%d %H:%M} UTC "
            f"is requested. Files: [{names}]."
        )
    if last < effective_end - EDGE_TOLERANCE_CANDLES * step:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol} {interval_minutes}m: local history "
            f"ends {last:%Y-%m-%d %H:%M} UTC, but {effective_end:%Y-%m-%d %H:%M} UTC "
            f"is requested. Files: [{names}]. "
            f"Add the missing CSV to {BACKTEST_DATA_DIR / symbol}."
        )

    expected_internal = int((last - first) / step) + 1
    missing_internal = max(0, expected_internal - len(df))
    missing_share = missing_internal / expected_internal if expected_internal else 0.0
    diffs = df["timestamp"].diff().dropna()
    largest_gap = int((diffs / step).max()) if len(diffs) else 1

    if missing_share > MAX_MISSING_SHARE or largest_gap > MAX_GAP_CANDLES:
        raise LocalDataError(
            f"{NOT_ENOUGH_MSG} {symbol} {interval_minutes}m: history has holes — "
            f"{missing_internal} missing candles ({missing_share:.1%} of the grid), "
            f"largest gap {largest_gap} candles "
            f"(limits: {MAX_MISSING_SHARE:.0%} / {MAX_GAP_CANDLES}). Files: [{names}]."
        )

    meta = {
        "source": "local_csv",
        "files": [p.name for p in files],
        "candles": len(df),
        "start": first,
        "end": last,
        "requested_end": end,
        "effective_end": effective_end,
        "clamped_end": clamped,
        "missing_candles": missing_internal,
        "missing_share": round(missing_share, 5),
        "largest_gap_candles": largest_gap,
    }
    logger.info(
        "[%s] Local backtest data: %d candles %s -> %s, files=%s%s",
        symbol, len(df), first, last, names,
        " (end clamped to last closed candle)" if clamped else "",
    )
    return df, meta