"""
data/loader.py
==============
Fetches historical OHLCV data from Yahoo Finance via the ``yfinance`` library.

Features
--------
- Automatic retry with exponential back-off.
- Streamlit ``st.cache_data`` decorator for in-session caching.
- Graceful fallback to bundled sample CSVs when the network is down.

Usage (inside Streamlit)::

    from data.loader import load_data
    df = load_data("Gold", lookback_days=365)
"""

from __future__ import annotations

import datetime as dt
import pathlib
import time
import warnings
from typing import Optional

import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    TICKERS,
    YFINANCE_RETRIES,
    SAMPLE_DATA_DIR,
    MAX_HISTORY_YEARS,
    CACHE_TTL_SECONDS,
)

# Try importing yfinance — it may be missing in minimal environments
try:
    import yfinance as yf  # type: ignore
    _HAS_YFINANCE = True
except ImportError:
    _HAS_YFINANCE = False

# Try importing streamlit for caching (this module is also used in tests)
try:
    import streamlit as st  # type: ignore
    _HAS_STREAMLIT = True
except ImportError:
    _HAS_STREAMLIT = False

# ──────────────────────────────────────────────────────────────
# Mapping of asset keys → sample CSV filenames
# ──────────────────────────────────────────────────────────────
_SAMPLE_FILE_MAP: dict[str, str] = {
    "Gold": "gold_sample.csv",
    "Silver": "silver_sample.csv",
    "USD/INR": "usd_inr_sample.csv",
}


# ──────────────────────────────────────────────────────────────
# Internal helpers
# ──────────────────────────────────────────────────────────────
def _fetch_yfinance(
    ticker: str,
    start: str,
    end: str,
    retries: int = YFINANCE_RETRIES,
) -> Optional[pd.DataFrame]:
    """
    Download data from Yahoo Finance with retry logic.

    Parameters
    ----------
    ticker : str
        Yahoo Finance ticker symbol (e.g. ``"GC=F"``).
    start, end : str
        ISO-format date strings (``"YYYY-MM-DD"``).
    retries : int
        Number of attempts before giving up.

    Returns
    -------
    pd.DataFrame or None
        OHLCV DataFrame on success, ``None`` on failure.
    """
    if not _HAS_YFINANCE:
        return None

    for attempt in range(1, retries + 1):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                df: pd.DataFrame = yf.download(
                    ticker,
                    start=start,
                    end=end,
                    progress=False,
                    auto_adjust=True,
                    threads=False,
                )
            if df is not None and not df.empty:
                # yfinance may return multi-level columns; flatten them
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                return df
        except Exception as exc:  # noqa: BLE001
            wait = 2 ** attempt  # exponential back-off: 2, 4, 8 …
            if _HAS_STREAMLIT:
                st.warning(
                    f"⏳ yfinance attempt {attempt}/{retries} for `{ticker}` "
                    f"failed ({exc}). Retrying in {wait}s …"
                )
            time.sleep(wait)

    return None  # all retries exhausted


def _load_sample_csv(asset_name: str, lookback_days: int) -> pd.DataFrame:
    """
    Load a sample CSV from ``data/sample/``.  If the CSV doesn't exist yet,
    generate all sample files first.

    Parameters
    ----------
    asset_name : str
        One of ``"Gold"``, ``"Silver"``, ``"USD/INR"``.
    lookback_days : int
        How many most-recent rows to return.

    Returns
    -------
    pd.DataFrame
        OHLCV-style DataFrame indexed by Date.

    Raises
    ------
    FileNotFoundError
        If sample data cannot be generated or found.
    """
    csv_name = _SAMPLE_FILE_MAP.get(asset_name)
    if csv_name is None:
        raise ValueError(f"Unknown asset name: {asset_name}")

    csv_path: pathlib.Path = SAMPLE_DATA_DIR / csv_name

    # Auto-generate if missing
    if not csv_path.exists():
        from data.sample.generate_sample import generate_all_samples
        generate_all_samples(output_dir=SAMPLE_DATA_DIR)

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Sample data for {asset_name} not found at {csv_path}"
        )

    df = pd.read_csv(csv_path, parse_dates=["Date"])
    df = df.set_index("Date").sort_index()

    # Trim to lookback window
    if lookback_days and len(df) > lookback_days:
        df = df.iloc[-lookback_days:]

    return df


# ──────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────
def load_data(
    asset_name: str,
    lookback_days: int = 365,
    force_sample: bool = False,
) -> pd.DataFrame:
    """
    Load historical OHLCV data for the given asset.

    1. Tries Yahoo Finance (with retries).
    2. Falls back to bundled sample data if yfinance fails.

    Parameters
    ----------
    asset_name : str
        ``"Gold"``, ``"Silver"`` or ``"USD/INR"``.
    lookback_days : int
        Number of calendar days of history to fetch.
    force_sample : bool
        Skip yfinance entirely and use sample data (useful for tests).

    Returns
    -------
    pd.DataFrame
        Columns: Open, High, Low, Close, Volume.  DatetimeIndex.
    """
    ticker = TICKERS.get(asset_name)
    if ticker is None:
        raise ValueError(
            f"Unknown asset '{asset_name}'. Choose from {list(TICKERS.keys())}"
        )

    # Cap look-back
    max_days = MAX_HISTORY_YEARS * 365
    lookback_days = min(lookback_days, max_days)

    end_date = dt.date.today()
    start_date = end_date - dt.timedelta(days=lookback_days)

    df: Optional[pd.DataFrame] = None
    used_fallback = False
    from_redis_cache = False

    if not force_sample:
        try:
            from utils.redis_client import get_cached_market_df, set_cached_market_df

            cached_df = get_cached_market_df(asset_name, lookback_days)
            if cached_df is not None and not cached_df.empty:
                df = cached_df
                from_redis_cache = True
            else:
                df = _fetch_yfinance(
                    ticker,
                    start=start_date.isoformat(),
                    end=end_date.isoformat(),
                )
                if df is not None and not df.empty:
                    set_cached_market_df(
                        asset_name,
                        lookback_days,
                        df,
                        ttl_seconds=CACHE_TTL_SECONDS,
                    )
        except Exception:
            df = _fetch_yfinance(
                ticker,
                start=start_date.isoformat(),
                end=end_date.isoformat(),
            )

    if df is None or df.empty:
        # Fallback to sample data
        used_fallback = True
        df = _load_sample_csv(asset_name, lookback_days)
        if _HAS_STREAMLIT:
            st.info(
                f"📂 Using **sample data** for {asset_name} "
                f"(live data unavailable)."
            )

    # Ensure DatetimeIndex
    if not isinstance(df.index, pd.DatetimeIndex):
        if "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
            df = df.set_index("Date")
        else:
            df.index = pd.to_datetime(df.index)

    df = df.sort_index()

    # Store a flag so the UI can show a badge
    df.attrs["used_fallback"] = used_fallback
    df.attrs["asset_name"] = asset_name
    df.attrs["from_redis_cache"] = from_redis_cache

    return df


def load_all_assets(
    lookback_days: int = 365,
    force_sample: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Convenience: load data for Gold, Silver *and* USD/INR at once.

    Returns
    -------
    dict[str, pd.DataFrame]
        Keys are the asset names defined in ``config.TICKERS``.
    """
    result: dict[str, pd.DataFrame] = {}
    for name in TICKERS:
        result[name] = load_data(
            name, lookback_days=lookback_days, force_sample=force_sample
        )
    return result
