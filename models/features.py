"""
models/features.py
==================
Feature engineering for time-series forecasting.

CRITICAL RULE — NO DATA LEAKAGE
    Every feature at time *t* uses ONLY data from time *t-1* or earlier.
    This means every raw value is shifted by at least 1 day before use.

Features built
--------------
- Lag features      : Close at t-1, t-2, t-3, t-5, t-7
- Rolling stats     : rolling mean & std over 5, 10, 20 days (shifted by 1)
- Price momentum    : % change over 1, 5, 10 days (shifted by 1)
- Calendar features : day-of-week, month, quarter, is_month_start, is_month_end
- Indicator-based   : RSI, MACD_Hist (already computed, shifted by 1)

The target column is always the *current* day's Close price.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import LAG_DAYS, ROLLING_WINDOWS


# ──────────────────────────────────────────────────────────────
# 1.  Lag Features
# ──────────────────────────────────────────────────────────────

def add_lag_features(df: pd.DataFrame, lags: list[int] | None = None) -> pd.DataFrame:
    """
    Create lagged Close price columns.

    ``Lag_1`` = yesterday's close, ``Lag_2`` = day-before-yesterday, etc.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain a ``Close`` column.
    lags : list[int], optional
        Lag periods.  Defaults to ``config.LAG_DAYS`` → [1, 2, 3, 5, 7].

    Returns
    -------
    pd.DataFrame
        With new columns ``Lag_1``, ``Lag_2``, …
    """
    if lags is None:
        lags = LAG_DAYS

    df = df.copy()
    for lag in lags:
        df[f"Lag_{lag}"] = df["Close"].shift(lag)
    return df


# ──────────────────────────────────────────────────────────────
# 2.  Rolling Statistics  (shifted by 1 to avoid leakage)
# ──────────────────────────────────────────────────────────────

def add_rolling_features(
    df: pd.DataFrame,
    windows: list[int] | None = None,
) -> pd.DataFrame:
    """
    Rolling mean and standard deviation of Close, shifted by 1 day.

    Parameters
    ----------
    df : pd.DataFrame
    windows : list[int], optional
        Window sizes.  Defaults to ``config.ROLLING_WINDOWS`` → [5, 10, 20].

    Returns
    -------
    pd.DataFrame
        New columns: ``Roll_Mean_5``, ``Roll_Std_5``, …
    """
    if windows is None:
        windows = ROLLING_WINDOWS

    df = df.copy()
    shifted_close = df["Close"].shift(1)  # ← avoids leakage

    for w in windows:
        rolling = shifted_close.rolling(window=w, min_periods=1)
        df[f"Roll_Mean_{w}"] = rolling.mean()
        df[f"Roll_Std_{w}"] = rolling.std().fillna(0)

    return df


# ──────────────────────────────────────────────────────────────
# 3.  Momentum / Price Change Features
# ──────────────────────────────────────────────────────────────

def add_momentum_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Percentage price change over various look-back periods, shifted by 1.

    New columns: ``Momentum_1d``, ``Momentum_5d``, ``Momentum_10d``
    """
    df = df.copy()
    shifted_close = df["Close"].shift(1)

    for period in [1, 5, 10]:
        df[f"Momentum_{period}d"] = shifted_close.pct_change(periods=period) * 100

    return df


# ──────────────────────────────────────────────────────────────
# 4.  Calendar Features
# ──────────────────────────────────────────────────────────────

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Extract calendar-based features from the DatetimeIndex.

    - ``DayOfWeek``    : 0=Monday … 4=Friday
    - ``Month``        : 1–12
    - ``Quarter``      : 1–4
    - ``IsMonthStart`` : 1 or 0
    - ``IsMonthEnd``   : 1 or 0

    These help models capture seasonal patterns (e.g. gold demand
    peaks around Indian festivals / wedding season).
    """
    df = df.copy()
    idx = df.index

    df["DayOfWeek"] = idx.day_of_week if hasattr(idx, "day_of_week") else idx.dayofweek
    df["Month"] = idx.month
    df["Quarter"] = idx.quarter
    df["IsMonthStart"] = idx.is_month_start.astype(int)
    df["IsMonthEnd"] = idx.is_month_end.astype(int)

    return df


# ──────────────────────────────────────────────────────────────
# 5.  Indicator-based Features  (from analysis/indicators.py)
# ──────────────────────────────────────────────────────────────

def add_indicator_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    If technical indicator columns (RSI, MACD_Hist, etc.) are already
    present in *df*, shift them by 1 day and add as features.

    This ensures that the model uses *yesterday's* RSI to predict
    *today's* price — no look-ahead bias.
    """
    df = df.copy()
    indicator_cols = ["RSI", "MACD_Hist", "Volatility", "ATR"]

    for col in indicator_cols:
        if col in df.columns:
            df[f"{col}_prev"] = df[col].shift(1)

    return df


# ──────────────────────────────────────────────────────────────
# 6.  Master Builder
# ──────────────────────────────────────────────────────────────

def build_feature_matrix(
    df: pd.DataFrame,
    target_col: str = "Close",
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Build the full feature matrix ``X`` and target vector ``y``.

    Steps
    -----
    1. Add all feature groups (lags, rolling, momentum, calendar, indicators).
    2. Define ``y = df["Close"]`` (the value we want to predict).
    3. Drop rows with NaN (from lagging/rolling) — only at the *top* of
       the DataFrame (never from the middle or end).
    4. Drop non-feature columns (OHLCV, raw indicator cols).

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned OHLCV DataFrame, optionally with indicator columns.
    target_col : str
        Column to predict (default ``"Close"``).

    Returns
    -------
    X : pd.DataFrame
        Feature matrix (DatetimeIndex preserved).
    y : pd.Series
        Target vector aligned with X.
    """
    df = add_lag_features(df)
    df = add_rolling_features(df)
    df = add_momentum_features(df)
    df = add_calendar_features(df)
    df = add_indicator_features(df)

    # Target
    y = df[target_col].copy()

    # Columns to DROP (raw prices & raw indicators — not features)
    drop_cols = [
        "Open", "High", "Low", "Close", "Volume",
        "SMA_20", "SMA_50", "EMA_20",
        "RSI", "MACD", "MACD_Signal", "MACD_Hist",
        "BB_Mid", "BB_Upper", "BB_Lower",
        "Daily_Return", "Volatility", "ATR",
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=drop_cols)

    # Remove rows with NaN (caused by shifts and rolling)
    valid_mask = X.notna().all(axis=1) & y.notna()
    X = X.loc[valid_mask]
    y = y.loc[valid_mask]

    return X, y


def time_based_split(
    X: pd.DataFrame,
    y: pd.Series,
    test_ratio: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Split data chronologically — NEVER shuffle.

    The first ``(1 - test_ratio)`` of the data is train, the rest is test.
    This mimics real-world usage where the model is trained on past data
    and evaluated on future data.

    Parameters
    ----------
    X : pd.DataFrame
    y : pd.Series
    test_ratio : float
        Fraction of data to hold out as test (default 0.20).

    Returns
    -------
    X_train, X_test, y_train, y_test
    """
    split_idx = int(len(X) * (1 - test_ratio))
    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]
    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]
    return X_train, X_test, y_train, y_test
