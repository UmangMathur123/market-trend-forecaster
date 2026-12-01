"""
analysis/indicators.py
======================
Computes standard technical indicators used in financial analysis.

Every function takes a cleaned OHLCV DataFrame (DatetimeIndex) and returns
the same DataFrame with new columns appended — the original columns are
never modified.

Indicators implemented
----------------------
- SMA  (Simple Moving Average) — 20-day and 50-day
- EMA  (Exponential Moving Average) — 20-day
- RSI  (Relative Strength Index) — 14-day
- MACD (Moving Average Convergence Divergence) — 12/26/9
- Bollinger Bands — 20-day, 2 std-dev
- Daily returns (simple %)
- Annualised rolling volatility
- Average True Range (ATR) — 14-day

No external TA library is needed; everything is computed from first
principles using pandas / numpy so the student can explain each formula
in a viva.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    SMA_SHORT,
    SMA_LONG,
    EMA_SPAN,
    RSI_PERIOD,
    MACD_FAST,
    MACD_SLOW,
    MACD_SIGNAL,
    BOLLINGER_WINDOW,
    BOLLINGER_STD,
)


# ──────────────────────────────────────────────────────────────
# 1.  Moving Averages
# ──────────────────────────────────────────────────────────────

def add_sma(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Simple Moving Average columns.

    SMA_<n> = mean of the last *n* closing prices.

    New columns: ``SMA_20``, ``SMA_50``
    """
    df = df.copy()
    df[f"SMA_{SMA_SHORT}"] = df["Close"].rolling(window=SMA_SHORT, min_periods=1).mean()
    df[f"SMA_{SMA_LONG}"] = df["Close"].rolling(window=SMA_LONG, min_periods=1).mean()
    return df


def add_ema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add Exponential Moving Average column.

    EMA gives more weight to recent prices (uses a smoothing factor
    ``2 / (span + 1)``).

    New column: ``EMA_20``
    """
    df = df.copy()
    df[f"EMA_{EMA_SPAN}"] = df["Close"].ewm(span=EMA_SPAN, adjust=False).mean()
    return df


# ──────────────────────────────────────────────────────────────
# 2.  RSI  (Relative Strength Index)
# ──────────────────────────────────────────────────────────────

def add_rsi(df: pd.DataFrame, period: int = RSI_PERIOD) -> pd.DataFrame:
    """
    Compute RSI using Wilder's smoothing method.

    RSI = 100 − 100 / (1 + RS)
    where RS = avg gain over *period* days / avg loss over *period* days.

    - RSI > 70 → overbought (potential sell signal)
    - RSI < 30 → oversold  (potential buy signal)

    New column: ``RSI``
    """
    df = df.copy()
    delta = df["Close"].diff()

    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)

    # Wilder's smoothing (equivalent to EWM with alpha = 1/period)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()

    # Handle division by zero:
    # If loss == 0 and gain > 0 -> RSI = 100
    # If gain == 0 and loss > 0 -> RSI = 0
    # If both == 0 -> RSI = 50
    rs = avg_gain / avg_loss
    rsi = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), 100 - (100 / (1 + rs)))
    df["RSI"] = pd.Series(rsi, index=df.index).fillna(50)
    return df


# ──────────────────────────────────────────────────────────────
# 3.  MACD  (Moving Average Convergence Divergence)
# ──────────────────────────────────────────────────────────────

def add_macd(df: pd.DataFrame) -> pd.DataFrame:
    """
    MACD measures the relationship between two EMAs.

    - MACD line   = EMA_fast − EMA_slow
    - Signal line  = EMA of MACD line (9-day)
    - Histogram    = MACD − Signal  (positive → bullish momentum)

    New columns: ``MACD``, ``MACD_Signal``, ``MACD_Hist``
    """
    df = df.copy()
    ema_fast = df["Close"].ewm(span=MACD_FAST, adjust=False).mean()
    ema_slow = df["Close"].ewm(span=MACD_SLOW, adjust=False).mean()

    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=MACD_SIGNAL, adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]
    return df


# ──────────────────────────────────────────────────────────────
# 4.  Bollinger Bands
# ──────────────────────────────────────────────────────────────

def add_bollinger_bands(df: pd.DataFrame) -> pd.DataFrame:
    """
    Bollinger Bands measure price volatility.

    - Middle band = SMA(20)
    - Upper band  = Middle + 2 × rolling std
    - Lower band  = Middle − 2 × rolling std

    When price touches the upper band → potentially overbought.
    When price touches the lower band → potentially oversold.

    New columns: ``BB_Mid``, ``BB_Upper``, ``BB_Lower``
    """
    df = df.copy()
    rolling = df["Close"].rolling(window=BOLLINGER_WINDOW, min_periods=1)
    df["BB_Mid"] = rolling.mean()
    std = rolling.std().fillna(0)
    df["BB_Upper"] = df["BB_Mid"] + BOLLINGER_STD * std
    df["BB_Lower"] = df["BB_Mid"] - BOLLINGER_STD * std
    return df


# ──────────────────────────────────────────────────────────────
# 5.  Returns & Volatility
# ──────────────────────────────────────────────────────────────

def add_returns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Daily simple return: ``(Close_t − Close_{t-1}) / Close_{t-1} × 100``.

    New column: ``Daily_Return``  (in percentage points)
    """
    df = df.copy()
    df["Daily_Return"] = df["Close"].pct_change() * 100
    df["Daily_Return"] = df["Daily_Return"].fillna(0)
    return df


def add_volatility(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """
    Rolling annualised volatility (standard deviation of daily returns
    × √252).

    New column: ``Volatility``  (annualised, in percentage points)
    """
    df = df.copy()
    if "Daily_Return" not in df.columns:
        df = add_returns(df)
    df["Volatility"] = (
        df["Daily_Return"].rolling(window=window, min_periods=1).std().fillna(0) * np.sqrt(252)
    )
    return df


# ──────────────────────────────────────────────────────────────
# 6.  ATR  (Average True Range) — bonus indicator
# ──────────────────────────────────────────────────────────────

def add_atr(df: pd.DataFrame, period: int = 14) -> pd.DataFrame:
    """
    ATR measures market volatility using the *true range*.

    True Range = max(High−Low, |High−Prev Close|, |Low−Prev Close|)
    ATR = Wilder-smoothed average of TR over *period* days.

    New column: ``ATR``
    """
    df = df.copy()
    prev_close = df["Close"].shift(1)
    tr1 = df["High"] - df["Low"]
    tr2 = (df["High"] - prev_close).abs()
    tr3 = (df["Low"] - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df["ATR"] = true_range.ewm(alpha=1 / period, min_periods=1, adjust=False).mean().fillna(0)
    return df


# ──────────────────────────────────────────────────────────────
# 7.  Master function — add ALL indicators at once
# ──────────────────────────────────────────────────────────────

def add_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply every technical indicator in this module to *df*.

    This is the single entry-point called from the Streamlit app.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned OHLCV DataFrame with DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Original columns + all indicator columns.
    """
    df = add_sma(df)
    df = add_ema(df)
    df = add_rsi(df)
    df = add_macd(df)
    df = add_bollinger_bands(df)
    df = add_returns(df)
    df = add_volatility(df)
    df = add_atr(df)
    return df
