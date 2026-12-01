"""
utils/helpers.py
================
Utility functions for:
- INR price conversions (Gold → ₹ per 10g, Silver → ₹ per kg)
- Number formatting (K, M, Cr, L)
- Metric card helpers
- CSV export helpers
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    GRAMS_PER_TROY_OZ,
    KG_PER_TROY_OZ,
    GOLD_GRAMS_UNIT,
    SILVER_KG_UNIT,
)


# ──────────────────────────────────────────────────────────────
# 1.  INR Conversion
# ──────────────────────────────────────────────────────────────

def gold_usd_to_inr_per_10g(
    gold_usd_per_oz: float,
    usd_inr_rate: float,
) -> float:
    """
    Convert Gold price from USD/troy oz to approximate INR per 10 grams.

    Formula
    -------
    1 troy oz = 31.1035 g
    Price per gram = gold_usd_per_oz / 31.1035
    Price per 10g in INR = (gold_usd_per_oz / 31.1035) × 10 × usd_inr_rate

    Note
    ----
    This is an **approximation**.  Actual Indian retail gold price includes:
    - Import duty (~12.5 %)
    - GST (3 %)
    - Making charges
    - State taxes / premium
    So the real price is typically 5–15 % higher.

    Parameters
    ----------
    gold_usd_per_oz : float
        Gold price in USD per troy ounce.
    usd_inr_rate : float
        Current USD/INR exchange rate.

    Returns
    -------
    float
        Approximate price in INR per 10 grams.
    """
    price_per_gram_usd = gold_usd_per_oz / GRAMS_PER_TROY_OZ
    price_per_10g_inr = price_per_gram_usd * GOLD_GRAMS_UNIT * usd_inr_rate
    return round(price_per_10g_inr, 2)


def silver_usd_to_inr_per_kg(
    silver_usd_per_oz: float,
    usd_inr_rate: float,
) -> float:
    """
    Convert Silver price from USD/troy oz to approximate INR per kilogram.

    Formula
    -------
    1 troy oz = 0.0311035 kg
    Price per kg = silver_usd_per_oz / 0.0311035
    Price per kg in INR = (silver_usd_per_oz / 0.0311035) × usd_inr_rate

    Note
    ----
    Same caveats as gold — Indian retail silver price includes import duty
    (7.5 %), GST (3 %), and dealer margins.

    Parameters
    ----------
    silver_usd_per_oz : float
        Silver price in USD per troy ounce.
    usd_inr_rate : float
        Current USD/INR exchange rate.

    Returns
    -------
    float
        Approximate price in INR per kilogram.
    """
    price_per_kg_usd = silver_usd_per_oz / KG_PER_TROY_OZ
    price_per_kg_inr = price_per_kg_usd * usd_inr_rate
    return round(price_per_kg_inr, 2)


def convert_series_to_inr(
    price_series: pd.Series,
    usd_inr_series: pd.Series,
    asset: str,
) -> pd.Series:
    """
    Convert an entire Close price series to INR (per 10g or per kg).

    Parameters
    ----------
    price_series : pd.Series
        USD-denominated Close prices (Gold or Silver).
    usd_inr_series : pd.Series
        USD/INR exchange rate series (aligned dates).
    asset : str
        ``"Gold"`` or ``"Silver"`` — determines the conversion unit.

    Returns
    -------
    pd.Series
        INR-converted prices.
    """
    # Align on common index
    common_idx = price_series.index.intersection(usd_inr_series.index)
    prices = price_series.loc[common_idx]
    rates = usd_inr_series.loc[common_idx]

    if asset == "Gold":
        inr_prices = (prices / GRAMS_PER_TROY_OZ) * GOLD_GRAMS_UNIT * rates
        inr_prices.name = "INR_per_10g"
    elif asset == "Silver":
        inr_prices = (prices / KG_PER_TROY_OZ) * rates
        inr_prices.name = "INR_per_kg"
    else:
        raise ValueError(f"INR conversion not applicable for asset: {asset}")

    return inr_prices.round(2)


# ──────────────────────────────────────────────────────────────
# 2.  Number Formatting
# ──────────────────────────────────────────────────────────────

def format_number(value: float, prefix: str = "", suffix: str = "") -> str:
    """
    Format a number with comma separators and optional prefix/suffix.

    Examples
    --------
    >>> format_number(1950.45, prefix="$")
    '$1,950.45'
    >>> format_number(85432.10, prefix="₹")
    '₹85,432.10'
    """
    if np.isnan(value):
        return "N/A"
    return f"{prefix}{value:,.2f}{suffix}"


def format_large_number(value: float, prefix: str = "₹") -> str:
    """
    Format large Indian-style numbers (lakhs, crores).

    Examples
    --------
    >>> format_large_number(7_500_000)
    '₹75.00 L'
    >>> format_large_number(150_000_000)
    '₹15.00 Cr'
    """
    if np.isnan(value):
        return "N/A"
    if abs(value) >= 1e7:
        return f"{prefix}{value / 1e7:.2f} Cr"
    if abs(value) >= 1e5:
        return f"{prefix}{value / 1e5:.2f} L"
    if abs(value) >= 1e3:
        return f"{prefix}{value / 1e3:.2f} K"
    return f"{prefix}{value:,.2f}"


def format_pct_change(value: float) -> str:
    """
    Format a percentage change with colour-coded arrow.

    Examples
    --------
    >>> format_pct_change(2.35)
    '▲ +2.35%'
    >>> format_pct_change(-1.12)
    '▼ -1.12%'
    """
    if np.isnan(value):
        return "N/A"
    arrow = "▲" if value >= 0 else "▼"
    return f"{arrow} {value:+.2f}%"


# ──────────────────────────────────────────────────────────────
# 3.  Metric Helpers
# ──────────────────────────────────────────────────────────────

def compute_52_week_high_low(df: pd.DataFrame) -> tuple[float, float]:
    """
    Return the 52-week (252 trading days) high and low Close prices.

    Parameters
    ----------
    df : pd.DataFrame
        Must have a ``Close`` column and DatetimeIndex.

    Returns
    -------
    (high, low) : tuple[float, float]
    """
    last_252 = df["Close"].iloc[-252:] if len(df) >= 252 else df["Close"]
    return float(last_252.max()), float(last_252.min())


def compute_daily_change(df: pd.DataFrame) -> tuple[float, float]:
    """
    Return (absolute_change, percent_change) for the most recent day.

    Returns
    -------
    (abs_change, pct_change) : tuple[float, float]
    """
    if len(df) < 2:
        return 0.0, 0.0
    latest = df["Close"].iloc[-1]
    previous = df["Close"].iloc[-2]
    abs_change = latest - previous
    pct_change = (abs_change / previous) * 100 if previous != 0 else 0.0
    return round(float(abs_change), 2), round(float(pct_change), 2)


# ──────────────────────────────────────────────────────────────
# 4.  CSV Export
# ──────────────────────────────────────────────────────────────

def prepare_export_csv(
    df: pd.DataFrame,
    forecast_df: Optional[pd.DataFrame] = None,
    asset_name: str = "",
) -> pd.DataFrame:
    """
    Prepare a combined DataFrame (historical + forecast) for CSV download.

    Parameters
    ----------
    df : pd.DataFrame
        Historical data with indicators.
    forecast_df : pd.DataFrame, optional
        Future forecast with ``Date`` and ``Forecast`` columns.
    asset_name : str
        Name to include in a header column.

    Returns
    -------
    pd.DataFrame
        Ready for ``st.download_button(data=df.to_csv())``.
    """
    export = df.copy()
    export.index.name = "Date"
    export["Asset"] = asset_name

    if forecast_df is not None and not forecast_df.empty:
        fc = forecast_df.copy()
        if "Date" in fc.columns:
            fc = fc.set_index("Date")
        fc["Asset"] = asset_name
        fc["Type"] = "Forecast"
        export["Type"] = "Historical"
        export = pd.concat([export, fc], axis=0)

    return export
