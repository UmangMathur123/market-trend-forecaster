"""
analysis/correlation.py
=======================
Cross-asset correlation analysis for Gold, Silver and USD/INR.

Functions
---------
- ``correlation_matrix``   — full Pearson correlation heatmap data
- ``rolling_correlation``  — 30-day rolling pairwise correlation
- ``gold_silver_ratio``    — Gold price / Silver price over time
- ``generate_insights``    — plain-English auto-generated commentary
"""

from __future__ import annotations

from itertools import combinations
from typing import Optional

import numpy as np
import pandas as pd

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import ROLLING_CORR_WINDOW


# ──────────────────────────────────────────────────────────────
# 1.  Correlation Matrix
# ──────────────────────────────────────────────────────────────

def correlation_matrix(
    datasets: dict[str, pd.DataFrame],
    column: str = "Close",
) -> pd.DataFrame:
    """
    Compute the Pearson correlation matrix across all assets.

    Parameters
    ----------
    datasets : dict[str, pd.DataFrame]
        Date-aligned DataFrames (from ``cleaner.clean_all``).
    column : str
        Which price column to correlate (default ``"Close"``).

    Returns
    -------
    pd.DataFrame
        Square correlation matrix (asset × asset).
    """
    # Build a combined DataFrame with one column per asset
    combined = pd.DataFrame({
        name: df[column] for name, df in datasets.items() if column in df.columns
    })
    return combined.corr()


# ──────────────────────────────────────────────────────────────
# 2.  Rolling Correlation
# ──────────────────────────────────────────────────────────────

def rolling_correlation(
    datasets: dict[str, pd.DataFrame],
    column: str = "Close",
    window: int = ROLLING_CORR_WINDOW,
) -> dict[str, pd.Series]:
    """
    Compute rolling Pearson correlation for every unique pair of assets.

    Parameters
    ----------
    datasets : dict[str, pd.DataFrame]
    column : str
    window : int
        Rolling window in trading days (default 30).

    Returns
    -------
    dict[str, pd.Series]
        Keys like ``"Gold vs Silver"``, values are rolling correlation Series.
    """
    names = list(datasets.keys())
    result: dict[str, pd.Series] = {}

    for a, b in combinations(names, 2):
        s_a = datasets[a][column]
        s_b = datasets[b][column]
        label = f"{a} vs {b}"
        result[label] = s_a.rolling(window=window, min_periods=window).corr(s_b)

    return result


# ──────────────────────────────────────────────────────────────
# 3.  Gold / Silver Ratio
# ──────────────────────────────────────────────────────────────

def gold_silver_ratio(
    datasets: dict[str, pd.DataFrame],
) -> Optional[pd.Series]:
    """
    Gold / Silver price ratio over time.

    - Historical average is roughly 60–70.
    - Ratio > 80 → silver is "cheap" relative to gold.
    - Ratio < 50 → gold is "cheap" relative to silver.

    Returns
    -------
    pd.Series or None
        Returns ``None`` if either Gold or Silver data is missing.
    """
    if "Gold" not in datasets or "Silver" not in datasets:
        return None

    gold_close = datasets["Gold"]["Close"]
    silver_close = datasets["Silver"]["Close"]

    # Avoid division by zero
    ratio = gold_close / silver_close.replace(0, np.nan)
    ratio.name = "Gold_Silver_Ratio"
    return ratio


# ──────────────────────────────────────────────────────────────
# 4.  Auto-Generated Insights (plain English)
# ──────────────────────────────────────────────────────────────

def _describe_corr(value: float) -> str:
    """Human-readable description of a correlation coefficient."""
    abs_val = abs(value)
    if abs_val >= 0.8:
        strength = "very strongly"
    elif abs_val >= 0.6:
        strength = "strongly"
    elif abs_val >= 0.4:
        strength = "moderately"
    elif abs_val >= 0.2:
        strength = "weakly"
    else:
        strength = "very weakly"
    direction = "positively" if value >= 0 else "negatively"
    return f"{strength} {direction} correlated"


def generate_insights(
    datasets: dict[str, pd.DataFrame],
) -> list[str]:
    """
    Produce plain-English insight sentences about cross-asset relationships.

    Returns
    -------
    list[str]
        Each string is a standalone insight suitable for display in the UI.
    """
    insights: list[str] = []

    # --- Correlation-based insights ---
    corr = correlation_matrix(datasets)
    names = list(datasets.keys())

    for a, b in combinations(names, 2):
        if a in corr.index and b in corr.columns:
            val = corr.loc[a, b]
            desc = _describe_corr(val)
            insights.append(
                f"📊 **{a}** and **{b}** are {desc} "
                f"(r = {val:+.2f})."
            )

    # --- Gold/Silver ratio insight ---
    gs_ratio = gold_silver_ratio(datasets)
    if gs_ratio is not None and len(gs_ratio.dropna()) > 0:
        current_ratio = gs_ratio.dropna().iloc[-1]
        avg_ratio = gs_ratio.dropna().mean()
        insights.append(
            f"⚖️ Current Gold/Silver ratio is **{current_ratio:.1f}** "
            f"(historical average in this period: {avg_ratio:.1f})."
        )
        if current_ratio > 80:
            insights.append(
                "💡 The ratio is above 80 — historically, this suggests "
                "silver may be undervalued relative to gold."
            )
        elif current_ratio < 50:
            insights.append(
                "💡 The ratio is below 50 — historically, this suggests "
                "gold may be undervalued relative to silver."
            )

    # --- Volatility comparison ---
    vol_summary: dict[str, float] = {}
    for name, df in datasets.items():
        if "Close" in df.columns and len(df) > 20:
            daily_ret = df["Close"].pct_change().dropna()
            ann_vol = daily_ret.std() * np.sqrt(252) * 100
            vol_summary[name] = ann_vol

    if vol_summary:
        most_vol = max(vol_summary, key=vol_summary.get)   # type: ignore[arg-type]
        least_vol = min(vol_summary, key=vol_summary.get)   # type: ignore[arg-type]
        insights.append(
            f"📈 **{most_vol}** is the most volatile asset "
            f"({vol_summary[most_vol]:.1f}% annualised), "
            f"while **{least_vol}** is the least volatile "
            f"({vol_summary[least_vol]:.1f}% annualised)."
        )

    # --- Recent trend direction ---
    for name, df in datasets.items():
        if "Close" in df.columns and len(df) >= 20:
            recent_20 = df["Close"].iloc[-20:]
            change_pct = (recent_20.iloc[-1] / recent_20.iloc[0] - 1) * 100
            direction = "up" if change_pct > 0 else "down"
            insights.append(
                f"{'🟢' if change_pct > 0 else '🔴'} **{name}** is "
                f"**{direction} {abs(change_pct):.1f}%** over the last 20 trading days."
            )

    return insights
