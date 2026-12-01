"""
data/cleaner.py
===============
Cleans raw OHLCV DataFrames fetched by ``loader.py``.

Steps
-----
1. Remove duplicate dates.
2. Forward-fill (then back-fill) missing values.
3. Clip extreme outliers (beyond 3 × IQR).
4. Date-align multiple assets to a common business-day index.

All functions return new DataFrames — originals are never mutated.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


# ──────────────────────────────────────────────────────────────
# 1.  Single-asset cleaning
# ──────────────────────────────────────────────────────────────

def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop rows with duplicate index (dates).  Keeps the first occurrence.

    Parameters
    ----------
    df : pd.DataFrame
        OHLCV DataFrame with DatetimeIndex.

    Returns
    -------
    pd.DataFrame
    """
    if df.index.duplicated().any():
        df = df[~df.index.duplicated(keep="first")]
    return df


def fill_missing(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values using forward-fill, then back-fill for any
    remaining NaNs at the start of the series.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
    """
    df = df.ffill()   # propagate last known value forward
    df = df.bfill()   # fill any leading NaNs with the next known value
    return df


def clip_outliers(
    df: pd.DataFrame,
    columns: Optional[list[str]] = None,
    iqr_factor: float = 3.0,
) -> pd.DataFrame:
    """
    Winsorise (clip) outliers to ``[Q1 - iqr_factor*IQR, Q3 + iqr_factor*IQR]``
    for the specified numeric columns.

    This is gentler than dropping rows — it preserves the time-series length
    while capping extreme values that would distort indicators.

    Parameters
    ----------
    df : pd.DataFrame
    columns : list[str], optional
        Columns to clip.  Defaults to ``["Open", "High", "Low", "Close"]``.
    iqr_factor : float
        Multiplier for the inter-quartile range (default 3.0 is conservative).

    Returns
    -------
    pd.DataFrame
    """
    if columns is None:
        columns = [c for c in ["Open", "High", "Low", "Close"] if c in df.columns]

    df = df.copy()
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - iqr_factor * iqr
        upper = q3 + iqr_factor * iqr
        df[col] = df[col].clip(lower=lower, upper=upper)

    return df


def clean_single(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full cleaning pipeline for one asset's DataFrame.

    1. Sort by date.
    2. Remove duplicate dates.
    3. Forward- / back-fill missing values.
    4. Clip outliers.

    Parameters
    ----------
    df : pd.DataFrame
        Raw OHLCV DataFrame with DatetimeIndex.

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame.
    """
    df = df.sort_index()
    df = remove_duplicates(df)
    df = fill_missing(df)
    df = clip_outliers(df)
    return df


# ──────────────────────────────────────────────────────────────
# 2.  Multi-asset date alignment
# ──────────────────────────────────────────────────────────────

def align_dates(
    datasets: dict[str, pd.DataFrame],
    method: str = "inner",
) -> dict[str, pd.DataFrame]:
    """
    Align multiple assets to a **common** set of trading dates.

    Parameters
    ----------
    datasets : dict[str, pd.DataFrame]
        ``{"Gold": df_gold, "Silver": df_silver, "USD/INR": df_inr}``
    method : str
        ``"inner"`` keeps only dates present in *all* assets.
        ``"outer"`` keeps the union (NaNs filled forward).

    Returns
    -------
    dict[str, pd.DataFrame]
        Same keys, DataFrames trimmed / filled to a shared index.
    """
    if not datasets:
        return datasets

    # Find common / union index
    indexes = [df.index for df in datasets.values()]
    if method == "inner":
        common_idx = indexes[0]
        for idx in indexes[1:]:
            common_idx = common_idx.intersection(idx)
    else:
        common_idx = indexes[0]
        for idx in indexes[1:]:
            common_idx = common_idx.union(idx)

    common_idx = common_idx.sort_values()

    result: dict[str, pd.DataFrame] = {}
    for name, df in datasets.items():
        df = df.reindex(common_idx)
        df = fill_missing(df)       # fill any new gaps introduced by reindex
        result[name] = df

    return result


# ──────────────────────────────────────────────────────────────
# 3.  Convenience wrapper
# ──────────────────────────────────────────────────────────────

def clean_all(
    datasets: dict[str, pd.DataFrame],
    align: bool = True,
) -> dict[str, pd.DataFrame]:
    """
    Clean every asset and optionally align their date indexes.

    Parameters
    ----------
    datasets : dict[str, pd.DataFrame]
        Raw data per asset (from ``loader.load_all_assets``).
    align : bool
        Whether to inner-join dates across assets.

    Returns
    -------
    dict[str, pd.DataFrame]
        Cleaned (and optionally aligned) DataFrames.
    """
    cleaned = {name: clean_single(df) for name, df in datasets.items()}
    if align and len(cleaned) > 1:
        cleaned = align_dates(cleaned, method="inner")
    return cleaned
