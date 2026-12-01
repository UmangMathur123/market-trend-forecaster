"""
tests/conftest.py
=================
Shared test fixtures for the Gold, Silver & USD/INR forecast system.
All fixtures are deterministic (seeded) and run completely offline.
"""

from __future__ import annotations

import datetime as dt
import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """
    Generate a 120-day synthetic OHLCV DataFrame with DatetimeIndex.
    Deterministic random seed ensures reproducible assertions.
    """
    rng = np.random.default_rng(42)
    n_days = 120
    dates = pd.bdate_range(end=dt.date(2025, 12, 31), periods=n_days)

    # Simulated geometric random walk
    log_returns = rng.normal(loc=0.0005, scale=0.015, size=n_days)
    close = 2000.0 * np.exp(np.cumsum(log_returns))
    open_prices = np.roll(close, 1)
    open_prices[0] = 2000.0

    high = np.maximum(open_prices, close) * (1 + rng.uniform(0.002, 0.01, size=n_days))
    low = np.minimum(open_prices, close) * (1 - rng.uniform(0.002, 0.01, size=n_days))
    volume = rng.integers(10_000, 100_000, size=n_days)

    df = pd.DataFrame(
        {
            "Open": np.round(open_prices, 2),
            "High": np.round(high, 2),
            "Low": np.round(low, 2),
            "Close": np.round(close, 2),
            "Volume": volume,
        },
        index=dates,
    )
    df.index.name = "Date"
    return df


@pytest.fixture
def sample_datasets(sample_ohlcv_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Dictionary of datasets simulating Gold, Silver, and USD/INR.
    """
    gold = sample_ohlcv_df.copy()
    silver = sample_ohlcv_df.copy()
    silver["Close"] = silver["Close"] / 80.0
    silver["Open"] = silver["Open"] / 80.0
    silver["High"] = silver["High"] / 80.0
    silver["Low"] = silver["Low"] / 80.0

    usd_inr = sample_ohlcv_df.copy()
    usd_inr["Close"] = 84.0 + (usd_inr["Close"] - 2000.0) * 0.01
    usd_inr["Open"] = usd_inr["Close"]
    usd_inr["High"] = usd_inr["Close"] + 0.1
    usd_inr["Low"] = usd_inr["Close"] - 0.1

    return {
        "Gold": gold,
        "Silver": silver,
        "USD/INR": usd_inr,
    }


@pytest.fixture
def sample_indicator_df(sample_ohlcv_df: pd.DataFrame) -> pd.DataFrame:
    """
    Sample OHLCV DataFrame with all technical indicators already computed.
    """
    from analysis.indicators import add_all_indicators

    return add_all_indicators(sample_ohlcv_df)
