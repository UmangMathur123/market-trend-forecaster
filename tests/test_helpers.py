"""
tests/test_helpers.py
=====================
Unit tests for conversion formulas, currency formatting, metrics, and CSV export.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from utils.helpers import (
    gold_usd_to_inr_per_10g,
    silver_usd_to_inr_per_kg,
    convert_series_to_inr,
    format_number,
    format_large_number,
    format_pct_change,
    compute_52_week_high_low,
    compute_daily_change,
    prepare_export_csv,
)
from config import GRAMS_PER_TROY_OZ, KG_PER_TROY_OZ


class TestHelpers:
    def test_gold_usd_to_inr_math(self):
        gold_usd = 2000.0
        rate = 84.0
        expected = round((gold_usd / GRAMS_PER_TROY_OZ) * 10 * rate, 2)
        actual = gold_usd_to_inr_per_10g(gold_usd, rate)
        assert np.isclose(actual, expected)
        # Using 31.1035 exact constant
        assert np.isclose(actual, 54013.21, atol=0.05)

    def test_silver_usd_to_inr_math(self):
        silver_usd = 25.0
        rate = 84.0
        expected = round((silver_usd / KG_PER_TROY_OZ) * rate, 2)
        actual = silver_usd_to_inr_per_kg(silver_usd, rate)
        assert np.isclose(actual, expected)
        assert np.isclose(actual, 67516.52, atol=0.05)

    def test_convert_series_to_inr(self):
        dates = pd.date_range("2025-01-01", periods=3)
        price_series = pd.Series([2000.0, 2050.0, 2100.0], index=dates)
        rate_series = pd.Series([84.0, 84.5, 85.0], index=dates)

        inr_gold = convert_series_to_inr(price_series, rate_series, "Gold")
        assert len(inr_gold) == 3
        assert inr_gold.name == "INR_per_10g"
        assert inr_gold.iloc[0] == round((2000.0 / GRAMS_PER_TROY_OZ) * 10 * 84.0, 2)

        inr_silver = convert_series_to_inr(price_series, rate_series, "Silver")
        assert inr_silver.name == "INR_per_kg"

        with pytest.raises(ValueError, match="INR conversion not applicable"):
            convert_series_to_inr(price_series, rate_series, "UnsupportedAsset")

    def test_format_large_number(self):
        assert format_large_number(15_000_000) == "₹1.50 Cr"
        assert format_large_number(7_500_000) == "₹75.00 L"
        assert format_large_number(25_000) == "₹25.00 K"
        assert format_large_number(550.50) == "₹550.50"
        assert format_large_number(np.nan) == "N/A"

    def test_format_number_and_pct(self):
        assert format_number(1950.45, prefix="$") == "$1,950.45"
        assert format_number(np.nan) == "N/A"

        assert format_pct_change(2.35) == "▲ +2.35%"
        assert format_pct_change(-1.12) == "▼ -1.12%"
        assert format_pct_change(0.0) == "▲ +0.00%"
        assert format_pct_change(np.nan) == "N/A"

    def test_compute_52_week_high_low(self):
        dates = pd.date_range("2025-01-01", periods=300)
        values = list(range(100, 400))
        df = pd.DataFrame({"Close": values}, index=dates)
        high, low = compute_52_week_high_low(df)
        assert high == 399.0
        # Last 252 rows from 300: index 48 to 299 (values 148 to 399)
        assert low == 148.0

    def test_compute_daily_change(self):
        dates = pd.date_range("2025-01-01", periods=2)
        df = pd.DataFrame({"Close": [100.0, 105.0]}, index=dates)
        abs_chg, pct_chg = compute_daily_change(df)
        assert abs_chg == 5.0
        assert pct_chg == 5.0

    def test_prepare_export_csv(self, sample_ohlcv_df):
        forecast_df = pd.DataFrame(
            {
                "Date": pd.bdate_range("2026-01-01", periods=5),
                "Forecast": [2100.0, 2110.0, 2120.0, 2130.0, 2140.0],
            }
        )
        export = prepare_export_csv(sample_ohlcv_df, forecast_df=forecast_df, asset_name="Gold")
        assert "Asset" in export.columns
        assert "Type" in export.columns
        assert (export["Asset"] == "Gold").all()
        assert (export["Type"] == "Historical").sum() == len(sample_ohlcv_df)
        assert (export["Type"] == "Forecast").sum() == len(forecast_df)
