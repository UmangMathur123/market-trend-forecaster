"""
tests/test_data.py
==================
Unit tests for data loader, cleaner, and sample data generator.
All tests run offline.
"""

from __future__ import annotations

from unittest.mock import patch
import numpy as np
import pandas as pd
import pytest

from data.cleaner import (
    remove_duplicates,
    fill_missing,
    clip_outliers,
    clean_single,
    align_dates,
    clean_all,
)
from data.loader import load_data, load_all_assets, _fetch_yfinance
from data.sample.generate_sample import generate_all_samples, _generate_ohlcv


class TestDataCleaner:
    def test_remove_duplicates(self):
        dates = pd.to_datetime(["2025-01-01", "2025-01-02", "2025-01-02", "2025-01-03"])
        df = pd.DataFrame({"Close": [10.0, 20.0, 25.0, 30.0]}, index=dates)
        cleaned = remove_duplicates(df)
        assert len(cleaned) == 3
        assert cleaned.loc["2025-01-02", "Close"] == 20.0  # keeps first

    def test_fill_missing(self):
        dates = pd.date_range("2025-01-01", periods=5)
        df = pd.DataFrame({"Close": [np.nan, 20.0, np.nan, 40.0, np.nan]}, index=dates)
        filled = fill_missing(df)
        assert filled["Close"].isna().sum() == 0
        assert filled.iloc[0]["Close"] == 20.0  # bfilled leading nan
        assert filled.iloc[2]["Close"] == 20.0  # ffilled middle nan
        assert filled.iloc[4]["Close"] == 40.0  # ffilled trailing nan

    def test_clip_outliers(self):
        dates = pd.date_range("2025-01-01", periods=10)
        # Normal values around 100 with one massive outlier of 10000
        values = [100.0, 101.0, 99.0, 100.5, 99.5, 100.0, 102.0, 98.0, 100.0, 10000.0]
        df = pd.DataFrame({"Close": values}, index=dates)
        clipped = clip_outliers(df, columns=["Close"], iqr_factor=3.0)
        assert len(clipped) == 10  # Preserves rows (winsorised, not dropped)
        assert clipped["Close"].max() < 200.0  # Outlier capped

    def test_clean_single(self, sample_ohlcv_df):
        # Inject duplicates, a NaN, and an extreme outlier
        dirty = sample_ohlcv_df.copy()
        dup_row = dirty.iloc[[0]]
        dirty = pd.concat([dirty, dup_row])
        dirty.iloc[10, dirty.columns.get_loc("Close")] = np.nan
        dirty.iloc[20, dirty.columns.get_loc("Close")] = 999999.0

        cleaned = clean_single(dirty)
        assert len(cleaned) == len(sample_ohlcv_df)
        assert cleaned["Close"].isna().sum() == 0
        assert cleaned["Close"].max() < 100000.0

    def test_align_dates_inner(self):
        dates_a = pd.date_range("2025-01-01", periods=4)
        dates_b = pd.date_range("2025-01-02", periods=4)  # overlap is 02, 03, 04
        df_a = pd.DataFrame({"Close": [1, 2, 3, 4]}, index=dates_a)
        df_b = pd.DataFrame({"Close": [20, 30, 40, 50]}, index=dates_b)

        aligned = align_dates({"A": df_a, "B": df_b}, method="inner")
        assert len(aligned["A"]) == 3
        assert len(aligned["B"]) == 3
        assert (aligned["A"].index == aligned["B"].index).all()
        assert aligned["A"].index[0] == pd.Timestamp("2025-01-02")

    def test_clean_all(self, sample_datasets):
        cleaned = clean_all(sample_datasets, align=True)
        assert set(cleaned.keys()) == set(sample_datasets.keys())
        # All datasets share identical index
        first_idx = list(cleaned.values())[0].index
        for df in cleaned.values():
            assert (df.index == first_idx).all()


class TestDataLoader:
    def test_load_sample_csv_generation(self, tmp_path):
        samples = generate_all_samples(output_dir=tmp_path)
        assert "Gold" in samples
        assert "Silver" in samples
        assert "USD_INR" in samples
        for name, df in samples.items():
            assert not df.empty
            assert all(c in df.columns for c in ["Open", "High", "Low", "Close", "Volume"])

    def test_load_data_force_sample(self):
        df = load_data("Gold", lookback_days=60, force_sample=True)
        assert not df.empty
        assert isinstance(df.index, pd.DatetimeIndex)
        assert df.attrs.get("used_fallback") is True
        assert len(df) <= 60

    def test_load_data_invalid_asset(self):
        with pytest.raises(ValueError, match="Unknown asset"):
            load_data("NonExistentAsset", force_sample=True)

    @patch("data.loader._fetch_yfinance")
    def test_load_data_fallback_when_yfinance_none(self, mock_fetch):
        mock_fetch.return_value = None
        df = load_data("Silver", lookback_days=50, force_sample=False)
        assert not df.empty
        assert df.attrs.get("used_fallback") is True
        mock_fetch.assert_called_once()

    @patch("yfinance.download")
    def test_fetch_yfinance_retry_logic(self, mock_download):
        mock_download.side_effect = Exception("Network timeout")
        # Ensure retries are attempted and returns None without crashing
        with patch("time.sleep"):  # skip sleep in tests
            result = _fetch_yfinance("GC=F", "2025-01-01", "2025-01-10", retries=2)
        assert result is None
        assert mock_download.call_count == 2

    def test_load_all_assets(self):
        datasets = load_all_assets(lookback_days=30, force_sample=True)
        assert "Gold" in datasets
        assert "Silver" in datasets
        assert "USD/INR" in datasets
        for df in datasets.values():
            assert not df.empty
