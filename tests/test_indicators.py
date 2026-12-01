"""
tests/test_indicators.py
========================
Unit tests for all technical indicators and correlation analytics.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analysis.indicators import (
    add_sma,
    add_ema,
    add_rsi,
    add_macd,
    add_bollinger_bands,
    add_returns,
    add_volatility,
    add_atr,
    add_all_indicators,
)
from analysis.correlation import (
    correlation_matrix,
    rolling_correlation,
    gold_silver_ratio,
    generate_insights,
    _describe_corr,
)
from config import SMA_SHORT, SMA_LONG, EMA_SPAN, RSI_PERIOD


class TestIndicators:
    def test_sma_matches_pandas(self, sample_ohlcv_df):
        res = add_sma(sample_ohlcv_df)
        expected_short = sample_ohlcv_df["Close"].rolling(window=SMA_SHORT, min_periods=1).mean()
        expected_long = sample_ohlcv_df["Close"].rolling(window=SMA_LONG, min_periods=1).mean()

        np.testing.assert_allclose(res[f"SMA_{SMA_SHORT}"], expected_short)
        np.testing.assert_allclose(res[f"SMA_{SMA_LONG}"], expected_long)

    def test_ema_matches_pandas(self, sample_ohlcv_df):
        res = add_ema(sample_ohlcv_df)
        expected = sample_ohlcv_df["Close"].ewm(span=EMA_SPAN, adjust=False).mean()
        np.testing.assert_allclose(res[f"EMA_{EMA_SPAN}"], expected)

    def test_rsi_bounds_and_trends(self, sample_ohlcv_df):
        res = add_rsi(sample_ohlcv_df)
        assert "RSI" in res.columns
        assert (res["RSI"] >= 0.0).all()
        assert (res["RSI"] <= 100.0).all()

        # Purely uptrending price should push RSI high
        dates = pd.date_range("2025-01-01", periods=30)
        up_df = pd.DataFrame({"Close": np.linspace(100, 200, 30)}, index=dates)
        up_res = add_rsi(up_df, period=14)
        assert up_res["RSI"].iloc[-1] > 80.0

        # Purely downtrending price should push RSI low
        down_df = pd.DataFrame({"Close": np.linspace(200, 100, 30)}, index=dates)
        down_res = add_rsi(down_df, period=14)
        assert down_res["RSI"].iloc[-1] < 20.0

    def test_macd_relationship(self, sample_ohlcv_df):
        res = add_macd(sample_ohlcv_df)
        assert all(c in res.columns for c in ["MACD", "MACD_Signal", "MACD_Hist"])
        # MACD_Hist = MACD - MACD_Signal
        diff = res["MACD"] - res["MACD_Signal"]
        np.testing.assert_allclose(res["MACD_Hist"], diff, atol=1e-10)

    def test_bollinger_bands_ordering(self, sample_ohlcv_df):
        res = add_bollinger_bands(sample_ohlcv_df)
        assert all(c in res.columns for c in ["BB_Mid", "BB_Upper", "BB_Lower"])
        # Upper >= Mid >= Lower
        assert (res["BB_Upper"] >= res["BB_Mid"]).all()
        assert (res["BB_Mid"] >= res["BB_Lower"]).all()

    def test_returns_and_volatility(self, sample_ohlcv_df):
        res = add_returns(sample_ohlcv_df)
        assert "Daily_Return" in res.columns
        assert res["Daily_Return"].iloc[0] == 0.0  # fillna(0) for first diff

        res_vol = add_volatility(res)
        assert "Volatility" in res_vol.columns
        assert (res_vol["Volatility"] >= 0.0).all()

    def test_atr(self, sample_ohlcv_df):
        res = add_atr(sample_ohlcv_df)
        assert "ATR" in res.columns
        assert (res["ATR"] >= 0.0).all()

    def test_add_all_indicators_no_mutation(self, sample_ohlcv_df):
        orig_cols = list(sample_ohlcv_df.columns)
        res = add_all_indicators(sample_ohlcv_df)
        # Original columns remain intact
        assert list(sample_ohlcv_df.columns) == orig_cols
        # Expected new columns are all present
        expected_new = [
            f"SMA_{SMA_SHORT}", f"SMA_{SMA_LONG}", f"EMA_{EMA_SPAN}",
            "RSI", "MACD", "MACD_Signal", "MACD_Hist",
            "BB_Mid", "BB_Upper", "BB_Lower",
            "Daily_Return", "Volatility", "ATR",
        ]
        for col in expected_new:
            assert col in res.columns


class TestCorrelation:
    def test_correlation_matrix(self, sample_datasets):
        corr = correlation_matrix(sample_datasets)
        assert corr.shape == (3, 3)
        # Diagonal must be 1.0
        for name in sample_datasets:
            assert np.isclose(corr.loc[name, name], 1.0)
        # Symmetric
        assert np.isclose(corr.loc["Gold", "Silver"], corr.loc["Silver", "Gold"])

    def test_rolling_correlation(self, sample_datasets):
        roll_corr = rolling_correlation(sample_datasets, window=10)
        assert len(roll_corr) == 3  # (Gold vs Silver, Gold vs USD/INR, Silver vs USD/INR)
        for series in roll_corr.values():
            valid = series.dropna()
            assert not valid.empty
            assert (valid >= -1.0).all() and (valid <= 1.0).all()

    def test_gold_silver_ratio(self, sample_datasets):
        ratio = gold_silver_ratio(sample_datasets)
        assert ratio is not None
        assert len(ratio) == len(sample_datasets["Gold"])
        assert (ratio > 0).all()

    def test_gold_silver_ratio_missing(self):
        assert gold_silver_ratio({"Gold": pd.DataFrame()}) is None

    def test_describe_corr(self):
        assert "strongly positively" in _describe_corr(0.85)
        assert "moderately negatively" in _describe_corr(-0.5)
        assert "very weakly" in _describe_corr(0.05)

    def test_generate_insights(self, sample_datasets):
        insights = generate_insights(sample_datasets)
        assert isinstance(insights, list)
        assert len(insights) > 0
        assert any("Gold" in s for s in insights)
