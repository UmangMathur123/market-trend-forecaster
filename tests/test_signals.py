"""
tests/test_signals.py
=====================
Unit tests for the rule-based trading signal engine.
"""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest

from utils.signals import compute_signal, SignalVerdict
from config import SIGNAL_WEIGHTS


class TestSignals:
    def test_weights_sum_to_one(self):
        total_weight = sum(SIGNAL_WEIGHTS.values())
        assert np.isclose(total_weight, 1.0)

    def test_empty_dataframe(self):
        verdict = compute_signal(pd.DataFrame())
        assert verdict.signal == "Neutral"
        assert verdict.final_score == 0.0
        assert verdict.rules == []

    def test_strongly_bullish_case(self):
        dates = pd.date_range("2025-01-01", periods=10)
        # Construct synthetic row at the end that triggers all bullish signals:
        # - SMA_20 (110) > SMA_50 (100)
        # - RSI = 25 (oversold buy signal)
        # - MACD_Hist = 1.5 > 0
        # - Price (95) near Lower Bollinger Band (95 <= Lower BB 100)
        df = pd.DataFrame(
            {
                "Close": [100.0] * 9 + [100.0],
                "SMA_20": [110.0] * 10,
                "SMA_50": [100.0] * 10,
                "RSI": [25.0] * 10,
                "MACD": [2.0] * 10,
                "MACD_Signal": [0.5] * 10,
                "MACD_Hist": [1.5] * 10,
                "BB_Mid": [110.0] * 10,
                "BB_Upper": [120.0] * 10,
                "BB_Lower": [100.0] * 10,
            },
            index=dates,
        )
        forecast_df = pd.DataFrame(
            {"Date": [dates[-1] + pd.Timedelta(days=1)], "Forecast": [120.0]}  # +20% forecast
        )

        verdict = compute_signal(df, forecast_df)
        assert verdict.signal == "Bullish"
        assert verdict.final_score >= 0.25
        assert verdict.final_score <= 1.0
        assert len(verdict.rules) == 5

    def test_strongly_bearish_case(self):
        dates = pd.date_range("2025-01-01", periods=10)
        # Construct synthetic row at the end that triggers all bearish signals:
        # - SMA_20 (90) < SMA_50 (100)
        # - RSI = 85 (overbought sell signal)
        # - MACD_Hist = -1.5 < 0
        # - Price (120) near Upper Bollinger Band (120)
        df = pd.DataFrame(
            {
                "Close": [100.0] * 9 + [120.0],
                "SMA_20": [90.0] * 10,
                "SMA_50": [100.0] * 10,
                "RSI": [85.0] * 10,
                "MACD": [0.5] * 10,
                "MACD_Signal": [2.0] * 10,
                "MACD_Hist": [-1.5] * 10,
                "BB_Mid": [100.0] * 10,
                "BB_Upper": [120.0] * 10,
                "BB_Lower": [80.0] * 10,
            },
            index=dates,
        )
        forecast_df = pd.DataFrame(
            {"Date": [dates[-1] + pd.Timedelta(days=1)], "Forecast": [80.0]}  # -33% forecast
        )

        verdict = compute_signal(df, forecast_df)
        assert verdict.signal == "Bearish"
        assert verdict.final_score <= -0.25
        assert verdict.final_score >= -1.0

    def test_neutral_case(self):
        dates = pd.date_range("2025-01-01", periods=10)
        df = pd.DataFrame(
            {
                "Close": [100.0] * 10,
                "SMA_20": [100.0] * 10,
                "SMA_50": [100.0] * 10,
                "RSI": [50.0] * 10,
                "MACD": [0.0] * 10,
                "MACD_Signal": [0.0] * 10,
                "MACD_Hist": [0.0] * 10,
                "BB_Mid": [100.0] * 10,
                "BB_Upper": [110.0] * 10,
                "BB_Lower": [90.0] * 10,
            },
            index=dates,
        )
        forecast_df = pd.DataFrame(
            {"Date": [dates[-1] + pd.Timedelta(days=1)], "Forecast": [100.0]}
        )

        verdict = compute_signal(df, forecast_df)
        assert verdict.signal == "Neutral"
        assert abs(verdict.final_score) < 0.25
