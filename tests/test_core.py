"""
tests/test_core.py
==================
Consolidated unit test suite for the core components:
1. Technical Indicators (SMA, EMA, RSI, MACD, Bollinger Bands, Volatility, ATR)
2. Feature Engineering & Time-Based Splitting (No leakage guarantee)
3. Model Evaluation Metrics (MAE, RMSE, MAPE, Directional Accuracy, Best Picker)
4. Rule-Based Signal Engine (Individual rules and aggregated verdict)

Run with:
    pytest tests/test_core.py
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
from models.features import (
    add_lag_features,
    add_rolling_features,
    add_calendar_features,
    build_feature_matrix,
    time_based_split,
)
from models.evaluate import (
    mae,
    rmse,
    mape,
    directional_accuracy,
    evaluate_all_models,
    pick_best_model,
)
from utils.signals import compute_signal, SignalVerdict
from utils.helpers import (
    gold_usd_to_inr_per_10g,
    silver_usd_to_inr_per_kg,
    compute_52_week_high_low,
    compute_daily_change,
)


# ──────────────────────────────────────────────────────────────
# Fixtures
# ──────────────────────────────────────────────────────────────

@pytest.fixture
def sample_ohlcv_df() -> pd.DataFrame:
    """Generate 100 days of synthetic OHLCV data for unit testing."""
    n_days = 100
    dates = pd.bdate_range(end="2026-11-19", periods=n_days)
    
    # Deterministic price path
    base_price = 2000.0
    rng = np.random.default_rng(42)
    daily_returns = rng.normal(0.0005, 0.01, size=n_days)
    close_prices = base_price * np.cumprod(1 + daily_returns)
    
    df = pd.DataFrame(
        {
            "Open": np.roll(close_prices, 1),
            "High": close_prices * 1.01,
            "Low": close_prices * 0.99,
            "Close": close_prices,
            "Volume": rng.integers(10000, 50000, size=n_days),
        },
        index=dates,
    )
    df.index.name = "Date"
    df.iloc[0, df.columns.get_loc("Open")] = base_price
    return df


# ──────────────────────────────────────────────────────────────
# 1. Technical Indicator Tests
# ──────────────────────────────────────────────────────────────

class TestIndicators:
    def test_sma_addition(self, sample_ohlcv_df: pd.DataFrame):
        df = add_sma(sample_ohlcv_df)
        assert "SMA_20" in df.columns
        assert "SMA_50" in df.columns
        assert not df["SMA_20"].isna().all()
        # SMA should equal simple mean over rolling window
        expected_sma20 = sample_ohlcv_df["Close"].iloc[19:39].mean()
        assert np.isclose(df["SMA_20"].iloc[38], expected_sma20, atol=1e-2)

    def test_ema_addition(self, sample_ohlcv_df: pd.DataFrame):
        df = add_ema(sample_ohlcv_df)
        assert "EMA_20" in df.columns
        assert not df["EMA_20"].isna().all()

    def test_rsi_bounds(self, sample_ohlcv_df: pd.DataFrame):
        df = add_rsi(sample_ohlcv_df)
        assert "RSI" in df.columns
        # RSI must strictly lie between 0 and 100
        assert (df["RSI"] >= 0).all()
        assert (df["RSI"] <= 100).all()

    def test_macd_relationship(self, sample_ohlcv_df: pd.DataFrame):
        df = add_macd(sample_ohlcv_df)
        assert "MACD" in df.columns
        assert "MACD_Signal" in df.columns
        assert "MACD_Hist" in df.columns
        # MACD_Hist must strictly equal MACD - MACD_Signal
        diff = df["MACD"] - df["MACD_Signal"]
        np.testing.assert_allclose(df["MACD_Hist"], diff, atol=1e-6)

    def test_bollinger_bands(self, sample_ohlcv_df: pd.DataFrame):
        df = add_bollinger_bands(sample_ohlcv_df)
        assert "BB_Upper" in df.columns
        assert "BB_Lower" in df.columns
        assert "BB_Mid" in df.columns
        # Upper band must be greater than or equal to lower band
        assert (df["BB_Upper"] >= df["BB_Lower"]).all()

    def test_returns_and_volatility(self, sample_ohlcv_df: pd.DataFrame):
        df = add_returns(sample_ohlcv_df)
        df = add_volatility(df)
        assert "Daily_Return" in df.columns
        assert "Volatility" in df.columns
        assert (df["Volatility"] >= 0).all()

    def test_add_all_indicators(self, sample_ohlcv_df: pd.DataFrame):
        df = add_all_indicators(sample_ohlcv_df)
        required_cols = [
            "SMA_20", "SMA_50", "EMA_20", "RSI", "MACD",
            "MACD_Signal", "MACD_Hist", "BB_Mid", "BB_Upper",
            "BB_Lower", "Daily_Return", "Volatility", "ATR"
        ]
        for col in required_cols:
            assert col in df.columns


# ──────────────────────────────────────────────────────────────
# 2. Feature Engineering & Split Tests (No Data Leakage)
# ──────────────────────────────────────────────────────────────

class TestFeatures:
    def test_lag_features_shift(self, sample_ohlcv_df: pd.DataFrame):
        df = add_lag_features(sample_ohlcv_df, lags=[1, 2])
        assert "Lag_1" in df.columns
        assert "Lag_2" in df.columns
        # Lag_1 at index i must equal Close at index i-1
        assert df["Lag_1"].iloc[5] == sample_ohlcv_df["Close"].iloc[4]
        assert df["Lag_2"].iloc[5] == sample_ohlcv_df["Close"].iloc[3]

    def test_rolling_features_shift(self, sample_ohlcv_df: pd.DataFrame):
        df = add_rolling_features(sample_ohlcv_df, windows=[5])
        assert "Roll_Mean_5" in df.columns
        assert "Roll_Std_5" in df.columns

    def test_calendar_features(self, sample_ohlcv_df: pd.DataFrame):
        df = add_calendar_features(sample_ohlcv_df)
        assert "DayOfWeek" in df.columns
        assert "Month" in df.columns
        assert "Quarter" in df.columns
        assert df["DayOfWeek"].between(0, 6).all()

    def test_build_feature_matrix(self, sample_ohlcv_df: pd.DataFrame):
        df = add_all_indicators(sample_ohlcv_df)
        X, y = build_feature_matrix(df)
        # Check alignment
        assert len(X) == len(y)
        assert not X.empty
        # Target y must match original Close on those indices
        assert (y == df.loc[X.index, "Close"]).all()
        # Target Close should NOT be a feature in X (prevents target leakage)
        assert "Close" not in X.columns

    def test_time_based_split_chronological(self, sample_ohlcv_df: pd.DataFrame):
        df = add_all_indicators(sample_ohlcv_df)
        X, y = build_feature_matrix(df)
        X_train, X_test, y_train, y_test = time_based_split(X, y, test_ratio=0.20)
        
        # Verify sizes
        assert len(X_train) + len(X_test) == len(X)
        assert abs(len(X_test) - len(X) * 0.20) <= 1

        # Verify strict temporal ordering: Train max date < Test min date
        assert X_train.index.max() < X_test.index.min()
        assert y_train.index.max() < y_test.index.min()


# ──────────────────────────────────────────────────────────────
# 3. Model Evaluation Tests
# ──────────────────────────────────────────────────────────────

class TestEvaluation:
    def test_perfect_prediction(self):
        y_true = np.array([100.0, 102.0, 105.0, 103.0])
        y_pred = np.array([100.0, 102.0, 105.0, 103.0])

        assert mae(y_true, y_pred) == 0.0
        assert rmse(y_true, y_pred) == 0.0
        assert mape(y_true, y_pred) == 0.0
        assert directional_accuracy(y_true, y_pred) == 100.0

    def test_imperfect_prediction_metrics(self):
        y_true = np.array([100.0, 110.0, 120.0])
        y_pred = np.array([105.0, 115.0, 125.0])

        assert np.isclose(mae(y_true, y_pred), 5.0)
        assert np.isclose(rmse(y_true, y_pred), 5.0)
        assert mape(y_true, y_pred) > 0

    def test_directional_accuracy(self):
        y_true = np.array([100.0, 105.0, 102.0, 108.0])  # diffs: +5, -3, +6
        y_pred = np.array([100.0, 106.0, 104.0, 110.0])  # diffs: +6, -2, +6 (all 3 correct directions)
        assert directional_accuracy(y_true, y_pred) == 100.0

        y_wrong = np.array([100.0, 95.0, 110.0, 100.0])  # diffs: -5, +15, -10 (0 correct directions)
        assert directional_accuracy(y_true, y_wrong) == 0.0

    def test_evaluate_all_models_and_picker(self):
        y_test = np.array([100.0, 105.0, 110.0, 115.0])
        mock_results = {
            "Model_A": {"predictions": np.array([101.0, 104.0, 111.0, 114.0])},  # Error = 1
            "Model_B": {"predictions": np.array([110.0, 115.0, 120.0, 125.0])},  # Error = 10
        }
        df_eval = evaluate_all_models(mock_results, y_test)
        assert len(df_eval) == 2
        assert "Model" in df_eval.columns
        assert "RMSE" in df_eval.columns

        best = pick_best_model(df_eval, metric="RMSE")
        assert best == "Model_A"


# ──────────────────────────────────────────────────────────────
# 4. Signal Engine Tests
# ──────────────────────────────────────────────────────────────

class TestSignals:
    def test_signal_verdict_structure(self, sample_ohlcv_df: pd.DataFrame):
        df = add_all_indicators(sample_ohlcv_df)
        verdict = compute_signal(df)
        
        assert isinstance(verdict, SignalVerdict)
        assert verdict.signal in ["Bullish", "Bearish", "Neutral"]
        assert -1.0 <= verdict.final_score <= 1.0
        assert len(verdict.rules) == 5
        assert verdict.emoji in ["🟢", "🔴", "🟡"]

    def test_empty_dataframe_signal(self):
        verdict = compute_signal(pd.DataFrame())
        assert verdict.signal == "Neutral"
        assert verdict.final_score == 0.0


# ──────────────────────────────────────────────────────────────
# 5. Helper & Conversion Tests
# ──────────────────────────────────────────────────────────────

class TestHelpers:
    def test_gold_conversion(self):
        # 1 oz = 31.1035 g. At $2000/oz and USD/INR = 83:
        # Price per 10g = (2000 / 31.1035) * 10 * 83 ≈ 53,370.19
        converted = gold_usd_to_inr_per_10g(2000.0, 83.0)
        assert np.isclose(converted, 53370.19, atol=1.0)

    def test_silver_conversion(self):
        # 1 oz = 0.0311035 kg. At $25/oz and USD/INR = 83:
        # Price per kg = (25 / 0.0311035) * 83 ≈ 66,712.75
        converted = silver_usd_to_inr_per_kg(25.0, 83.0)
        assert np.isclose(converted, 66712.75, atol=1.0)

    def test_high_low_change(self, sample_ohlcv_df: pd.DataFrame):
        high, low = compute_52_week_high_low(sample_ohlcv_df)
        assert high >= low
        abs_chg, pct_chg = compute_daily_change(sample_ohlcv_df)
        assert isinstance(abs_chg, float)
        assert isinstance(pct_chg, float)
