"""
tests/test_features.py
======================
Unit tests for time-series feature engineering and leakage prevention.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.features import (
    add_lag_features,
    add_rolling_features,
    add_momentum_features,
    add_calendar_features,
    add_indicator_features,
    build_feature_matrix,
    time_based_split,
)
from config import LAG_DAYS, ROLLING_WINDOWS


class TestFeatures:
    def test_add_lag_features(self, sample_ohlcv_df):
        res = add_lag_features(sample_ohlcv_df)
        for lag in LAG_DAYS:
            col = f"Lag_{lag}"
            assert col in res.columns
            # Assert exact match with shifted close
            np.testing.assert_allclose(
                res[col].iloc[lag:], sample_ohlcv_df["Close"].iloc[:-lag]
            )

    def test_add_rolling_features_no_leakage(self, sample_ohlcv_df):
        res = add_rolling_features(sample_ohlcv_df)
        for w in ROLLING_WINDOWS:
            mean_col = f"Roll_Mean_{w}"
            std_col = f"Roll_Std_{w}"
            assert mean_col in res.columns
            assert std_col in res.columns
            # Confirm Roll_Mean_w at row t does NOT include Close at row t
            # By definition, Roll_Mean at row t should be mean of Close[t-w : t]
            expected_at_30 = sample_ohlcv_df["Close"].iloc[30 - w:30].mean()
            assert np.isclose(res[mean_col].iloc[30], expected_at_30)

    def test_add_momentum_features(self, sample_ohlcv_df):
        res = add_momentum_features(sample_ohlcv_df)
        assert "Momentum_1d" in res.columns
        assert "Momentum_5d" in res.columns
        assert "Momentum_10d" in res.columns

    def test_add_calendar_features(self, sample_ohlcv_df):
        res = add_calendar_features(sample_ohlcv_df)
        for col in ["DayOfWeek", "Month", "Quarter", "IsMonthStart", "IsMonthEnd"]:
            assert col in res.columns
            assert not res[col].isna().any()

    def test_build_feature_matrix(self, sample_indicator_df):
        X, y = build_feature_matrix(sample_indicator_df)
        assert not X.empty
        assert len(X) == len(y)
        assert (X.index == y.index).all()
        # No NaNs anywhere
        assert not X.isna().any().any()
        assert not y.isna().any()
        # Raw prices should be excluded from X
        for dropped in ["Open", "High", "Low", "Close", "Volume"]:
            assert dropped not in X.columns

    def test_zero_leakage_future_mutation(self, sample_indicator_df):
        """
        CRITICAL TEST:
        Features at row t MUST NOT change when future rows (t+1, t+2, ...) are altered.
        """
        df_orig = sample_indicator_df.copy()
        X_orig, _ = build_feature_matrix(df_orig)

        # Select a target row in the middle
        t_idx = len(df_orig) // 2
        t_date = df_orig.index[t_idx]

        if t_date not in X_orig.index:
            t_date = X_orig.index[len(X_orig) // 2]
            t_idx = df_orig.index.get_loc(t_date)

        features_at_t_orig = X_orig.loc[t_date].copy()

        # Mutate future data (all rows after t)
        df_mutated = df_orig.copy()
        df_mutated.iloc[t_idx + 1:, df_mutated.columns.get_loc("Close")] *= 10.0
        df_mutated.iloc[t_idx + 1:, df_mutated.columns.get_loc("High")] *= 10.0
        df_mutated.iloc[t_idx + 1:, df_mutated.columns.get_loc("Low")] *= 10.0
        df_mutated.iloc[t_idx + 1:, df_mutated.columns.get_loc("Open")] *= 10.0

        # Also recalculate any indicators on the mutated dataframe to simulate realistic workflow
        from analysis.indicators import add_all_indicators
        df_mutated = add_all_indicators(df_mutated[["Open", "High", "Low", "Close", "Volume"]])

        X_mutated, _ = build_feature_matrix(df_mutated)
        features_at_t_mutated = X_mutated.loc[t_date]

        # Assert row t features are identical before and after future mutation
        pd.testing.assert_series_equal(
            features_at_t_orig,
            features_at_t_mutated,
            check_exact=False,
            rtol=1e-5,
        )

    def test_time_based_split_chronological(self, sample_indicator_df):
        X, y = build_feature_matrix(sample_indicator_df)
        X_train, X_test, y_train, y_test = time_based_split(X, y, test_ratio=0.20)

        # Sizes
        total_len = len(X)
        assert len(X_train) + len(X_test) == total_len
        assert len(y_train) + len(y_test) == total_len
        assert abs(len(X_test) - int(total_len * 0.20)) <= 1

        # Strictly chronological
        assert X_train.index.max() < X_test.index.min()
        assert y_train.index.max() < y_test.index.min()

        # No overlapping dates
        assert len(X_train.index.intersection(X_test.index)) == 0
