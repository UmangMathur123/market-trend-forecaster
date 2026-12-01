"""
tests/test_models.py
====================
Unit tests for forecasting models, evaluation metrics, and model comparison.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from models.features import build_feature_matrix, time_based_split
from models.forecast import (
    train_linear_regression,
    predict_lr,
    train_random_forest,
    predict_rf,
    _arima_grid_search,
    train_arima,
    predict_arima,
    forecast_arima_future,
    forecast_future_ml,
    train_all_models,
)
from models.evaluate import (
    mae,
    rmse,
    mape,
    directional_accuracy,
    evaluate_model,
    evaluate_all_models,
    pick_best_model,
)


class TestEvaluationMetrics:
    def test_metrics_hand_computed(self):
        y_true = np.array([100.0, 110.0, 120.0, 130.0])
        y_pred = np.array([102.0, 108.0, 125.0, 128.0])

        # MAE: (|2| + |2| + |5| + |2|) / 4 = 11 / 4 = 2.75
        assert np.isclose(mae(y_true, y_pred), 2.75)

        # RMSE: sqrt((4 + 4 + 25 + 4) / 4) = sqrt(37 / 4) = sqrt(9.25) ≈ 3.04138
        assert np.isclose(rmse(y_true, y_pred), np.sqrt(9.25))

        # MAPE: (2/100 + 2/110 + 5/120 + 2/130) / 4 * 100
        expected_mape = ((2 / 100 + 2 / 110 + 5 / 120 + 2 / 130) / 4) * 100
        assert np.isclose(mape(y_true, y_pred), expected_mape)

        # Directional accuracy:
        # actual diffs: [10, 10, 10] -> signs: [+1, +1, +1]
        # pred diffs: [6, 17, 3] -> signs: [+1, +1, +1]
        # 3 out of 3 matches = 100%
        assert np.isclose(directional_accuracy(y_true, y_pred), 100.0)

    def test_directional_accuracy_partial(self):
        y_true = np.array([10.0, 12.0, 11.0, 15.0])  # diffs: +2, -1, +4 -> signs: +1, -1, +1
        y_pred = np.array([10.0, 11.0, 13.0, 14.0])  # diffs: +1, +2, +1 -> signs: +1, +1, +1
        # matches: index 0 match (+), index 1 mismatch (- vs +), index 2 match (+) -> 2/3 = 66.67%
        assert np.isclose(directional_accuracy(y_true, y_pred), 200 / 3)

    def test_evaluate_all_models_and_picker(self):
        y_test = pd.Series([100.0, 105.0, 110.0, 115.0])
        model_results = {
            "Model_A": {"predictions": np.array([101.0, 104.0, 111.0, 114.0])},  # error = 1 each
            "Model_B": {"predictions": np.array([105.0, 110.0, 115.0, 120.0])},  # error = 5 each
            "Model_Failed": {"error": "Some failure"},
        }
        df_eval = evaluate_all_models(model_results, y_test)
        assert len(df_eval) == 3
        best = pick_best_model(df_eval, metric="RMSE")
        assert best == "Model_A"

        from models.evaluate import highlight_best
        styled = highlight_best(df_eval, metric="RMSE")
        assert styled is not None

    def test_model_descriptions(self):
        from models.forecast import get_model_descriptions
        descs = get_model_descriptions()
        assert "Linear Regression" in descs
        assert "Random Forest" in descs
        assert "ARIMA" in descs


class TestForecastModels:
    @pytest.fixture
    def prepared_data(self, sample_indicator_df):
        X, y = build_feature_matrix(sample_indicator_df)
        X_train, X_test, y_train, y_test = time_based_split(X, y, test_ratio=0.20)
        close_train = sample_indicator_df["Close"].loc[y_train.index]
        return X_train, X_test, y_train, y_test, close_train, sample_indicator_df

    def test_linear_regression(self, prepared_data):
        X_train, X_test, y_train, y_test, _, _ = prepared_data
        model = train_linear_regression(X_train, y_train)
        preds = predict_lr(model, X_test)
        assert len(preds) == len(X_test)
        assert np.isfinite(preds).all()

    def test_random_forest(self, prepared_data):
        X_train, X_test, y_train, y_test, _, _ = prepared_data
        model = train_random_forest(X_train, y_train, n_estimators=20, max_depth=5)
        preds = predict_rf(model, X_test)
        assert len(preds) == len(X_test)
        assert np.isfinite(preds).all()

    def test_arima_grid_and_predict(self, prepared_data):
        _, _, _, y_test, close_train, _ = prepared_data
        # Use short subseries for speedy test
        sub_series = close_train.iloc[-50:]
        order = _arima_grid_search(sub_series)
        assert len(order) == 3
        assert all(isinstance(x, int) for x in order)

        model = train_arima(sub_series, order=(1, 1, 0))
        preds = predict_arima(model, n_test=len(y_test), y_train=sub_series)
        assert len(preds) == len(y_test)
        assert np.isfinite(preds).all()

    def test_forecast_arima_future(self, prepared_data):
        _, _, _, _, close_train, _ = prepared_data
        sub_series = close_train.iloc[-40:]
        model = train_arima(sub_series, order=(1, 1, 0))
        horizon = 15
        fc_df = forecast_arima_future(model, horizon=horizon)
        assert len(fc_df) == horizon
        assert "Date" in fc_df.columns
        assert "Forecast" in fc_df.columns
        assert np.isfinite(fc_df["Forecast"]).all()
        # Dates are strictly in the future beyond sub_series
        assert fc_df["Date"].min() > sub_series.index.max()

    def test_forecast_future_ml_recursive(self, prepared_data):
        X_train, _, y_train, _, _, full_df = prepared_data
        model = train_linear_regression(X_train, y_train)
        horizon = 7
        fc_df = forecast_future_ml(model, full_df, horizon=horizon, feature_builder=build_feature_matrix)
        assert len(fc_df) == horizon
        assert "Date" in fc_df.columns
        assert "Forecast" in fc_df.columns
        assert np.isfinite(fc_df["Forecast"]).all()
        assert fc_df["Date"].min() > full_df.index.max()

    def test_train_all_models(self, prepared_data):
        X_train, X_test, y_train, y_test, close_train, _ = prepared_data
        results = train_all_models(X_train, X_test, y_train, y_test, close_train)
        assert "Linear Regression" in results
        assert "Random Forest" in results
        assert "ARIMA" in results
        assert "predictions" in results["Linear Regression"]
        assert "predictions" in results["Random Forest"]
