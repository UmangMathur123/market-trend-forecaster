"""
tests/test_persistence.py
=========================
Unit tests for model persistence (saving, loading, staleness, corruption tolerance).
"""

from __future__ import annotations

import datetime as dt
import json
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.arima.model import ARIMA

from models.persistence import (
    save_model,
    load_model,
    list_saved_models,
    model_exists,
)


class TestModelPersistence:
    @pytest.fixture
    def mock_train_data(self):
        rng = np.random.default_rng(42)
        X = pd.DataFrame(rng.normal(size=(50, 4)), columns=["f1", "f2", "f3", "f4"])
        y = pd.Series(X["f1"] * 2.0 + X["f2"] * -1.5 + rng.normal(scale=0.1, size=50))
        return X, y

    def test_linear_regression_save_load_roundtrip(self, mock_train_data, tmp_path):
        X, y = mock_train_data
        lr = LinearRegression().fit(X, y)
        preds_orig = lr.predict(X)

        model_file, meta_file = save_model(
            model=lr,
            asset="Gold",
            model_name="Linear Regression",
            train_dates=("2025-01-01", "2025-06-01"),
            metrics={"RMSE": 0.12},
            feature_cols=list(X.columns),
            target_dir=tmp_path,
        )
        assert model_file.exists()
        assert meta_file.exists()

        loaded = load_model("Gold", "Linear Regression", target_dir=tmp_path)
        assert loaded is not None
        loaded_model, meta = loaded

        preds_loaded = loaded_model.predict(X)
        np.testing.assert_allclose(preds_orig, preds_loaded)
        assert meta["asset"] == "Gold"
        assert meta["model_name"] == "Linear Regression"
        assert meta["metrics"]["RMSE"] == 0.12

    def test_random_forest_roundtrip(self, mock_train_data, tmp_path):
        X, y = mock_train_data
        rf = RandomForestRegressor(n_estimators=10, random_state=42).fit(X, y)
        preds_orig = rf.predict(X)

        save_model(rf, "Silver", "Random Forest", target_dir=tmp_path)
        loaded = load_model("Silver", "Random Forest", target_dir=tmp_path)
        assert loaded is not None
        loaded_rf, _ = loaded
        np.testing.assert_allclose(preds_orig, loaded_rf.predict(X))

    def test_arima_roundtrip(self, tmp_path):
        series = pd.Series(np.linspace(100, 110, 30), index=pd.bdate_range("2025-01-01", periods=30))
        arima = ARIMA(series, order=(1, 1, 0)).fit()
        fc_orig = arima.forecast(steps=5)

        save_model(arima, "USD/INR", "ARIMA", target_dir=tmp_path)
        loaded = load_model("USD/INR", "ARIMA", target_dir=tmp_path)
        assert loaded is not None
        loaded_arima, _ = loaded
        fc_loaded = loaded_arima.forecast(steps=5)
        np.testing.assert_allclose(fc_orig, fc_loaded)

    def test_model_exists_and_list_saved(self, mock_train_data, tmp_path):
        X, y = mock_train_data
        lr = LinearRegression().fit(X, y)
        save_model(lr, "Gold", "Linear Regression", target_dir=tmp_path)

        assert model_exists("Gold", "Linear Regression", target_dir=tmp_path)
        assert not model_exists("Gold", "Random Forest", target_dir=tmp_path)
        assert not model_exists("Silver", "Linear Regression", target_dir=tmp_path)

        models = list_saved_models(target_dir=tmp_path)
        assert len(models) == 1
        assert models[0]["asset"] == "Gold"
        assert models[0]["age_days"] >= 0.0
        assert models[0]["is_stale"] is False

    def test_staleness_triggers_retrain(self, mock_train_data, tmp_path):
        X, y = mock_train_data
        lr = LinearRegression().fit(X, y)
        _, meta_file = save_model(lr, "Gold", "Linear Regression", target_dir=tmp_path)

        # Alter metadata creation date to 30 days ago
        with open(meta_file, "r") as f:
            meta = json.load(f)
        meta["created_at"] = (dt.datetime.now() - dt.timedelta(days=30)).isoformat()
        with open(meta_file, "w") as f:
            json.dump(meta, f)

        # Loading with max_age_days=7 should return None due to staleness
        loaded = load_model("Gold", "Linear Regression", max_age_days=7, target_dir=tmp_path)
        assert loaded is None

    def test_corrupt_files_do_not_crash(self, tmp_path):
        # Create a corrupt joblib file
        corrupt_joblib = tmp_path / "gold_linear_regression_20250101.joblib"
        corrupt_meta = tmp_path / "gold_linear_regression_20250101.json"

        corrupt_joblib.write_bytes(b"INVALID_PICKLE_BINARY_DATA")
        with open(corrupt_meta, "w") as f:
            json.dump({
                "asset": "Gold",
                "model_name": "Linear Regression",
                "created_at": dt.datetime.now().isoformat(),
            }, f)

        # Must gracefully return None without raising exception
        loaded = load_model("Gold", "Linear Regression", target_dir=tmp_path)
        assert loaded is None
