"""
models/forecast.py
==================
Trains and runs forecasting models for time-series price prediction.

Models implemented
------------------
1. **Linear Regression** — simple baseline; fast to train.
2. **Random Forest**     — captures non-linear patterns; robust.
3. **ARIMA**             — classic time-series model; AIC-based order selection.
4. **Prophet** (optional)— Facebook's additive model; wrapped in try/except.

Each model exposes a consistent interface:
    ``train(X_train, y_train) -> model``
    ``predict(model, X_test)  -> np.ndarray``
    ``forecast_future(model, last_row, horizon) -> pd.DataFrame``

IMPORTANT: ARIMA and Prophet work directly on the Close price series,
not on the feature matrix.  LR and RF use the feature matrix from
``features.py``.
"""

from __future__ import annotations

import warnings
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import (
    RANDOM_STATE,
    RF_N_ESTIMATORS,
    RF_MAX_DEPTH,
    ARIMA_P_RANGE,
    ARIMA_D_RANGE,
    ARIMA_Q_RANGE,
)

# Optional imports — the app must work without them
try:
    from statsmodels.tsa.arima.model import ARIMA  # type: ignore
    _HAS_ARIMA = True
except ImportError:
    _HAS_ARIMA = False

try:
    from prophet import Prophet  # type: ignore
    _HAS_PROPHET = True
except ImportError:
    _HAS_PROPHET = False


# ──────────────────────────────────────────────────────────────
# 1.  LINEAR REGRESSION
# ──────────────────────────────────────────────────────────────

def train_linear_regression(
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> LinearRegression:
    """
    Fit a simple linear regression model.

    Why use it?
    - Dead-simple baseline.
    - If LR is already decent, the data has strong linear trend.
    - Runs in milliseconds.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model


def predict_lr(model: LinearRegression, X: pd.DataFrame) -> np.ndarray:
    """Generate predictions from a fitted LinearRegression."""
    return model.predict(X)


# ──────────────────────────────────────────────────────────────
# 2.  RANDOM FOREST
# ──────────────────────────────────────────────────────────────

def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_estimators: int = RF_N_ESTIMATORS,
    max_depth: int = RF_MAX_DEPTH,
) -> RandomForestRegressor:
    """
    Fit a Random Forest regressor.

    Why use it?
    - Handles non-linear relationships.
    - Feature importance for free (helps explainability).
    - Less sensitive to feature scaling.
    """
    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model


def predict_rf(model: RandomForestRegressor, X: pd.DataFrame) -> np.ndarray:
    """Generate predictions from a fitted RandomForest."""
    return model.predict(X)


# ──────────────────────────────────────────────────────────────
# 3.  ARIMA  (Auto-select order via AIC grid search)
# ──────────────────────────────────────────────────────────────

def _arima_grid_search(
    series: pd.Series,
) -> tuple[int, int, int]:
    """
    Find the (p, d, q) order that minimises AIC.

    Uses a reduced grid for speed:
      p ∈ [0, 3], d ∈ [0, 1], q ∈ [0, 3]

    Returns
    -------
    (p, d, q) : tuple[int, int, int]
    """
    best_aic = np.inf
    best_order = (1, 1, 1)  # safe default

    for p in ARIMA_P_RANGE:
        for d in ARIMA_D_RANGE:
            for q in ARIMA_Q_RANGE:
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        model = ARIMA(series, order=(p, d, q))
                        result = model.fit()
                        if result.aic < best_aic:
                            best_aic = result.aic
                            best_order = (p, d, q)
                except Exception:
                    continue

    return best_order


def train_arima(
    y_train: pd.Series,
    order: tuple[int, int, int] | None = None,
) -> Any:
    """
    Fit an ARIMA model on the Close price series.

    If ``order`` is None, an AIC-based grid search picks the best (p,d,q).

    Why use ARIMA?
    - Purpose-built for time-series with trends and autocorrelation.
    - Interpretable parameters (AR, differencing, MA).
    - Standard in econometrics.
    """
    if not _HAS_ARIMA:
        raise ImportError("statsmodels is required for ARIMA.")

    if order is None:
        order = _arima_grid_search(y_train)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(y_train, order=order)
        result = model.fit()

    # Stash order for display
    result._fitted_order = order  # type: ignore[attr-defined]
    return result


def predict_arima(
    fitted_model: Any,
    n_test: int,
    y_train: pd.Series,
) -> np.ndarray:
    """
    Generate in-sample aligned predictions for the test period.

    Uses ``forecast(steps=n_test)`` from the end of training data.
    """
    preds = fitted_model.forecast(steps=n_test)
    return np.array(preds)


def forecast_arima_future(
    fitted_model: Any,
    horizon: int,
) -> pd.DataFrame:
    """
    Forecast *horizon* days into the future beyond the training data.

    Returns DataFrame with columns: ``Date``, ``Forecast``.
    Confidence intervals are included if available.
    """
    forecast_result = fitted_model.get_forecast(steps=horizon)
    mean_forecast = forecast_result.predicted_mean
    conf_int = forecast_result.conf_int(alpha=0.05)

    # Build future dates (business days)
    if hasattr(fitted_model.model, "data") and getattr(fitted_model.model.data, "row_labels", None) is not None:
        last_date = pd.Timestamp(fitted_model.model.data.row_labels[-1])
    elif hasattr(fitted_model.model.endog, "index"):
        last_date = fitted_model.model.endog.index[-1]
    else:
        last_date = pd.Timestamp.now()
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)

    df = pd.DataFrame({
        "Date": future_dates[:len(mean_forecast)],
        "Forecast": mean_forecast.values,
    })

    if conf_int is not None and len(conf_int) > 0:
        ci_cols = conf_int.columns.tolist()
        df["Lower_CI"] = conf_int.iloc[:, 0].values
        df["Upper_CI"] = conf_int.iloc[:, 1].values

    return df


# ──────────────────────────────────────────────────────────────
# 4.  PROPHET  (optional — wrapped in try/except)
# ──────────────────────────────────────────────────────────────

def train_prophet(y_train: pd.Series) -> Any:
    """
    Fit a Prophet model.

    Prophet expects a DataFrame with columns ``ds`` (date) and ``y`` (value).

    Why Prophet?
    - Handles seasonality and holidays automatically.
    - Produces intuitive uncertainty intervals.
    - Works well with missing data.
    """
    if not _HAS_PROPHET:
        raise ImportError(
            "Prophet is not installed. Install with: pip install prophet"
        )

    prophet_df = pd.DataFrame({
        "ds": y_train.index,
        "y": y_train.values,
    })

    model = Prophet(
        daily_seasonality=False,
        weekly_seasonality=True,
        yearly_seasonality=True,
        changepoint_prior_scale=0.05,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(prophet_df)
    return model


def predict_prophet(model: Any, dates: pd.DatetimeIndex) -> np.ndarray:
    """Predict for specific dates using a fitted Prophet model."""
    future = pd.DataFrame({"ds": dates})
    forecast = model.predict(future)
    return forecast["yhat"].values


def forecast_prophet_future(
    model: Any,
    horizon: int,
    last_date: pd.Timestamp,
) -> pd.DataFrame:
    """
    Forecast *horizon* business days into the future.

    Returns DataFrame with ``Date``, ``Forecast``, ``Lower_CI``, ``Upper_CI``.
    """
    future_dates = pd.bdate_range(
        start=last_date + pd.Timedelta(days=1), periods=horizon
    )
    future_df = pd.DataFrame({"ds": future_dates})
    forecast = model.predict(future_df)

    return pd.DataFrame({
        "Date": future_dates,
        "Forecast": forecast["yhat"].values,
        "Lower_CI": forecast["yhat_lower"].values,
        "Upper_CI": forecast["yhat_upper"].values,
    })


# ──────────────────────────────────────────────────────────────
# 5.  FUTURE FORECAST for LR / RF  (recursive multi-step)
# ──────────────────────────────────────────────────────────────

def forecast_future_ml(
    model: Any,
    df_full: pd.DataFrame,
    horizon: int,
    feature_builder,
) -> pd.DataFrame:
    """
    Recursive multi-step forecast for sklearn-based models.

    At each step:
      1. Use the latest available data to build features for *one* row.
      2. Predict the next day's Close.
      3. Append that prediction to the data and repeat.

    Parameters
    ----------
    model : fitted sklearn model
        Must have a ``.predict()`` method.
    df_full : pd.DataFrame
        The full cleaned+indicator DataFrame (train + test).
    horizon : int
        Number of business days to forecast.
    feature_builder : callable
        ``build_feature_matrix`` from ``models.features``.

    Returns
    -------
    pd.DataFrame
        Columns: ``Date``, ``Forecast``.
    """
    # Work with a copy so we don't mutate the original
    working_df = df_full.copy()
    predictions: list[dict] = []

    last_date = working_df.index[-1]

    for i in range(horizon):
        # Next business day
        next_date = last_date + pd.tseries.offsets.BDay(1)

        # Build features from the working data
        X_all, _ = feature_builder(working_df)

        if X_all.empty:
            break

        # Take the last row of features (represents "today") to predict "tomorrow"
        last_features = X_all.iloc[[-1]]

        pred = model.predict(last_features)[0]
        predictions.append({"Date": next_date, "Forecast": float(pred)})

        # Append predicted row to working_df for the next iteration
        new_row = pd.DataFrame(
            {
                "Open": [pred],
                "High": [pred * 1.005],
                "Low": [pred * 0.995],
                "Close": [pred],
                "Volume": [0],
            },
            index=[next_date],
        )
        # Carry forward indicator columns if they exist
        for col in working_df.columns:
            if col not in new_row.columns:
                new_row[col] = working_df[col].iloc[-1]

        working_df = pd.concat([working_df, new_row])
        last_date = next_date

    return pd.DataFrame(predictions)


# ──────────────────────────────────────────────────────────────
# 6.  UNIFIED TRAINING INTERFACE
# ──────────────────────────────────────────────────────────────

AVAILABLE_MODELS: list[str] = ["Linear Regression", "Random Forest", "ARIMA"]
if _HAS_PROPHET:
    AVAILABLE_MODELS.append("Prophet")


def get_model_descriptions() -> dict[str, str]:
    """Short plain-English description of each model (shown in the UI)."""
    desc = {
        "Linear Regression": (
            "📏 **Linear Regression** fits a straight-line relationship between "
            "features and price. It's the simplest baseline — fast to train and "
            "easy to interpret, but it assumes the relationship is linear."
        ),
        "Random Forest": (
            "🌲 **Random Forest** builds many decision trees and averages their "
            "predictions. It captures non-linear patterns and is robust to outliers. "
            "Feature importance scores reveal which inputs matter most."
        ),
        "ARIMA": (
            "📈 **ARIMA** (Auto-Regressive Integrated Moving Average) is a classic "
            "time-series model. It uses past values (AR), differencing to remove "
            "trends (I), and past errors (MA). The order (p,d,q) is chosen by "
            "minimising the AIC criterion."
        ),
        "Prophet": (
            "🔮 **Prophet** (by Meta) is an additive model that decomposes the "
            "series into trend, weekly seasonality and yearly seasonality. It "
            "handles missing data well and produces intuitive confidence intervals."
        ),
    }
    return desc


from models.persistence import load_model, save_model


def train_all_models(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    close_series_train: pd.Series,
    asset: str = "Asset",
    use_saved: bool = False,
    save_on_train: bool = True,
) -> dict[str, dict[str, Any]]:
    """
    Train every available model (or load saved models) and return predictions on the test set.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
        Feature matrices (for LR, RF).
    y_train, y_test : pd.Series
        Target values.
    close_series_train : pd.Series
        Raw Close prices for ARIMA / Prophet (DatetimeIndex).
    asset : str
        Asset name for model persistence ("Gold", "Silver", "USD/INR").
    use_saved : bool
        Whether to attempt loading valid saved models from disk.
    save_on_train : bool
        Whether to persist newly trained models to disk.

    Returns
    -------
    dict[str, dict]
        ``{ "Linear Regression": {"model": <obj>, "predictions": np.ndarray}, … }``
    """
    results: dict[str, dict[str, Any]] = {}
    train_dates = (
        str(y_train.index[0].date()) if len(y_train) else "",
        str(y_train.index[-1].date()) if len(y_train) else "",
    )

    # --- Linear Regression ---
    try:
        loaded = load_model(asset, "Linear Regression") if use_saved else None
        if loaded is not None:
            lr_model, meta = loaded
            lr_preds = predict_lr(lr_model, X_test)
            results["Linear Regression"] = {
                "model": lr_model,
                "predictions": lr_preds,
                "is_saved": True,
                "meta": meta,
            }
        else:
            lr_model = train_linear_regression(X_train, y_train)
            lr_preds = predict_lr(lr_model, X_test)
            if save_on_train:
                save_model(
                    lr_model, asset, "Linear Regression",
                    train_dates=train_dates, feature_cols=list(X_train.columns),
                )
            results["Linear Regression"] = {
                "model": lr_model,
                "predictions": lr_preds,
                "is_saved": False,
            }
    except Exception as e:
        results["Linear Regression"] = {"error": str(e)}

    # --- Random Forest ---
    try:
        loaded = load_model(asset, "Random Forest") if use_saved else None
        if loaded is not None:
            rf_model, meta = loaded
            rf_preds = predict_rf(rf_model, X_test)
            results["Random Forest"] = {
                "model": rf_model,
                "predictions": rf_preds,
                "is_saved": True,
                "meta": meta,
            }
        else:
            rf_model = train_random_forest(X_train, y_train)
            rf_preds = predict_rf(rf_model, X_test)
            if save_on_train:
                save_model(
                    rf_model, asset, "Random Forest",
                    train_dates=train_dates, feature_cols=list(X_train.columns),
                )
            results["Random Forest"] = {
                "model": rf_model,
                "predictions": rf_preds,
                "is_saved": False,
            }
    except Exception as e:
        results["Random Forest"] = {"error": str(e)}

    # --- ARIMA ---
    if _HAS_ARIMA:
        try:
            loaded = load_model(asset, "ARIMA") if use_saved else None
            if loaded is not None:
                arima_model, meta = loaded
                arima_preds = predict_arima(arima_model, len(y_test), close_series_train)
                results["ARIMA"] = {
                    "model": arima_model,
                    "predictions": arima_preds,
                    "is_saved": True,
                    "meta": meta,
                }
            else:
                arima_model = train_arima(close_series_train)
                arima_preds = predict_arima(arima_model, len(y_test), close_series_train)
                if save_on_train:
                    save_model(
                        arima_model, asset, "ARIMA",
                        train_dates=train_dates,
                    )
                results["ARIMA"] = {
                    "model": arima_model,
                    "predictions": arima_preds,
                    "is_saved": False,
                }
        except Exception as e:
            results["ARIMA"] = {"error": str(e)}

    # --- Prophet (optional) ---
    if _HAS_PROPHET:
        try:
            loaded = load_model(asset, "Prophet") if use_saved else None
            if loaded is not None:
                prophet_model, meta = loaded
                prophet_preds = predict_prophet(prophet_model, y_test.index)
                results["Prophet"] = {
                    "model": prophet_model,
                    "predictions": prophet_preds,
                    "is_saved": True,
                    "meta": meta,
                }
            else:
                prophet_model = train_prophet(close_series_train)
                prophet_preds = predict_prophet(prophet_model, y_test.index)
                if save_on_train:
                    save_model(prophet_model, asset, "Prophet", train_dates=train_dates)
                results["Prophet"] = {
                    "model": prophet_model,
                    "predictions": prophet_preds,
                    "is_saved": False,
                }
        except Exception as e:
            results["Prophet"] = {"error": str(e)}

    return results
