"""
models/evaluate.py
==================
Model evaluation metrics and best-model selection.

Metrics
-------
- **MAE**  (Mean Absolute Error)  — average magnitude of errors, easy to interpret.
- **RMSE** (Root Mean Squared Error) — penalises large errors more than MAE.
- **MAPE** (Mean Absolute Percentage Error) — scale-free; good for comparing
  across assets with different price levels.
- **Directional Accuracy** — % of days where the model correctly predicted
  whether the price would go *up* or *down*.  Critical for trading signals.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ──────────────────────────────────────────────────────────────
# 1.  Individual Metrics
# ──────────────────────────────────────────────────────────────

def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Error.

    ``MAE = (1/n) Σ |y_true - y_pred|``

    Lower is better.  Units are the same as the target (USD).
    """
    return float(mean_absolute_error(y_true, y_pred))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Root Mean Squared Error.

    ``RMSE = √( (1/n) Σ (y_true - y_pred)² )``

    Penalises big errors more than MAE.
    """
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Mean Absolute Percentage Error (%).

    ``MAPE = (100/n) Σ |y_true - y_pred| / |y_true|``

    Returns a percentage.  Useful for comparing across assets because
    it's scale-independent.

    Note: MAPE is undefined when y_true contains zeros.  We filter
    those out gracefully.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Avoid division by zero
    mask = y_true != 0
    if mask.sum() == 0:
        return float("nan")

    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def directional_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Percentage of days where the model predicted the correct *direction*
    of price movement (up or down compared to the previous actual value).

    This is arguably more important than error magnitude for trading:
    even if the model's price estimate is off, if it correctly predicts
    "price will go up", a trader can still profit.

    Returns
    -------
    float
        Percentage (0–100).
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    if len(y_true) < 2:
        return float("nan")

    # Direction: compare each point to the previous *actual* value
    actual_direction = np.sign(np.diff(y_true))
    pred_direction = np.sign(np.diff(y_pred))

    # Percentage of matching signs
    matches = (actual_direction == pred_direction).sum()
    return float(matches / len(actual_direction) * 100)


# ──────────────────────────────────────────────────────────────
# 2.  Evaluate All Models
# ──────────────────────────────────────────────────────────────

def evaluate_model(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "",
) -> dict[str, float]:
    """
    Compute all four metrics for one model.

    Parameters
    ----------
    y_true : array-like
        Actual test values.
    y_pred : array-like
        Model predictions (same length as y_true).
    model_name : str
        Label for display (optional).

    Returns
    -------
    dict
        ``{"Model": ..., "MAE": ..., "RMSE": ..., "MAPE": ..., "Dir_Accuracy": ...}``
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    # Align lengths (ARIMA sometimes produces slightly different lengths)
    min_len = min(len(y_true), len(y_pred))
    y_true = y_true[:min_len]
    y_pred = y_pred[:min_len]

    return {
        "Model": model_name,
        "MAE": round(mae(y_true, y_pred), 4),
        "RMSE": round(rmse(y_true, y_pred), 4),
        "MAPE (%)": round(mape(y_true, y_pred), 2),
        "Dir. Accuracy (%)": round(directional_accuracy(y_true, y_pred), 2),
    }


def evaluate_all_models(
    model_results: dict[str, dict[str, Any]],
    y_test: np.ndarray | pd.Series,
) -> pd.DataFrame:
    """
    Evaluate every trained model and return a comparison table.

    Parameters
    ----------
    model_results : dict
        Output of ``forecast.train_all_models()``.
        Each value has either ``"predictions"`` (array) or ``"error"`` (str).
    y_test : array-like
        Actual test-set values.

    Returns
    -------
    pd.DataFrame
        One row per model, columns: Model, MAE, RMSE, MAPE, Dir. Accuracy.
    """
    y_test_arr = np.asarray(y_test, dtype=float)
    rows: list[dict[str, Any]] = []

    for name, info in model_results.items():
        if "error" in info:
            rows.append({
                "Model": name,
                "MAE": float("nan"),
                "RMSE": float("nan"),
                "MAPE (%)": float("nan"),
                "Dir. Accuracy (%)": float("nan"),
                "Error": info["error"],
            })
        else:
            preds = np.asarray(info["predictions"], dtype=float)
            metrics = evaluate_model(y_test_arr, preds, model_name=name)
            rows.append(metrics)

    return pd.DataFrame(rows)


# ──────────────────────────────────────────────────────────────
# 3.  Best Model Picker
# ──────────────────────────────────────────────────────────────

def pick_best_model(
    eval_df: pd.DataFrame,
    metric: str = "RMSE",
) -> str:
    """
    Select the model with the lowest value of the given metric.

    Parameters
    ----------
    eval_df : pd.DataFrame
        Output of ``evaluate_all_models()``.
    metric : str
        Column name to minimise (default ``"RMSE"``).

    Returns
    -------
    str
        Name of the best model.
    """
    valid = eval_df.dropna(subset=[metric])
    if valid.empty:
        return eval_df["Model"].iloc[0] if len(eval_df) > 0 else "Linear Regression"
    best_idx = valid[metric].idxmin()
    return str(valid.loc[best_idx, "Model"])


def highlight_best(eval_df: pd.DataFrame, metric: str = "RMSE") -> pd.io.formats.style.Styler:
    """
    Return a styled DataFrame that highlights the best model row in green.

    Useful for direct display in Streamlit via ``st.dataframe()``.
    """
    best_name = pick_best_model(eval_df, metric)

    def _highlight(row: pd.Series) -> list[str]:
        if row["Model"] == best_name:
            return ["background-color: #00C853; color: #000"] * len(row)
        return [""] * len(row)

    return eval_df.style.apply(_highlight, axis=1).format(precision=4)
