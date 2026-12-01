"""
models/persistence.py
=====================
Persistence layer for forecasting models using joblib and JSON metadata.

Naming convention:
    {asset}_{model}_{YYYYMMDD}.joblib
    {asset}_{model}_{YYYYMMDD}.json

Features:
- Safe save/load with version and column metadata.
- Staleness checking (auto-retrain if older than N days).
- Corrupt / mismatched file resilience (logs warning, falls back cleanly).
- Compatible with scikit-learn, statsmodels ARIMA, and optional Prophet.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import pathlib
import sys
from typing import Any, Optional

import joblib
import numpy as np
import pandas as pd
import sklearn

# ── project imports ──────────────────────────────────────────
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import MODELS_DIR, MODEL_MAX_AGE_DAYS

logger = logging.getLogger(__name__)


def _sanitize_name(name: str) -> str:
    """Sanitize asset or model name for use in filenames."""
    return name.lower().replace("/", "_").replace(" ", "_").strip()


def _get_library_versions() -> dict[str, str]:
    """Capture runtime library versions for reproducibility tracking."""
    versions = {
        "scikit_learn": getattr(sklearn, "__version__", "unknown"),
        "pandas": getattr(pd, "__version__", "unknown"),
        "numpy": getattr(np, "__version__", "unknown"),
        "joblib": getattr(joblib, "__version__", "unknown"),
    }
    try:
        import statsmodels
        versions["statsmodels"] = getattr(statsmodels, "__version__", "unknown")
    except ImportError:
        pass
    try:
        import prophet
        versions["prophet"] = getattr(prophet, "__version__", "unknown")
    except ImportError:
        pass
    return versions


def save_model(
    model: Any,
    asset: str,
    model_name: str,
    train_dates: tuple[str, str] = ("", ""),
    metrics: Optional[dict[str, float]] = None,
    feature_cols: Optional[list[str]] = None,
    target_dir: Optional[pathlib.Path] = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    """
    Save a trained model to disk along with JSON metadata.

    Parameters
    ----------
    model : Any
        Trained model instance (scikit-learn, statsmodels result, or Prophet).
    asset : str
        Asset name, e.g. "Gold", "Silver", "USD/INR".
    model_name : str
        Model name, e.g. "Linear Regression", "Random Forest", "ARIMA".
    train_dates : tuple[str, str]
        (start_date_str, end_date_str) of the training sample.
    metrics : dict[str, float], optional
        Test set evaluation metrics (MAE, RMSE, etc.).
    feature_cols : list[str], optional
        List of feature column names used for training.
    target_dir : pathlib.Path, optional
        Target directory (defaults to config.MODELS_DIR).

    Returns
    -------
    (model_path, meta_path) : tuple[pathlib.Path, pathlib.Path]
    """
    out_dir = target_dir or MODELS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    today_str = dt.datetime.now().strftime("%Y%m%d")
    clean_asset = _sanitize_name(asset)
    clean_model = _sanitize_name(model_name)
    base_name = f"{clean_asset}_{clean_model}_{today_str}"

    model_path = out_dir / f"{base_name}.joblib"
    meta_path = out_dir / f"{base_name}.json"

    # 1. Save model binary
    joblib.dump(model, model_path)

    # 2. Save metadata JSON
    metadata = {
        "asset": asset,
        "model_name": model_name,
        "created_at": dt.datetime.now().isoformat(),
        "date_str": today_str,
        "train_start": str(train_dates[0]),
        "train_end": str(train_dates[1]),
        "metrics": metrics or {},
        "feature_cols": feature_cols or [],
        "versions": _get_library_versions(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Saved model %s for %s to %s", model_name, asset, model_path)
    return model_path, meta_path


def list_saved_models(
    asset: Optional[str] = None,
    model_name: Optional[str] = None,
    target_dir: Optional[pathlib.Path] = None,
) -> list[dict[str, Any]]:
    """
    List all available saved models and their metadata.

    Returns
    -------
    list[dict]
        List of records with keys: asset, model_name, created_at,
        age_days, is_stale, model_path, meta_path, metadata.
    """
    search_dir = target_dir or MODELS_DIR
    if not search_dir.exists():
        return []

    records = []
    clean_asset = _sanitize_name(asset) if asset else None
    clean_model = _sanitize_name(model_name) if model_name else None

    for meta_file in search_dir.glob("*.json"):
        try:
            with open(meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)

            f_asset = _sanitize_name(meta.get("asset", ""))
            f_model = _sanitize_name(meta.get("model_name", ""))

            if clean_asset and f_asset != clean_asset:
                continue
            if clean_model and f_model != clean_model:
                continue

            model_file = meta_file.with_suffix(".joblib")
            if not model_file.exists():
                continue

            created_dt = dt.datetime.fromisoformat(meta.get("created_at", dt.datetime.now().isoformat()))
            age_days = (dt.datetime.now() - created_dt).total_seconds() / 86400.0
            is_stale = age_days > MODEL_MAX_AGE_DAYS

            records.append({
                "asset": meta.get("asset", ""),
                "model_name": meta.get("model_name", ""),
                "created_at": created_dt,
                "age_days": round(age_days, 1),
                "is_stale": is_stale,
                "model_path": model_file,
                "meta_path": meta_file,
                "metadata": meta,
            })
        except Exception as exc:  # noqa: BLE001
            logger.warning("Error reading model metadata from %s: %s", meta_file, exc)
            continue

    # Sort newest first
    records.sort(key=lambda r: r["created_at"], reverse=True)
    return records


def model_exists(
    asset: str,
    model_name: str,
    max_age_days: int = MODEL_MAX_AGE_DAYS,
    target_dir: Optional[pathlib.Path] = None,
) -> bool:
    """
    Check if a fresh (non-stale) saved model exists for the asset.
    """
    records = list_saved_models(asset=asset, model_name=model_name, target_dir=target_dir)
    if not records:
        return False
    latest = records[0]
    return latest["age_days"] <= max_age_days


def load_model(
    asset: str,
    model_name: str,
    max_age_days: int = MODEL_MAX_AGE_DAYS,
    target_dir: Optional[pathlib.Path] = None,
) -> Optional[tuple[Any, dict[str, Any]]]:
    """
    Load the most recent saved model for an asset and model type.

    Returns None if:
    - No model found.
    - Model is older than max_age_days (stale).
    - Unpickling or metadata loading fails.

    Returns
    -------
    (model, metadata) : tuple[Any, dict] or None
    """
    records = list_saved_models(asset=asset, model_name=model_name, target_dir=target_dir)
    if not records:
        return None

    latest = records[0]
    if latest["age_days"] > max_age_days:
        logger.info(
            "Saved model for %s (%s) is %.1f days old (> %d days limit); requesting retrain.",
            asset, model_name, latest["age_days"], max_age_days,
        )
        return None

    try:
        model = joblib.load(latest["model_path"])
        return model, latest["metadata"]
    except Exception as exc:
        logger.warning(
            "Failed to load saved model from %s. Will retrain: %s",
            latest["model_path"], exc,
        )
        return None
