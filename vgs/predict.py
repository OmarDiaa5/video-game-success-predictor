"""Prediction service used by the Streamlit app and the FastAPI server.

`prepare_input` accepts messy user data: any column order or case, extra columns,
missing optional columns, text in numeric fields, unknown categories. It never crashes
on bad rows; it returns warnings and only rejects rows missing a required field.
"""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from . import config as C
from .data import clean, engineer
from .history import add_history


class InputError(ValueError):
    """Raised when the input cannot be used at all (e.g. no required columns)."""


@lru_cache
def load_metadata() -> dict:
    return json.loads((C.MODELS_DIR / "metadata.json").read_text())


@lru_cache
def load_metrics() -> dict:
    return json.loads((C.MODELS_DIR / "metrics.json").read_text())


@lru_cache
def load_history() -> dict:
    """Track-record tables saved by training (franchise, publisher, developer, platform)."""
    return joblib.load(C.MODELS_DIR / "history.joblib")


@lru_cache
def load_model(task: str, name: str):
    path = C.MODELS_DIR / f"{task}_{name}.joblib"
    if not path.exists():
        raise InputError(f"Unknown model '{name}' for task '{task}'.")
    return joblib.load(path)


def available_models(task: str) -> list[str]:
    return sorted(p.stem.removeprefix(f"{task}_") for p in C.MODELS_DIR.glob(f"{task}_*.joblib"))


def prepare_input(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (features_ready, original_rows_kept, warnings)."""
    if raw is None or len(raw) == 0:
        raise InputError("The input has no rows.")
    warnings = []
    df = clean(raw)
    extra = [c for c in df.columns if c not in C.INPUT_COLUMNS + C.POST_RELEASE
             + C.REGIONAL_SALES + ["global_sales"]]
    if extra:
        warnings.append(f"Ignored unknown columns: {', '.join(extra)}.")
    missing_required = [c for c in C.REQUIRED_INPUT if c not in df.columns]
    if missing_required:
        raise InputError(f"Missing required column(s): {', '.join(missing_required)}.")
    if any(c in df.columns for c in C.REGIONAL_SALES + C.POST_RELEASE):
        warnings.append("Sales and user-score columns are not used: they are only known after release.")

    bad = df[C.REQUIRED_INPUT].isna().any(axis=1)
    if bad.any():
        rows = ", ".join(str(i + 1) for i in np.flatnonzero(bad)[:10])
        warnings.append(f"Skipped {int(bad.sum())} row(s) with no platform or genre (rows {rows}).")
    df = df.loc[~bad].reset_index(drop=True)
    if df.empty:
        raise InputError("No usable rows: every row is missing platform or genre.")

    meta = load_metadata()
    for col in ["platform", "genre", "rating"]:
        unknown = sorted(set(df[col].dropna()) - set(meta["choices"][col])) if col in df else []
        if unknown:
            warnings.append(f"Unknown {col} value(s) {unknown} are treated as 'other'.")
    for col in ["critic_score", "critic_count", "year", "n_platforms", "release_month"]:
        if col in raw.columns.str.lower() and df.get(col) is not None and df[col].isna().any():
            warnings.append(f"Some '{col}' values were missing or not numbers; the model imputes them.")
    return add_history(engineer(df), load_history()), df, warnings


def predict(raw: pd.DataFrame, reg_model: str | None = None, clf_model: str | None = None,
            threshold: float | None = None) -> tuple[pd.DataFrame, list[str]]:
    meta = load_metadata()
    reg_model = reg_model or meta["best_model"]["regression"]
    clf_model = clf_model or meta["best_model"]["classification"]
    threshold = meta["thresholds"][clf_model] if threshold is None else float(threshold)

    X, kept, warnings = prepare_input(raw)
    log_pred = load_model("regression", reg_model).predict(X[C.MODEL_FEATURES])
    proba = load_model("classification", clf_model).predict_proba(X[C.MODEL_FEATURES])[:, 1]

    km = joblib.load(C.MODELS_DIR / "clustering_kmeans.joblib")
    names = load_metrics()["clustering"]["names"]
    clu_in = X.assign(log_sales=log_pred)[C.CLUSTER_FEATURES]  # predicted sales for unreleased games
    clusters = km.predict(clu_in)

    out = kept[[c for c in C.INPUT_COLUMNS if c in kept.columns]].copy()
    out["predicted_sales_millions"] = np.expm1(log_pred).clip(0).round(3)
    out["hit_probability"] = proba.round(4)
    out["predicted_hit"] = (proba >= threshold).astype(int)
    out["segment"] = [names[str(c)] for c in clusters]
    out["regression_model"], out["classification_model"], out["threshold"] = reg_model, clf_model, threshold
    return out, warnings
