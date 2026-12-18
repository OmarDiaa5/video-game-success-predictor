"""Robustness check: refit the main models on games up to 2012 and test on 2013-2016.

This is how the model would really be used (only the past is known), so it is stricter than the
title-grouped split. Hit blends reuse the sales-to-probability map fitted in train.py.

Run after `python -m vgs.train`:  python -m vgs.time_check   -> metrics.json["time_split"]
"""
import json

import joblib
from sklearn.base import clone

from . import config as C
from .data import load_clean
from .features import make_native_pipeline, make_pipeline
from .models import HitBlend, classifiers, regressors
from .train import clf_metrics, reg_metrics
from sklearn.pipeline import Pipeline

LAST_TRAIN_YEAR = 2012
MODELS = ["linear_regression", "logistic_regression", "lightgbm", "ensemble"]


def pipe(model, prep):
    model = clone(model)
    return {"native": lambda: make_native_pipeline(model), "raw": lambda: Pipeline([("model", model)]),
            "onehot": lambda: make_pipeline(model, scaler="standard")}[prep]()


def main():
    df = load_clean()
    tr, te = df[df["year"] <= LAST_TRAIN_YEAR], df[df["year"] > LAST_TRAIN_YEAR]
    X_tr, X_te = tr[C.MODEL_FEATURES], te[C.MODEL_FEATURES]
    metrics = json.loads((C.MODELS_DIR / "metrics.json").read_text())
    out = {"train_years": f"<= {LAST_TRAIN_YEAR}", "test_years": f"{LAST_TRAIN_YEAR + 1}-{C.SNAPSHOT_YEAR}",
           "n_train": len(tr), "n_test": len(te), "regression": {}, "classification": {}}
    fitted = {}
    for name, (model, grid, prep) in regressors().items():
        if name not in MODELS:
            continue
        if grid:  # use the setting chosen in train.py
            model = clone(model).set_params(**metrics["regression"][name]["params"])
        p = pipe(model, prep).fit(X_tr, tr["log_sales"])
        fitted[("reg", name)] = p
        out["regression"][name] = reg_metrics(te["log_sales"], p.predict(X_te))
        print(f"[time reg] {name:20s} R2={out['regression'][name]['r2_log']:.3f}", flush=True)
    for name, (model, grid, prep) in classifiers().items():
        if name not in MODELS:
            continue
        if grid:
            model = clone(model).set_params(**{f"{k}": v for k, v in metrics["classification"][name]["params"].items()})
        p = pipe(model, prep).fit(X_tr, tr["is_hit"])
        fitted[("clf", name)] = p
        thr = metrics["classification"][name]["cv"]["threshold"]
        out["classification"][name] = clf_metrics(te["is_hit"], p.predict_proba(X_te)[:, 1], thr)
        print(f"[time clf] {name:20s} PR-AUC={out['classification'][name]['pr_auc']:.3f}", flush=True)
    for name in ["lightgbm", "ensemble"]:
        saved = joblib.load(C.MODELS_DIR / f"classification_{name}_blend.joblib")
        blend = HitBlend(fitted[("clf", name)], fitted[("reg", name)], saved.coef, saved.intercept, saved.weight)
        thr = metrics["classification"][f"{name}_blend"]["cv"]["threshold"]
        out["classification"][f"{name}_blend"] = clf_metrics(te["is_hit"], blend.predict_proba(X_te)[:, 1], thr)
        print(f"[time clf] {name + '_blend':20s} PR-AUC={out['classification'][name + '_blend']['pr_auc']:.3f}", flush=True)
    metrics["time_split"] = out
    (C.MODELS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float))


if __name__ == "__main__":
    main()
