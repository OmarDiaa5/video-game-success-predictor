"""SHAP explanations for any saved model (regression: log-sales units; classification: hit score)."""
import json

import numpy as np
import pandas as pd
import shap

from . import config as C
from .predict import load_model

TREE = {"lightgbm", "decision_tree"}
LINEAR = {"linear_regression", "logistic_regression"}
# The ensemble averages three boosted models; its explanation is that of its LightGBM member.
# A hit blend is explained by its LightGBM classifier.
SHAP_PROXY = {"ensemble": "lightgbm", "lightgbm_blend": "lightgbm", "ensemble_blend": "lightgbm"}
_cache: dict = {}


def _background(n=200) -> pd.DataFrame:
    df = pd.read_csv(C.PROCESSED_DIR / "games_clean.csv")
    return df[C.MODEL_FEATURES].sample(n, random_state=C.SEED)


def _score(task, pipe):
    return pipe[-1].predict if task == "regression" else (lambda Z: pipe[-1].predict_proba(Z)[:, 1])


def _explainer(task, name):
    key = (task, name)
    if key not in _cache:
        pipe = load_model(task, name)
        if name in TREE:
            _cache[key] = shap.TreeExplainer(pipe[-1])
        else:
            Zb = pipe[:-1].transform(_background())
            if name in LINEAR:
                _cache[key] = shap.LinearExplainer(pipe[-1], Zb)
            else:  # e.g. AdaBoost: model-agnostic, so use a small background to stay fast
                _cache[key] = shap.KernelExplainer(_score(task, pipe), shap.kmeans(Zb, 15))
    return _cache[key]


def shap_matrix(task: str, name: str, X: pd.DataFrame):
    """Return (SHAP values [n, features], transformed features, feature names)."""
    name = SHAP_PROXY.get(name, name)
    pipe = load_model(task, name)
    Z = pipe[:-1].transform(X[C.MODEL_FEATURES])
    exp = _explainer(task, name)
    vals = exp.shap_values(Z, nsamples=100) if isinstance(exp, shap.KernelExplainer) else exp.shap_values(Z)
    if isinstance(vals, list):
        vals = vals[-1]
    vals = np.asarray(vals)
    if vals.ndim == 3:
        vals = vals[:, :, -1]
    return vals, Z, list(pipe[0].get_feature_names_out())


def explain_row(task: str, name: str, X: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    """Top-k features by |SHAP| for the first row of X: feature, value, shap."""
    vals, Z, names = shap_matrix(task, name, X.iloc[[0]])
    first = Z.iloc[0].to_numpy(dtype=object) if hasattr(Z, "iloc") else Z[0]  # native-category models give a DataFrame
    df = pd.DataFrame({"feature": names, "value": first, "shap": vals[0]})
    return df.reindex(df["shap"].abs().sort_values(ascending=False).index).head(k).reset_index(drop=True)


def global_importance(task: str, name: str, n: int = 500) -> dict:
    """Mean |SHAP| per feature on a sample of rows; cached in models/."""
    name = SHAP_PROXY.get(name, name)
    path = C.MODELS_DIR / f"shap_global_{task}_{name}.json"
    if path.exists():
        return json.loads(path.read_text())
    n = 100 if name not in TREE | LINEAR else n
    vals, _, names = shap_matrix(task, name, _background(n))
    imp = dict(sorted(zip(names, np.abs(vals).mean(axis=0).round(5).tolist()), key=lambda kv: -kv[1]))
    path.write_text(json.dumps(imp, indent=2))
    return imp
