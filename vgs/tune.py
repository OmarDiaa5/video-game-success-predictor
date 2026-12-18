"""Wide hyper-parameter search (Optuna) for the boosted-tree models, on title-grouped 5-fold CV
of the TRAINING split only. The test set is never touched here.

Families: LightGBM on the one-hot matrix (the current setup), LightGBM with native categorical
splits, XGBoost on the one-hot matrix, CatBoost with native categoricals. Each trial is scored
on out-of-fold predictions: PR-AUC for the hit classifier, RMSE (log) for sales regression.

Run:  python -m vgs.tune                      (all families, both tasks)
      python -m vgs.tune lgbm_onehot --task clf
Outputs: reports/tuning/<family>_<task>.csv (every trial), best.json, oof_<family>_<task>.npy
"""
import argparse
import json
import time

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

from . import config as C
from .data import load_clean
from .features import make_preprocessor
from .train import TitleCV, split, title_groups

OUT = C.ROOT / "reports" / "tuning"
THREADS = 8  # this laptop crashes under full CPU load
BUDGET_MIN = {"lgbm_onehot": 20, "lgbm_native": 20, "xgb_onehot": 15, "catboost": 20}


class Data:
    """Fold matrices are built once and shared by every trial."""

    def __init__(self):
        df = load_clean()
        self.train, _ = split(df)
        titles = title_groups(df)
        X = self.train[C.MODEL_FEATURES]
        self.y = {"clf": self.train["is_hit"].to_numpy(), "reg": self.train["log_sales"].to_numpy()}
        self.folds = {"clf": list(TitleCV(titles, True).split(X, self.y["clf"])),
                      "reg": list(TitleCV(titles, False).split(X))}
        self._onehot = {}
        # Native categoricals: categories fixed from the whole training split (labels never used).
        nat = X.copy()
        for c in C.CAT_FEATURES:
            nat[c] = nat[c].fillna("Missing").astype(str)
        self.native_str = nat
        self.native_cat = nat.assign(**{c: nat[c].astype("category") for c in C.CAT_FEATURES})
        self.X = X

    def onehot(self, task):
        if task not in self._onehot:
            mats = []
            for a, b in self.folds[task]:
                prep = make_preprocessor(scaler=None).fit(self.X.iloc[a])
                mats.append((prep.transform(self.X.iloc[a]), prep.transform(self.X.iloc[b])))
            self._onehot[task] = mats
        return self._onehot[task]


def score(task, y, pred):
    return average_precision_score(y, pred) if task == "clf" else -root_mean_squared_error(y, pred)


# ------------------------------------------------------------------ model builders
def lgbm_params(t, task, native=False):
    from lightgbm import LGBMClassifier, LGBMRegressor
    p = dict(n_estimators=t.suggest_int("n_estimators", 100, 2000, log=True),
             learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True),
             num_leaves=t.suggest_int("num_leaves", 7, 255, log=True),
             min_child_samples=t.suggest_int("min_child_samples", 5, 150, log=True),
             subsample=t.suggest_float("subsample", 0.5, 1.0), subsample_freq=1,
             colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
             reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
             reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
             random_state=C.SEED, verbose=-1, n_jobs=THREADS)
    if native:
        p |= dict(cat_smooth=t.suggest_float("cat_smooth", 1, 100, log=True),
                  min_data_per_group=t.suggest_int("min_data_per_group", 10, 200, log=True),
                  max_cat_threshold=t.suggest_int("max_cat_threshold", 8, 64, log=True))
    if task == "clf":
        p["is_unbalance"] = t.suggest_categorical("is_unbalance", [True, False])
        return LGBMClassifier(**p)
    return LGBMRegressor(**p)


def xgb_model(t, task):
    from xgboost import XGBClassifier, XGBRegressor
    p = dict(n_estimators=t.suggest_int("n_estimators", 100, 2000, log=True),
             learning_rate=t.suggest_float("learning_rate", 0.005, 0.2, log=True),
             max_depth=t.suggest_int("max_depth", 3, 10),
             min_child_weight=t.suggest_float("min_child_weight", 0.5, 30, log=True),
             subsample=t.suggest_float("subsample", 0.5, 1.0),
             colsample_bytree=t.suggest_float("colsample_bytree", 0.2, 1.0),
             reg_lambda=t.suggest_float("reg_lambda", 1e-3, 30, log=True),
             reg_alpha=t.suggest_float("reg_alpha", 1e-3, 10, log=True),
             tree_method="hist", random_state=C.SEED, n_jobs=THREADS)
    if task == "clf":
        if t.suggest_categorical("balanced", [True, False]):
            p["scale_pos_weight"] = 7.0  # ~ negatives / positives
        return XGBClassifier(**p)
    return XGBRegressor(**p)


def catboost_model(t, task):
    from catboost import CatBoostClassifier, CatBoostRegressor
    p = dict(iterations=t.suggest_int("iterations", 200, 2000, log=True),
             learning_rate=t.suggest_float("learning_rate", 0.01, 0.2, log=True),
             depth=t.suggest_int("depth", 4, 9),
             l2_leaf_reg=t.suggest_float("l2_leaf_reg", 0.5, 30, log=True),
             random_strength=t.suggest_float("random_strength", 0.1, 5, log=True),
             bagging_temperature=t.suggest_float("bagging_temperature", 0, 2),
             cat_features=list(C.CAT_FEATURES), random_seed=C.SEED, thread_count=THREADS,
             verbose=False, allow_writing_files=False)
    if task == "clf":
        p["auto_class_weights"] = t.suggest_categorical("auto_class_weights", ["None", "Balanced"])
        if p["auto_class_weights"] == "None":
            del p["auto_class_weights"]
        return CatBoostClassifier(**p)
    return CatBoostRegressor(**p)


def oof_predict(D, family, task, model_fn):
    y, oof = D.y[task], np.zeros(len(D.y[task]))
    for k, (a, b) in enumerate(D.folds[task]):
        m = model_fn()
        if family in ("lgbm_onehot", "xgb_onehot"):
            Za, Zb = D.onehot(task)[k]
        elif family == "lgbm_native":
            Za, Zb = D.native_cat.iloc[a], D.native_cat.iloc[b]
        else:
            Za, Zb = D.native_str.iloc[a], D.native_str.iloc[b]
        m.fit(Za, y[a])
        oof[b] = m.predict_proba(Zb)[:, 1] if task == "clf" else m.predict(Zb)
    return oof


BUILDERS = {"lgbm_onehot": lambda t, task: lgbm_params(t, task),
            "lgbm_native": lambda t, task: lgbm_params(t, task, native=True),
            "xgb_onehot": xgb_model, "catboost": catboost_model}

# The current production setting, enqueued as trial 0 so every study starts from the baseline.
BASELINE = {"lgbm_onehot": {"clf": dict(n_estimators=600, learning_rate=0.08, num_leaves=15, min_child_samples=20,
                                         subsample=1.0, colsample_bytree=1.0, reg_lambda=1e-3, reg_alpha=1e-3,
                                         is_unbalance=True),
                             "reg": dict(n_estimators=600, learning_rate=0.08, num_leaves=31, min_child_samples=20,
                                         subsample=1.0, colsample_bytree=1.0, reg_lambda=1e-3, reg_alpha=1e-3)}}


def run(D, family, task, warm=None):
    best = {"score": -np.inf}
    rows = []

    def objective(t):
        nonlocal best
        t0 = time.time()
        oof = oof_predict(D, family, task, lambda: BUILDERS[family](t, task))
        s = score(task, D.y[task], oof)
        rows.append({"trial": t.number, "score": s, "seconds": round(time.time() - t0, 1), **t.params})
        pd.DataFrame(rows).to_csv(OUT / f"{family}_{task}.csv", index=False)
        if s > best["score"]:
            best = {"score": s, "params": t.params}
            np.save(OUT / f"oof_{family}_{task}.npy", oof)
        print(f"[{family}/{task}] trial {t.number:3d} score={s:.4f} best={best['score']:.4f} ({time.time() - t0:.0f}s)",
              flush=True)
        return s

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=C.SEED))
    if warm:  # previous best (e.g. before a feature change) goes first
        study.enqueue_trial(warm)
    elif family in BASELINE:
        study.enqueue_trial(BASELINE[family][task])
    study.optimize(objective, timeout=BUDGET_MIN[family] * 60, gc_after_trial=True)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("families", nargs="*", default=list(BUILDERS))
    ap.add_argument("--task", choices=["clf", "reg", "both"], default="both")
    ap.add_argument("--minutes", type=float, help="time budget per study (overrides BUDGET_MIN)")
    a = ap.parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OUT.mkdir(parents=True, exist_ok=True)
    D = Data()
    best_file = OUT / "best.json"
    results = json.loads(best_file.read_text()) if best_file.exists() else {}
    for task in (["clf", "reg"] if a.task == "both" else [a.task]):
        for fam in a.families:
            if a.minutes:
                BUDGET_MIN[fam] = a.minutes
            prev = results.get(f"{fam}/{task}", {}).get("params")
            results[f"{fam}/{task}"] = run(D, fam, task, warm=prev)
            best_file.write_text(json.dumps(results, indent=2, default=float))
    print(json.dumps({k: round(v["score"], 4) for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()
