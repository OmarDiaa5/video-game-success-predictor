"""Model zoo and hyper-parameter grids for the three tasks.

Each entry is name -> (estimator, grid over `model__*`, preprocessing). Preprocessing is
"onehot" (scaled numbers + one-hot categories, the default), "native" (LightGBM's own
categorical splits) or "raw" (the estimator does its own preprocessing, e.g. the ensemble).
LightGBM, XGBoost and CatBoost settings come from `python -m vgs.tune` (Optuna, title-grouped
5-fold CV on the training split; see reports/tuning/best.json).
"""
import numpy as np
from catboost import CatBoostClassifier, CatBoostRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.ensemble import AdaBoostClassifier, AdaBoostRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from .config import CAT_FEATURES, SEED

LGB_KW = dict(random_state=SEED, verbose=-1, n_jobs=1, subsample_freq=1)

LGBM_CLF = dict(n_estimators=1484, learning_rate=0.0146, num_leaves=21, min_child_samples=42, subsample=0.819,
                colsample_bytree=0.748, reg_lambda=1.12, reg_alpha=0.041, cat_smooth=21.3,
                min_data_per_group=104, max_cat_threshold=39, is_unbalance=True)
LGBM_REG = dict(n_estimators=1474, learning_rate=0.0400, num_leaves=18, min_child_samples=22, subsample=0.930,
                colsample_bytree=0.504, reg_lambda=0.856, reg_alpha=3.60, cat_smooth=17.3,
                min_data_per_group=136, max_cat_threshold=8)
XGB_CLF = dict(n_estimators=307, learning_rate=0.0281, max_depth=9, min_child_weight=2.19, subsample=0.872,
               colsample_bytree=0.578, reg_lambda=0.0105, reg_alpha=0.0903)
XGB_REG = dict(n_estimators=1625, learning_rate=0.0182, max_depth=7, min_child_weight=5.27, subsample=0.964,
               colsample_bytree=0.565, reg_lambda=0.00376, reg_alpha=2.51)
CAT_CLF = dict(iterations=798, learning_rate=0.0834, depth=4, l2_leaf_reg=26.5, random_strength=2.60,
               bagging_temperature=0.425, auto_class_weights="Balanced")
CAT_REG = dict(iterations=473, learning_rate=0.173, depth=8, l2_leaf_reg=5.80, random_strength=0.184,
               bagging_temperature=0.312)
ENSEMBLE_THREADS = 2  # per member; training runs 4 CV folds in parallel (8 cores in total)


class _Average(BaseEstimator):
    """Plain average of three tuned boosted-tree models, each with the preprocessing it was tuned
    with: LightGBM (native categories), XGBoost (one-hot), CatBoost (native string categories)."""

    def __init__(self, members=None):
        self.members = members

    def _pipe(self, kind, est):
        from .features import make_native_pipeline, make_pipeline
        if kind == "onehot":
            return make_pipeline(clone(est), scaler=None)
        return make_native_pipeline(clone(est), as_str=(kind == "native_str"))

    def fit(self, X, y):
        # CatBoost takes its categorical columns at fit time (in the constructor they break cloning).
        self.pipes_ = [self._pipe(kind, est).fit(X, y, **({"model__cat_features": list(CAT_FEATURES)}
                                                          if kind == "native_str" else {}))
                       for kind, est in self.members]
        if hasattr(self, "_is_clf"):
            self.classes_ = np.unique(y)
        return self


class EnsembleRegressor(RegressorMixin, _Average):
    def predict(self, X):
        return np.mean([p.predict(X) for p in self.pipes_], axis=0)


class EnsembleClassifier(ClassifierMixin, _Average):
    _is_clf = True

    def predict_proba(self, X):
        return np.mean([p.predict_proba(X) for p in self.pipes_], axis=0)

    def predict(self, X):
        return self.classes_[(self.predict_proba(X)[:, 1] >= 0.5).astype(int)]


BLEND_BASES = ["lightgbm", "ensemble"]  # each gets a "<name>_blend" hit model


class HitBlend(ClassifierMixin, BaseEstimator):
    """Hit probability = (1 - weight) * classifier probability + weight * P(hit | predicted sales),
    where P(hit | sales) = sigmoid(coef * predicted log sales + intercept), fitted on OOF predictions.
    Built from already-fitted models by train.py (it is never refitted)."""

    def __init__(self, clf=None, reg=None, coef=1.0, intercept=0.0, weight=0.5):
        self.clf, self.reg, self.coef, self.intercept, self.weight = clf, reg, coef, intercept, weight
        self.classes_ = np.array([0, 1])

    def combine(self, p_clf, log_sales):
        p_reg = 1 / (1 + np.exp(-(self.coef * np.asarray(log_sales) + self.intercept)))
        return (1 - self.weight) * np.asarray(p_clf) + self.weight * p_reg

    def predict_proba(self, X):
        p = self.combine(self.clf.predict_proba(X)[:, 1], self.reg.predict(X))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _members(task):
    t = ENSEMBLE_THREADS
    if task == "reg":
        return [("native", LGBMRegressor(**LGBM_REG, **(LGB_KW | {"n_jobs": t}))),
                ("onehot", XGBRegressor(**XGB_REG, tree_method="hist", random_state=SEED, n_jobs=t)),
                ("native_str", CatBoostRegressor(**CAT_REG, random_seed=SEED, thread_count=t, verbose=False,
                                                 allow_writing_files=False))]
    return [("native", LGBMClassifier(**LGBM_CLF, **(LGB_KW | {"n_jobs": t}))),
            ("onehot", XGBClassifier(**XGB_CLF, tree_method="hist", random_state=SEED, n_jobs=t)),
            ("native_str", CatBoostClassifier(**CAT_CLF, random_seed=SEED, thread_count=t, verbose=False,
                                              allow_writing_files=False))]


def regressors():
    """name -> (estimator, grid over `model__*`, preprocessing)."""
    return {
        "linear_regression": (LinearRegression(), {}, "onehot"),
        "decision_tree": (DecisionTreeRegressor(random_state=SEED),
                          {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [5, 20, 50]}, "onehot"),
        "adaboost": (AdaBoostRegressor(DecisionTreeRegressor(max_depth=4), random_state=SEED),
                     {"model__n_estimators": [50, 100], "model__learning_rate": [0.05, 0.3]}, "onehot"),
        "lightgbm": (LGBMRegressor(**LGBM_REG, **LGB_KW), {}, "native"),
        "ensemble": (EnsembleRegressor(_members("reg")), {}, "raw"),
    }


def classifiers():
    return {
        "logistic_regression": (LogisticRegression(max_iter=3000, class_weight="balanced"),
                                {"model__C": [0.1, 1.0, 10.0]}, "onehot"),
        "decision_tree": (DecisionTreeClassifier(random_state=SEED, class_weight="balanced"),
                          {"model__max_depth": [4, 6, 8, 12], "model__min_samples_leaf": [5, 20, 50]}, "onehot"),
        "adaboost": (AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), random_state=SEED),
                     {"model__n_estimators": [100, 200], "model__learning_rate": [0.5, 1.0]}, "onehot"),
        "lightgbm": (LGBMClassifier(**LGBM_CLF, **LGB_KW), {}, "native"),
        "ensemble": (EnsembleClassifier(_members("clf")), {}, "raw"),
    }
