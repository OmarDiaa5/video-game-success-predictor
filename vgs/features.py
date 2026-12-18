"""Fitted transformers and the preprocessing ColumnTransformer."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler

from . import config as C


class PublisherSize(BaseEstimator, TransformerMixin):
    """Replace `publisher` with how many games that publisher has in the TRAINING data.

    Fitted on train only (no target used), so it is leak-free. Unknown publishers get 0.
    """

    def fit(self, X, y=None):
        self.counts_ = pd.Series(np.asarray(X).ravel()).value_counts().to_dict()
        return self

    def transform(self, X):
        vals = pd.Series(np.asarray(X).ravel())
        return np.log1p(vals.map(self.counts_).fillna(0).to_numpy()).reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array(["publisher_size"])


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def make_preprocessor(scaler: str | None = "standard", impute: str = "median",
                      indicator: bool = True, num_features=None, cat_features=None,
                      min_frequency: int = 20) -> ColumnTransformer:
    num = num_features or C.NUM_FEATURES
    cat = cat_features or C.CAT_FEATURES
    if impute == "knn":
        imputer = KNNImputer(n_neighbors=5, add_indicator=indicator)
    else:
        imputer = SimpleImputer(strategy=impute, add_indicator=indicator)
    num_steps = [("impute", imputer)]
    if scaler:
        num_steps.append(("scale", SCALERS[scaler]()))
    pub_steps = [("size", PublisherSize())] + ([("scale", SCALERS[scaler]())] if scaler else [])
    cat_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                 min_frequency=min_frequency, sparse_output=False)),
    ])
    transformers = [("num", Pipeline(num_steps), num),
                    ("bin", "passthrough", C.BIN_FEATURES),
                    ("cat", cat_pipe, cat)]
    if "publisher" in cat:
        transformers.insert(1, ("pub", Pipeline(pub_steps), ["publisher"]))
    return ColumnTransformer(transformers, verbose_feature_names_out=False)


class NativeCategories(BaseEstimator, TransformerMixin):
    """For tree models with built-in categorical splits (LightGBM): numbers pass through untouched
    (missing stays missing), categories become pandas categoricals with the levels seen in training.
    An unseen level becomes missing, so a new publisher never crashes the app."""

    def __init__(self, num_features=None, cat_features=None, as_str=False):
        self.num_features, self.cat_features, self.as_str = num_features, cat_features, as_str

    def fit(self, X, y=None):
        self.num_ = list(self.num_features or C.NUM_FEATURES) + list(C.BIN_FEATURES)
        self.cat_ = list(self.cat_features or C.CAT_FEATURES)
        self.levels_ = {c: sorted(X[c].fillna("Missing").astype(str).unique()) for c in self.cat_}
        return self

    def transform(self, X):
        out = X[self.num_].astype(float).copy()
        for c in self.cat_:
            vals = X[c].fillna("Missing").astype(str)
            # CatBoost wants plain strings (it handles unseen levels itself); LightGBM wants categoricals.
            out[c] = vals.to_numpy() if self.as_str else pd.Categorical(vals, categories=self.levels_[c])
        return out

    def get_feature_names_out(self, input_features=None):
        return np.array(self.num_ + self.cat_)


def make_native_pipeline(model, **kw) -> Pipeline:
    return Pipeline([("prep", NativeCategories(**kw)), ("model", model)])


def make_pipeline(model, pca: int | None = None, **prep_kwargs) -> Pipeline:
    steps = [("prep", make_preprocessor(**prep_kwargs))]
    if pca:
        steps.append(("pca", PCA(n_components=pca, random_state=C.SEED)))
    steps.append(("model", model))
    return Pipeline(steps)
