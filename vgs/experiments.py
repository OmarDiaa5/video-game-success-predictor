"""Experiments E01-E09. Each one writes a CSV table and a PNG figure to reports/experiments/.

All supervised experiments use 5-fold CV on the TRAINING split only; the test split stays
untouched for the final model comparison in train.py.

Run:  python -m vgs.experiments            (all)
      python -m vgs.experiments E03 E08    (some)
"""
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier, LGBMRegressor  # noqa: E402
from sklearn.cluster import AgglomerativeClustering, KMeans  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.ensemble import AdaBoostClassifier  # noqa: E402
from sklearn.impute import SimpleImputer  # noqa: E402
from sklearn.linear_model import LinearRegression, LogisticRegression  # noqa: E402
from sklearn.metrics import (adjusted_rand_score, average_precision_score, calinski_harabasz_score,  # noqa: E402
                             davies_bouldin_score, f1_score, mean_absolute_error,
                             root_mean_squared_error, silhouette_score)
from sklearn.model_selection import GridSearchCV, cross_val_predict, cross_validate  # noqa: E402
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor  # noqa: E402

from . import config as C  # noqa: E402
from .data import load_clean  # noqa: E402
from .features import make_pipeline, make_preprocessor  # noqa: E402
from .train import TitleCV, split, title_groups  # noqa: E402

OUT = C.EXPERIMENTS_DIR
# Title-grouped folds (the same game on two platforms never lands in train and validation).
# Set in main() once the data is loaded.
SKF = KF = None
LGB = dict(random_state=C.SEED, verbose=-1, n_jobs=1)


def cv_clf(pipe, X, y):
    s = cross_validate(pipe, X, y, cv=SKF, scoring=["f1", "average_precision", "roc_auc"], n_jobs=5)
    return {"f1": s["test_f1"].mean(), "pr_auc": s["test_average_precision"].mean(),
            "roc_auc": s["test_roc_auc"].mean(), "fit_s": s["fit_time"].mean()}


def cv_reg(pipe, X, y):
    s = cross_validate(pipe, X, y, cv=KF, scoring=["neg_root_mean_squared_error", "r2"], n_jobs=5)
    return {"rmse_log": -s["test_neg_root_mean_squared_error"].mean(), "r2_log": s["test_r2"].mean()}


def save(name, table: pd.DataFrame, fig=None):
    table.to_csv(OUT / f"{name}.csv", index=False)
    if fig is not None:
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=130)
        plt.close(fig)
    print(f"\n== {name} ==\n{table.round(4).to_string(index=False)}", flush=True)


def logit():
    return LogisticRegression(max_iter=3000, class_weight="balanced")


# ---------------------------------------------------------------- E01 missing values
def e01(tr):
    rows = []
    X, yc, yr = tr[C.MODEL_FEATURES], tr["is_hit"], tr["log_sales"]
    full = tr.dropna(subset=["critic_score", "year"])
    rows.append({"strategy": "drop rows with missing critic_score/year", "rows_used": len(full),
                 **cv_clf(make_pipeline(logit()), full[C.MODEL_FEATURES], full["is_hit"]),
                 **cv_reg(make_pipeline(LinearRegression()), full[C.MODEL_FEATURES], full["log_sales"])})
    for label, kw in [("mean imputation", dict(impute="mean", indicator=False)),
                      ("median imputation", dict(impute="median", indicator=False)),
                      ("median + missing indicator", dict(impute="median", indicator=True)),
                      ("KNN imputation (k=5) + indicator", dict(impute="knn", indicator=True))]:
        rows.append({"strategy": label, "rows_used": len(tr),
                     **cv_clf(make_pipeline(logit(), **kw), X, yc),
                     **cv_reg(make_pipeline(LinearRegression(), **kw), X, yr)})
    t = pd.DataFrame(rows)
    miss = tr[["critic_score", "critic_count", "developer", "rating", "year", "publisher"]].isna().mean()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    miss.sort_values().plot.barh(ax=ax[0], color="#4C72B0", title="Share missing (train)")
    t.set_index("strategy")["pr_auc"].plot.barh(ax=ax[1], color="#55A868", title="Logistic PR-AUC (5-fold CV)")
    ax[1].set_xlim(t["pr_auc"].min() - 0.05, t["pr_auc"].max() + 0.02)
    save("E01_missing_values", t, fig)


# ---------------------------------------------------------------- E02 outliers
def e02(tr):
    y = tr["global_sales"]
    q1, q3 = y.quantile([0.25, 0.75])
    n_iqr = int((y > q3 + 1.5 * (q3 - q1)).sum())
    X = tr[C.MODEL_FEATURES]
    rows = []
    for model_name, model in [("Linear Regression", LinearRegression()),
                              ("Decision Tree (depth 8)", DecisionTreeRegressor(max_depth=8, random_state=C.SEED))]:
        for target in ["raw sales", "sales capped at 99th pct", "log1p(sales)"]:
            pred = np.zeros(len(tr))
            for a, b in KF.split(X):
                yt = y.iloc[a]
                if target == "log1p(sales)":
                    p = np.expm1(make_pipeline(model).fit(X.iloc[a], np.log1p(yt)).predict(X.iloc[b]))
                elif target.startswith("sales capped"):
                    p = make_pipeline(model).fit(X.iloc[a], yt.clip(upper=yt.quantile(0.99))).predict(X.iloc[b])
                else:
                    p = make_pipeline(model).fit(X.iloc[a], yt).predict(X.iloc[b])
                pred[b] = np.clip(p, 0, None)
            rows.append({"model": model_name, "target": target,
                         "mae_millions": mean_absolute_error(y, pred),
                         "rmse_millions": root_mean_squared_error(y, pred),
                         "median_abs_err": float(np.median(np.abs(y - pred)))})
    t = pd.DataFrame(rows)
    t["iqr_outliers_in_target"] = n_iqr
    fig, ax = plt.subplots(1, 3, figsize=(14, 4))
    ax[0].hist(y, bins=80, color="#C44E52"); ax[0].set_title(f"Global sales (skew {y.skew():.1f})")
    ax[1].hist(np.log1p(y), bins=80, color="#4C72B0"); ax[1].set_title(f"log1p(sales) (skew {np.log1p(y).skew():.1f})")
    t.pivot(index="target", columns="model", values="mae_millions").plot.bar(ax=ax[2], rot=15, title="CV MAE (millions)")
    save("E02_outliers", t, fig)


# ---------------------------------------------------------------- E03 scaling
def e03(tr):
    X, y = tr[C.MODEL_FEATURES], tr["is_hit"]
    Zc = tr[C.CLUSTER_FEATURES]
    rows = []
    for sc in [None, "standard", "minmax", "robust"]:
        t0 = time.time()
        lr = cv_clf(make_pipeline(logit(), scaler=sc), X, y)
        lr_s = time.time() - t0
        dt = cv_clf(make_pipeline(DecisionTreeClassifier(max_depth=8, class_weight="balanced",
                                                         random_state=C.SEED), scaler=sc), X, y)
        Z = SimpleImputer(strategy="median").fit_transform(Zc)
        if sc:
            Z = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}[sc]().fit_transform(Z)
        lab = KMeans(4, n_init=10, random_state=C.SEED).fit_predict(Z)
        # Silhouette measured in a common (standardized) space so the numbers are comparable.
        Zstd = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Zc))
        rows.append({"scaler": sc or "none", "logreg_pr_auc": lr["pr_auc"], "logreg_cv_seconds": lr_s,
                     "tree_pr_auc": dt["pr_auc"],
                     "kmeans_silhouette_std_space": silhouette_score(Zstd, lab, sample_size=4000,
                                                                     random_state=C.SEED),
                     "kmeans_cluster_sizes": "/".join(map(str, sorted(np.bincount(lab))))})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4))
    t.set_index("scaler")[["logreg_pr_auc", "tree_pr_auc", "kmeans_silhouette_std_space"]].plot.bar(ax=ax, rot=0)
    ax.set_title("Scaling: matters for Logistic/K-Means, not for trees")
    save("E03_scaling", t, fig)


# ---------------------------------------------------------------- E04 features
def e04(tr):
    base_num, base_cat = ["year", "critic_score", "critic_count"], ["platform", "genre", "rating", "publisher", "developer"]
    eng_num = C.BASE_NUM_FEATURES
    sets = {
        "raw columns only": (base_num, base_cat, []),
        "+ engineered features": (eng_num, C.CAT_FEATURES, C.BIN_FEATURES),
        "+ track-record history": (C.NUM_FEATURES, C.CAT_FEATURES, C.BIN_FEATURES),
        "+ user score/count (LEAKAGE: post-release)": (C.NUM_FEATURES + ["user_score", "user_count"], C.CAT_FEATURES, C.BIN_FEATURES),
    }
    rows = []
    for label, (num, cat, binf) in sets.items():
        old = C.BIN_FEATURES
        C.BIN_FEATURES = binf  # the preprocessor reads this list
        try:
            X = tr[num + cat + binf]
            kw = dict(num_features=num, cat_features=cat)
            rows.append({"feature_set": label, "n_inputs": len(num + cat + binf),
                         **{f"lgbm_{k}": v for k, v in cv_clf(make_pipeline(LGBMClassifier(**LGB, is_unbalance=True), **kw), X, tr["is_hit"]).items() if k != "fit_s"},
                         **{f"logreg_{k}": v for k, v in cv_clf(make_pipeline(logit(), **kw), X, tr["is_hit"]).items() if k != "fit_s"},
                         **{f"lgbm_{k}": v for k, v in cv_reg(make_pipeline(LGBMRegressor(**LGB), **kw), X, tr["log_sales"]).items()}})
        finally:
            C.BIN_FEATURES = old
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 4))
    t.set_index("feature_set")[["lgbm_pr_auc", "logreg_pr_auc", "lgbm_r2_log"]].plot.barh(ax=ax)
    ax.set_title("Feature sets (5-fold CV)")
    save("E04_features", t, fig)


# ---------------------------------------------------------------- E05 PCA
def e05(tr):
    X = tr[C.MODEL_FEATURES]
    prep = make_preprocessor().fit(X)
    n_total = prep.transform(X.head(5)).shape[1]
    evr = np.cumsum(PCA(random_state=C.SEED).fit(prep.transform(X)).explained_variance_ratio_)
    rows = []
    for n in [5, 10, 20, 40, 80, None]:
        rows.append({"components": n or f"all ({n_total})",
                     "explained_variance": float(evr[n - 1]) if n else 1.0,
                     **{f"logreg_{k}": v for k, v in cv_clf(make_pipeline(logit(), pca=n), X, tr["is_hit"]).items()},
                     **{f"linreg_{k}": v for k, v in cv_reg(make_pipeline(LinearRegression(), pca=n), X, tr["log_sales"]).items()}})
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(range(1, len(evr) + 1), evr); ax[0].axhline(0.9, ls="--", c="gray")
    ax[0].set(title="Cumulative explained variance", xlabel="components")
    ax[1].plot(t["components"].astype(str), t["logreg_pr_auc"], marker="o", label="LogReg PR-AUC")
    ax[1].plot(t["components"].astype(str), t["linreg_r2_log"], marker="o", label="LinReg R² (log)")
    ax[1].legend(); ax[1].set_title("Performance vs. PCA components")
    save("E05_pca", t, fig)


# ---------------------------------------------------------------- E06 tuning
def e06(tr):
    X, y = tr[C.MODEL_FEATURES], tr["is_hit"]
    cases = [
        ("Decision Tree", DecisionTreeClassifier(random_state=C.SEED, class_weight="balanced"),
         {"model__max_depth": [3, 5, 8, 12, None], "model__min_samples_leaf": [1, 10, 30, 60],
          "model__criterion": ["gini", "entropy"]}),
        ("LightGBM", LGBMClassifier(**LGB, is_unbalance=True),
         {"model__n_estimators": [200, 500], "model__learning_rate": [0.03, 0.1],
          "model__num_leaves": [15, 31, 63], "model__min_child_samples": [10, 40]}),
    ]
    rows, curves = [], {}
    for name, model, grid in cases:
        default = cv_clf(make_pipeline(model), X, y)
        gs = GridSearchCV(make_pipeline(model), grid, cv=SKF, scoring="average_precision", n_jobs=8).fit(X, y)
        rows.append({"model": name, "default_pr_auc": default["pr_auc"], "tuned_pr_auc": gs.best_score_,
                     "gain": gs.best_score_ - default["pr_auc"], "combinations": len(gs.cv_results_["params"]),
                     "best_params": {k.replace("model__", ""): v for k, v in gs.best_params_.items()}})
        if name == "Decision Tree":
            r = pd.DataFrame(gs.cv_results_)
            curves = r[r["param_model__criterion"] == "gini"].pivot_table(
                index="param_model__max_depth", columns="param_model__min_samples_leaf",
                values="mean_test_score", dropna=False)
    t = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(7, 4))
    im = ax.imshow(curves.values, cmap="viridis")
    ax.set_xticks(range(curves.shape[1]), curves.columns); ax.set_yticks(range(curves.shape[0]), [str(i) for i in curves.index])
    ax.set(xlabel="min_samples_leaf", ylabel="max_depth", title="Decision Tree grid: CV PR-AUC (gini)")
    fig.colorbar(im)
    save("E06_tuning", t, fig)


# ---------------------------------------------------------------- E07 tree vs AdaBoost
def e07(tr):
    X, y = tr[C.MODEL_FEATURES], tr["is_hit"]
    rows = []
    for d in [1, 2, 4, 6, 8, 12, 16, None]:
        s = cross_validate(make_pipeline(DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=C.SEED)),
                           X, y, cv=SKF, scoring="average_precision", return_train_score=True, n_jobs=5)
        rows.append({"model": "Decision Tree", "setting": f"max_depth={d}", "x": d or 30,
                     "train_pr_auc": s["train_score"].mean(), "cv_pr_auc": s["test_score"].mean()})
    for n in [10, 50, 100, 200, 400]:
        s = cross_validate(make_pipeline(AdaBoostClassifier(DecisionTreeClassifier(max_depth=2), n_estimators=n,
                                                            learning_rate=0.5, random_state=C.SEED)),
                           X, y, cv=SKF, scoring="average_precision", return_train_score=True, n_jobs=5)
        rows.append({"model": "AdaBoost (depth-2 trees)", "setting": f"n_estimators={n}", "x": n,
                     "train_pr_auc": s["train_score"].mean(), "cv_pr_auc": s["test_score"].mean()})
    t = pd.DataFrame(rows)
    t["overfit_gap"] = t["train_pr_auc"] - t["cv_pr_auc"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for a, m in zip(ax, t["model"].unique()):
        s = t[t["model"] == m]
        a.plot(s["x"], s["train_pr_auc"], marker="o", label="train"); a.plot(s["x"], s["cv_pr_auc"], marker="o", label="CV")
        a.set_title(m); a.legend(); a.set_xlabel("max_depth (30 = unlimited)" if "Tree" == m.split()[-1] else "n_estimators")
    save("E07_tree_vs_adaboost", t.drop(columns="x"), fig)


def cluster_matrix(df):
    return StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(df[C.CLUSTER_FEATURES]))


# ---------------------------------------------------------------- E08 K-Means init
def e08(df):
    Z = cluster_matrix(df)
    rows = []
    for init in ["k-means++", "random"]:
        for seed in range(20):
            t0 = time.time()
            km = KMeans(5, init=init, n_init=1, random_state=seed).fit(Z)
            rows.append({"init": init, "seed": seed, "inertia": km.inertia_, "iterations": km.n_iter_,
                         "seconds": time.time() - t0})
    raw = pd.DataFrame(rows)
    t = raw.groupby("init").agg(mean_inertia=("inertia", "mean"), std_inertia=("inertia", "std"),
                                best_inertia=("inertia", "min"), worst_inertia=("inertia", "max"),
                                mean_iterations=("iterations", "mean"), mean_seconds=("seconds", "mean")).reset_index()
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    raw.boxplot(column="inertia", by="init", ax=ax[0]); ax[0].set_title("Inertia over 20 seeds (k=5, n_init=1)")
    raw.boxplot(column="iterations", by="init", ax=ax[1]); ax[1].set_title("Iterations to converge")
    fig.suptitle("")
    save("E08_kmeans_init", t, fig)


# ---------------------------------------------------------------- E09 K-Means vs hierarchical
def e09(df):
    Z = cluster_matrix(df.sample(5000, random_state=C.SEED))  # hierarchical is O(n²) memory
    rows, labels = [], {}
    for k in range(2, 9):
        km = KMeans(k, n_init=10, random_state=C.SEED).fit_predict(Z)
        ag = AgglomerativeClustering(k, linkage="ward").fit_predict(Z)
        rows.append({"k": k, "kmeans_silhouette": silhouette_score(Z, km), "ward_silhouette": silhouette_score(Z, ag),
                     "kmeans_davies_bouldin": davies_bouldin_score(Z, km), "ward_davies_bouldin": davies_bouldin_score(Z, ag),
                     "kmeans_calinski": calinski_harabasz_score(Z, km), "ward_calinski": calinski_harabasz_score(Z, ag),
                     "agreement_ARI": adjusted_rand_score(km, ag)})
        labels[k] = (km, ag)
    t = pd.DataFrame(rows)
    from scipy.cluster.hierarchy import dendrogram, linkage
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(t["k"], t["kmeans_silhouette"], marker="o", label="K-Means++")
    ax[0].plot(t["k"], t["ward_silhouette"], marker="o", label="Agglomerative (ward)")
    ax[0].set(title="Silhouette vs k (5,000-game sample)", xlabel="k"); ax[0].legend()
    dendrogram(linkage(Z[:1500], "ward"), truncate_mode="lastp", p=25, ax=ax[1], no_labels=True)
    ax[1].set_title("Ward dendrogram (1,500-game subsample)")
    save("E09_kmeans_vs_hierarchical", t, fig)


EXPERIMENTS = {"E01": e01, "E02": e02, "E03": e03, "E04": e04, "E05": e05,
               "E06": e06, "E07": e07, "E08": e08, "E09": e09}
UNSUPERVISED = {"E08", "E09"}


def main(names):
    OUT.mkdir(parents=True, exist_ok=True)
    global SKF, KF
    df = load_clean()
    train, _ = split(df)
    titles = title_groups(df)
    SKF, KF = TitleCV(titles, stratify=True), TitleCV(titles, stratify=False)
    for n in names or EXPERIMENTS:
        t0 = time.time()
        EXPERIMENTS[n](df if n in UNSUPERVISED else train)
        print(f"   ({n} took {time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
