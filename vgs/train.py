"""Train and evaluate every model for the three tasks, then save artifacts to models/.

Run:  python -m vgs.train
"""
import json
import time
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import DBSCAN, AgglomerativeClustering, KMeans
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, average_precision_score, calinski_harabasz_score,
                             davies_bouldin_score, f1_score, mean_absolute_error,
                             precision_recall_curve, precision_score, r2_score, recall_score,
                             roc_auc_score, root_mean_squared_error, silhouette_score)
from sklearn.model_selection import (GridSearchCV, GroupKFold, StratifiedGroupKFold,
                                     cross_val_predict)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from . import config as C
from .data import clean, load_clean, load_raw
from .features import make_native_pipeline, make_pipeline
from .models import BLEND_BASES, HitBlend, classifiers, regressors


def title_groups(df) -> pd.Series:
    """The same game on several platforms is one group, so it never sits on both sides of a split."""
    return df["name"].fillna("").str.lower().str.strip()


def split(df):
    """One split shared by all supervised tasks (so the test set is never seen).

    Grouped by title and stratified by hit: with a plain random split, 43% of test rows had the
    same title on another platform in train, which inflated every score.
    """
    folds = StratifiedGroupKFold(round(1 / C.TEST_SIZE), shuffle=True, random_state=C.SEED)
    tr, te = next(folds.split(df, df["is_hit"], title_groups(df)))
    return df.iloc[tr], df.iloc[te]


class TitleCV:
    """K-fold CV grouped by title. Works on any row subset of the cleaned frame (looks titles up
    by index). Stratified by y for classification, plain grouped K-fold for regression."""

    def __init__(self, titles: pd.Series, stratify: bool, n_splits: int = C.CV_FOLDS):
        self.titles, self.stratify, self.n_splits = titles, stratify, n_splits

    def split(self, X, y=None, groups=None):
        g = self.titles.loc[X.index]
        if self.stratify:
            cv = StratifiedGroupKFold(self.n_splits, shuffle=True, random_state=C.SEED)
        else:
            cv = GroupKFold(self.n_splits, shuffle=True, random_state=C.SEED)
        return cv.split(X, y, g)

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits


def best_threshold(y, proba):
    p, r, t = precision_recall_curve(y, proba)
    f1 = 2 * p * r / np.clip(p + r, 1e-9, None)
    return float(t[np.argmax(f1[:-1])])


def reg_metrics(y_log, pred_log):
    return {"rmse_log": root_mean_squared_error(y_log, pred_log),
            "mae_log": mean_absolute_error(y_log, pred_log),
            "r2_log": r2_score(y_log, pred_log),
            "mae_millions": mean_absolute_error(np.expm1(y_log), np.expm1(pred_log).clip(0))}


def clf_metrics(y, proba, thr):
    pred = (proba >= thr).astype(int)
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred), "f1": f1_score(y, pred),
            "roc_auc": roc_auc_score(y, proba), "pr_auc": average_precision_score(y, proba),
            "threshold": thr}


REUSE = False  # `python -m vgs.train --reuse` loads saved tuned models instead of re-running the grids


def fit_search(model, grid, X, y, cv, scoring, path=None, prep="onehot"):
    if REUSE and path is not None and path.exists():
        est = joblib.load(path)
        return est, {k.replace("model__", ""): v for k, v in est.get_params().items() if k in grid}
    pipe = {"native": lambda: make_native_pipeline(model), "raw": lambda: Pipeline([("model", model)]),
            "onehot": lambda: make_pipeline(model, scaler="standard")}[prep]()
    if not grid:  # fixed settings (e.g. found by vgs.tune): report the ones that differ from the defaults
        pipe.fit(X, y)
        if prep == "raw":  # the ensemble: report its members
            return pipe, {"members": [type(est).__name__ for _, est in model.members]}
        defaults = type(model)().get_params()
        return pipe, {k: v for k, v in model.get_params().items()
                      if k not in ("n_jobs", "verbose", "random_state") and defaults.get(k) != v}
    gs = GridSearchCV(pipe, grid, cv=cv, scoring=scoring, n_jobs=8)
    gs.fit(X, y)
    return gs.best_estimator_, {k.replace("model__", ""): v for k, v in gs.best_params_.items()}


def cv_jobs(prep):
    """Parallel CV folds; ensemble members use 2 threads each, so 4 folds keep us at 8 cores."""
    return 4 if prep == "raw" else 5


def train_supervised(train, test):
    X_tr, X_te = train[C.MODEL_FEATURES], test[C.MODEL_FEATURES]
    out = {"regression": {}, "classification": {}}
    fitted = {"regression": {}, "classification": {}}  # name -> (estimator, OOF predictions)

    titles = title_groups(train)
    kf = TitleCV(titles, stratify=False)
    for name, (model, grid, prep) in regressors().items():
        t0 = time.time()
        print(f"  fitting {name} ...", flush=True)
        est, params = fit_search(model, grid, X_tr, train["log_sales"], kf, "neg_root_mean_squared_error",
                                 C.MODELS_DIR / f"regression_{name}.joblib", prep)
        cv_pred = cross_val_predict(est, X_tr, train["log_sales"], cv=kf, n_jobs=cv_jobs(prep))
        out["regression"][name] = {
            "params": params, "cv": reg_metrics(train["log_sales"], cv_pred),
            "test": reg_metrics(test["log_sales"], est.predict(X_te)),
            "fit_seconds": round(time.time() - t0, 1)}
        joblib.dump(est, C.MODELS_DIR / f"regression_{name}.joblib")
        fitted["regression"][name] = (est, cv_pred)
        print(f"[reg] {name:20s} test RMSE(log)={out['regression'][name]['test']['rmse_log']:.3f} "
              f"R2={out['regression'][name]['test']['r2_log']:.3f}")

    skf = TitleCV(titles, stratify=True)
    for name, (model, grid, prep) in classifiers().items():
        t0 = time.time()
        print(f"  fitting {name} ...", flush=True)
        est, params = fit_search(model, grid, X_tr, train["is_hit"], skf, "average_precision",
                                 C.MODELS_DIR / f"classification_{name}.joblib", prep)
        oof = cross_val_predict(est, X_tr, train["is_hit"], cv=skf, method="predict_proba", n_jobs=cv_jobs(prep))[:, 1]
        thr = best_threshold(train["is_hit"], oof)  # chosen on train CV, never on test
        out["classification"][name] = {
            "params": params, "cv": clf_metrics(train["is_hit"], oof, thr),
            "test": clf_metrics(test["is_hit"], est.predict_proba(X_te)[:, 1], thr),
            "fit_seconds": round(time.time() - t0, 1)}
        joblib.dump(est, C.MODELS_DIR / f"classification_{name}.joblib")
        fitted["classification"][name] = (est, oof)
        m = out["classification"][name]["test"]
        print(f"[clf] {name:20s} test F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f}")

    # Hit blends: the sales regressor ranks hits as well as the classifier, and the two disagree
    # usefully. Blend = average of the classifier probability and P(hit | predicted sales).
    for name in BLEND_BASES:
        t0 = time.time()
        (clf, clf_oof), (reg, reg_oof) = fitted["classification"][name], fitted["regression"][name]
        # 1-D logistic map from predicted log sales to hit probability, fitted on OOF predictions.
        cal = LogisticRegression().fit(reg_oof.reshape(-1, 1), train["is_hit"])
        blend = HitBlend(clf, reg, float(cal.coef_[0, 0]), float(cal.intercept_[0]))
        oof = blend.combine(clf_oof, reg_oof)
        thr = best_threshold(train["is_hit"], oof)
        bname = f"{name}_blend"
        out["classification"][bname] = {
            "params": {"classifier": name, "regressor": name, "weight": blend.weight,
                       "sales_to_prob": [blend.coef, blend.intercept]},
            "cv": clf_metrics(train["is_hit"], oof, thr),
            "test": clf_metrics(test["is_hit"], blend.predict_proba(X_te)[:, 1], thr),
            "fit_seconds": round(time.time() - t0, 1)}
        joblib.dump(blend, C.MODELS_DIR / f"classification_{bname}.joblib")
        m = out["classification"][bname]["test"]
        print(f"[clf] {bname:20s} test F1={m['f1']:.3f} PR-AUC={m['pr_auc']:.3f} ROC-AUC={m['roc_auc']:.3f}")
    return out


def cluster_pipeline(k):
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler()),
                     ("model", KMeans(k, init="k-means++", n_init=10, random_state=C.SEED))])


def name_clusters(profile: pd.DataFrame) -> dict:
    """Give each K-Means cluster a readable name from its profile (rules, not hand-picked ids)."""
    names, taken = {}, set()
    order = profile.sort_values("median_sales", ascending=False).index
    for c in order:
        p = profile.loc[c]
        if p["reviewed_share"] < 0.3 and p["median_year"] < 2001:
            n = "Retro classic"
        elif p["reviewed_share"] < 0.3:
            n = "Niche unreviewed release"
        elif "Blockbuster" not in taken and p["median_sales"] >= profile["median_sales"].max():
            n = "Blockbuster"
        elif p["median_platforms"] >= 3:
            n = "Multi-platform title"
        elif p["median_critic"] >= 75:
            n = "Acclaimed mid-seller"
        elif p["median_critic"] < 60:
            n = "Poorly reviewed"
        else:
            n = "Reviewed mid-tier"
        base, i = n, 2
        while n in taken:
            n, i = f"{base} {i}", i + 1
        names[int(c)] = n
        taken.add(n)
    return names


def train_clustering(df):
    X = df[C.CLUSTER_FEATURES]
    sample = X.sample(5000, random_state=C.SEED)
    scores = {}
    for k in range(2, 9):
        pipe = cluster_pipeline(k).fit(X)
        Z = pipe[:-1].transform(sample)
        scores[k] = {"silhouette": silhouette_score(Z, pipe[-1].predict(Z)), "inertia": pipe[-1].inertia_}
    # 3-6 segments: enough for a story, few enough that each one is distinct and nameable.
    k_best = max(range(3, 7), key=lambda k: scores[k]["silhouette"])
    km = cluster_pipeline(k_best).fit(X)
    labels = km.predict(X)

    prof = df.assign(cluster=labels).groupby("cluster").agg(
        size=("name", "size"), median_sales=("global_sales", "median"),
        hit_rate=("is_hit", "mean"), median_critic=("critic_score", "median"),
        reviewed_share=("has_reviews", "mean"), median_year=("year", "median"),
        median_platforms=("n_platforms", "median"),
        top_genre=("genre", lambda s: s.mode().iat[0]),
        top_family=("platform_family", lambda s: s.mode().iat[0]))
    names = name_clusters(prof)
    prof["name"] = prof.index.map(names)

    Zs = km[:-1].transform(sample)
    km_s = km[-1].predict(Zs)
    comparison = {}
    for linkage in ["ward", "complete", "average"]:
        t0 = time.time()
        ag = AgglomerativeClustering(n_clusters=k_best, linkage=linkage).fit_predict(Zs)
        comparison[f"agglomerative_{linkage}"] = {
            "silhouette": silhouette_score(Zs, ag), "davies_bouldin": davies_bouldin_score(Zs, ag),
            "calinski_harabasz": calinski_harabasz_score(Zs, ag), "seconds": time.time() - t0,
            "cluster_sizes": np.bincount(ag).tolist()}
    comparison["kmeans++"] = {"silhouette": silhouette_score(Zs, km_s),
                              "davies_bouldin": davies_bouldin_score(Zs, km_s),
                              "calinski_harabasz": calinski_harabasz_score(Zs, km_s),
                              "cluster_sizes": np.bincount(km_s).tolist()}
    db = DBSCAN(eps=0.8, min_samples=15).fit_predict(Zs)
    mask = db != -1
    comparison["dbscan"] = {"n_clusters": int(len(set(db[mask]))), "noise_share": float(1 - mask.mean()),
                            "silhouette_non_noise": float(silhouette_score(Zs[mask], db[mask]))
                            if len(set(db[mask])) > 1 else None}

    joblib.dump(km, C.MODELS_DIR / "clustering_kmeans.joblib")
    df.assign(cluster=labels, cluster_name=pd.Series(labels).map(names).values)[
        ["name", "platform", "year", "genre", "publisher", "global_sales", "critic_score",
         "cluster", "cluster_name"]].to_csv(C.PROCESSED_DIR / "clustered_games.csv", index=False)
    print(f"[clu] k={k_best} silhouette={scores[k_best]['silhouette']:.3f}")
    print(prof.to_string())
    return {"k": k_best, "k_scores": scores, "names": names,
            "profile": prof.reset_index().to_dict(orient="records"), "comparison": comparison}


def metadata(df, results):
    top = lambda col, n: df[col].value_counts().head(n).index.tolist()  # noqa: E731
    best = lambda task, key: max(results[task], key=lambda m: results[task][m]["cv"][key])  # noqa: E731
    return {
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "n_rows": len(df),
        "hit_threshold_millions": C.HIT_THRESHOLD_MILLIONS,
        "best_model": {"regression": max(results["regression"],
                                         key=lambda m: -results["regression"][m]["cv"]["rmse_log"]),
                       "classification": best("classification", "pr_auc")},
        "thresholds": {m: r["test"]["threshold"] for m, r in results["classification"].items()},
        "choices": {"platform": sorted(df["platform"].dropna().unique().tolist()),
                    "genre": sorted(df["genre"].dropna().unique().tolist()),
                    "rating": sorted(df["rating"].dropna().unique().tolist()),
                    "publisher": top("publisher", 60), "developer": top("developer", 60)},
        "defaults": {"year": 2016, "critic_score": float(df["critic_score"].median()),
                     "critic_count": float(df["critic_count"].median()), "n_platforms": 1},
    }


def clustering_only():
    """Refit only the clustering part and update metrics.json in place."""
    df = load_clean()
    results = json.loads((C.MODELS_DIR / "metrics.json").read_text())
    results["clustering"] = train_clustering(df)
    (C.MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))


def main():
    C.MODELS_DIR.mkdir(exist_ok=True)
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    report = {}
    df, hist = load_clean(report, return_history=True)
    joblib.dump(hist, C.MODELS_DIR / "history.joblib")
    df.to_csv(C.PROCESSED_DIR / "games_clean.csv", index=False)
    train, test = split(df)
    # Save the test set as a user would type it: the raw developer string, not the engineered lead studio.
    test_out = test[C.INPUT_COLUMNS + ["global_sales", "is_hit"]].copy()
    test_out["developer"] = clean(load_raw()).loc[test.index, "developer"]
    test_out.to_csv(C.PROCESSED_DIR / "test_set.csv", index=False)
    results = train_supervised(train, test)
    results["clustering"] = train_clustering(df)
    results["cleaning_report"] = report
    results["split"] = {"train": len(train), "test": len(test), "hit_rate": float(df["is_hit"].mean())}
    (C.MODELS_DIR / "metrics.json").write_text(json.dumps(results, indent=2, default=float))
    (C.MODELS_DIR / "metadata.json").write_text(
        json.dumps(metadata(df, results), indent=2, default=float))
    print("saved to", C.MODELS_DIR)


if __name__ == "__main__":
    import sys
    REUSE = "--reuse" in sys.argv
    clustering_only() if "--clustering-only" in sys.argv else main()
