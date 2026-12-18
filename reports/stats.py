"""Loads every number the report and the Q&A sheet quote (metrics.json, experiment CSVs, data)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP_DIR = ROOT / "reports" / "experiments"
FIG_DIR = ROOT / "reports" / "figures"

EXP_NAMES = {
    "E01": "E01_missing_values", "E02": "E02_outliers", "E03": "E03_scaling",
    "E04": "E04_features", "E05": "E05_pca", "E06": "E06_tuning",
    "E07": "E07_tree_vs_adaboost", "E08": "E08_kmeans_init",
    "E09": "E09_kmeans_vs_hierarchical", "E10": "E10_release_month",
}


def load():
    """Return (M, E, X): metrics dict, experiment DataFrames, derived statistics."""
    M = json.loads((ROOT / "models" / "metrics.json").read_text())
    meta = json.loads((ROOT / "models" / "metadata.json").read_text())
    E = {k: pd.read_csv(EXP_DIR / f"{v}.csv") for k, v in EXP_NAMES.items()}
    d = pd.read_csv(ROOT / "data" / "processed" / "games_clean.csv")
    raw = pd.read_csv(ROOT / "data" / "raw" / "Video_Games_Sales_as_at_22_Dec_2016.csv")
    test = pd.read_csv(ROOT / "data" / "processed" / "test_set.csv")

    X = {"meta": meta, "d": d, "raw": raw, "test": test,
         # width of the one-hot matrix, read from E05's last row, e.g. "all (253)"
         "n_cols": int(str(E["E05"]["components"].iloc[-1]).split("(")[1].rstrip(")"))}
    y = d["global_sales"]
    X.update(
        skew_raw=float(y.skew()), skew_log=float(np.log1p(y).skew()),
        median_sales=float(y.median()), mean_sales=float(y.mean()), max_sales=float(y.max()),
        max_name=d.loc[y.idxmax(), "name"], hit_rate=float(d["is_hit"].mean()),
        n_hits=int(d["is_hit"].sum()),
        genre_hit=d.groupby("genre")["is_hit"].agg(["mean", "size"]).sort_values("mean"),
        family_hit=d.groupby("platform_family")["is_hit"].agg(["mean", "size"]),
        review_hit=d.groupby("has_reviews")["is_hit"].mean().to_dict(),
        spearman_critic=float(d[["critic_score", "log_sales"]].corr(method="spearman").iloc[0, 1]),
        peak_year=int(d.groupby("year").size().idxmax()), peak_games=int(d.groupby("year").size().max()),
        year_min=int(d["year"].min()), year_max=int(d["year"].max()),
        sum_gap=float((d[["na_sales", "eu_sales", "jp_sales", "other_sales"]].sum(axis=1) - y).abs().max()),
        spearman_user_score=float(d[["user_score", "log_sales"]].corr(method="spearman").iloc[0, 1]),
        spearman_user_count=float(d[["user_count", "log_sales"]].corr(method="spearman").iloc[0, 1]),
        nplat_hit=d.groupby("n_platforms")["is_hit"].agg(["mean", "size"]),
        handheld_hit=d.groupby("is_handheld")["is_hit"].mean().to_dict(),
        franchise_hit=d.groupby("is_franchise")["is_hit"].mean().to_dict(),
        devpub_hit=d.groupby("dev_is_publisher")["is_hit"].mean().to_dict(),
        raw_missing=raw.isna().sum().to_dict(), raw_n=len(raw),
        raw_nunique={c: int(raw[c].nunique()) for c in raw.columns},
        miss_share={c: float(raw[c].isna().mean()) for c in raw.columns},
    )
    # Test-set facts
    n_test = len(test)
    pos = int(test["is_hit"].sum())
    X.update(n_test=n_test, n_pos_test=pos, base_acc=1 - pos / n_test,
             median_mae_test=float((test["global_sales"] - y.median()).abs().mean()))
    # Confusion matrix of each classifier, rebuilt from precision/recall on the test set.
    cms = {}
    for name, r in M["classification"].items():
        t = r["test"]
        tp = round(t["recall"] * pos)
        fp = round(tp / t["precision"] - tp) if t["precision"] else 0
        fn = pos - tp
        tn = n_test - tp - fp - fn
        cms[name] = dict(tp=tp, fp=fp, fn=fn, tn=tn)
    X["cms"] = cms
    # E09: how often K-Means beats Ward
    e9 = E["E09"]
    X["e09_sil_wins"] = int((e9["kmeans_silhouette"] > e9["ward_silhouette"]).sum())
    X["e09_db_wins"] = int((e9["kmeans_davies_bouldin"] < e9["ward_davies_bouldin"]).sum())
    X["e09_ch_wins"] = int((e9["kmeans_calinski"] > e9["ward_calinski"]).sum())
    X["e09_n"] = len(e9)
    # E10: release month (dates joined from the 2024 VGChartz scrape)
    X["e10_match"] = pd.read_csv(EXP_DIR / "E10_match_rates.csv").iloc[0].to_dict()
    bm = pd.read_csv(EXP_DIR / "E10_by_month.csv").set_index("release_month")
    X["e10_by_month"] = bm
    X["e10_q4_hit"] = float(bm.loc[[10, 11], "games"].mul(bm.loc[[10, 11], "hit_rate"]).sum() / bm.loc[[10, 11], "games"].sum())
    rest = bm.drop(index=[10, 11])
    X["e10_rest_hit"] = float((rest["games"] * rest["hit_rate"]).sum() / rest["games"].sum())
    return M, E, X


def f3(x):
    return f"{x:.3f}"


def f2(x):
    return f"{x:.2f}"


def pct(x, n=1):
    return f"{100 * x:.{n}f}%"
