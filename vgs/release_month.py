"""E10: does the release month help? Joins release dates from the VGChartz 2024 scrape
(Kaggle asaniczka/video-game-sales-2024, saved in data/external/vgchartz2024/) by title + platform,
then compares the tuned LightGBM with and without month features on title-grouped 5-fold CV
(training split only, two fold seeds), the same protocol as vgs.feature_search.

The release date is known on launch day, so it is not leakage. Whether a date was FOUND may
depend on popularity, so the clean comparison is the one restricted to matched rows.

Run:  python -m vgs.release_month [matched]    ->  reports/experiments/E10_release_month.csv
"""
import re
import sys

import numpy as np
import pandas as pd

from . import config as C
from .data import load_clean
from .feature_search import evaluate
from .train import split, title_groups

EXTERNAL = C.ROOT / "data" / "external" / "vgchartz2024" / "vgchartz-2024.csv"
MONTH_FEATURES = ["release_month", "release_q4", "weeks_to_xmas"]
# The month is now part of C.NUM_FEATURES (adopted after this experiment); the baseline leaves it out.
BEFORE = [f for f in C.NUM_FEATURES if f not in ("release_month", "release_q4")]


def norm(s: pd.Series) -> pd.Series:
    return s.fillna("").str.lower().map(lambda x: re.sub(r"[^a-z0-9]+", " ", x).strip())


def add_release_dates(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    ext = pd.read_csv(EXTERNAL, usecols=["title", "console", "release_date"]).dropna(subset=["release_date"])
    ext["date"] = pd.to_datetime(ext["release_date"], errors="coerce")
    ext = ext.dropna(subset=["date"])
    ext["key"] = norm(ext["title"])
    df = df.copy()
    df["key"] = norm(df["name"])

    # 1) exact title + platform, and the year must agree within 1 (guards against remakes)
    exact = ext.sort_values("date").drop_duplicates(["key", "console"])[["key", "console", "date"]]
    m = df.merge(exact, left_on=["key", "platform"], right_on=["key", "console"], how="left")
    ok = m["date"].notna() & ((m["date"].dt.year - m["year"]).abs() <= 1)
    df["date"] = m["date"].where(ok).to_numpy()
    how = np.where(ok, "title+platform", "")

    # 2) fallback: same title on another platform, same year
    byyear = ext.assign(y=ext["date"].dt.year).sort_values("date").drop_duplicates(["key", "y"])[["key", "y", "date"]]
    f = df[["key", "year"]].merge(byyear, left_on=["key", "year"], right_on=["key", "y"], how="left")
    use = df["date"].isna().to_numpy() & f["date"].notna().to_numpy()
    df.loc[use, "date"] = f.loc[use, "date"].to_numpy()
    how = np.where(use, "title+year", how)

    d = pd.to_datetime(df["date"])
    df["release_month"] = d.dt.month
    df["release_q4"] = (d.dt.month >= 10).astype(float).where(d.notna())
    xmas = pd.to_datetime(d.dt.year.astype("Int64").astype(str) + "-12-25", errors="coerce")
    df["weeks_to_xmas"] = ((xmas - d).dt.days / 7).where(lambda w: w >= 0, (xmas - d).dt.days / 7 + 52.18)
    df["has_date"] = d.notna().astype(int)

    stats = {"rows": len(df), "matched": float(d.notna().mean()),
             "matched_title_platform": float((how == "title+platform").mean()),
             "matched_title_year": float((how == "title+year").mean()),
             "matched_hits": float(d[df["is_hit"] == 1].notna().mean()),
             "matched_non_hits": float(d[df["is_hit"] == 0].notna().mean())}
    return df.drop(columns=["key", "date"]), stats


def main(matched_only=False):
    df, stats = add_release_dates(load_clean().drop(columns=["release_month", "release_q4"]))
    print(stats, flush=True)
    tr, _ = split(df)
    rows = []

    def run(label, data, num):
        titles = title_groups(data).to_numpy()
        r = {"set": label, "rows": len(data), "pr_auc": evaluate(data, titles, num, "clf"),
             "rmse_log": evaluate(data, titles, num, "reg")}
        rows.append(r)
        print(r, flush=True)
        pd.DataFrame(rows).to_csv(C.EXPERIMENTS_DIR / f"E10_release_month{'_matched' if matched_only else ''}.csv", index=False)

    pd.DataFrame([stats]).to_csv(C.EXPERIMENTS_DIR / "E10_match_rates.csv", index=False)
    (tr.dropna(subset=["release_month"]).groupby("release_month")
       .agg(games=("is_hit", "size"), hit_rate=("is_hit", "mean"), mean_log_sales=("log_sales", "mean"))
       .reset_index().to_csv(C.EXPERIMENTS_DIR / "E10_by_month.csv", index=False))
    if not matched_only:
        run("all rows: current features", tr, BEFORE)
        run("all rows: + month features", tr, BEFORE + MONTH_FEATURES)
        run("all rows: + month + has_date flag", tr, BEFORE + MONTH_FEATURES + ["has_date"])
    sub = tr[tr["has_date"] == 1]
    run("matched rows only: current features", sub, BEFORE)
    run("matched rows only: + month features", sub, BEFORE + MONTH_FEATURES)

    print(pd.DataFrame(rows).round(4).to_string(index=False))

def plot():
    """E10 figure: hit rate by release month, and CV PR-AUC with and without month features."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bm = pd.read_csv(C.EXPERIMENTS_DIR / "E10_by_month.csv")
    res = pd.read_csv(C.EXPERIMENTS_DIR / "E10_release_month.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4))
    a.bar(bm["release_month"].astype(int), bm["hit_rate"] * 100,
          color=["#d95f02" if m >= 10 and m <= 11 else "#7570b3" for m in bm["release_month"]])
    a.set_xticks(range(1, 13))
    a.set_xlabel("Release month")
    a.set_ylabel("Hit rate (%)")
    a.set_title("Hit rate by release month (training split)")
    b.barh(res["set"], res["pr_auc"], color="#1b9e77")
    b.set_xlim(res["pr_auc"].min() - 0.01, res["pr_auc"].max() + 0.005)
    b.invert_yaxis()
    b.set_xlabel("PR-AUC (title-grouped 5-fold CV)")
    b.set_title("With and without month features")
    fig.tight_layout()
    fig.savefig(C.EXPERIMENTS_DIR / "E10_release_month.png", dpi=130)


if __name__ == "__main__":
    plot() if "plot" in sys.argv[1:] else main("matched" in sys.argv[1:])
