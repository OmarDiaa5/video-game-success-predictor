"""Load and clean the raw Kaggle file, engineer row-level features and build targets.

The same `clean` + `engineer` functions run on training data, app input and API input,
so a messy CSV gets exactly the treatment the training data got.
"""
import re

import numpy as np
import pandas as pd

from . import config as C

RENAME = {"Year_of_Release": "year"}
RATING_FIX = {"K-A": "E", "RP": np.nan}  # K-A is the pre-1998 name of E; RP = rating pending
SEQUEL_RE = re.compile(r"(?:\b(?:[2-9]|1\d|II|III|IV|V|VI|VII|VIII|IX|X)\b|:|\bremaster|\bHD\b)", re.I)


def load_raw(path=C.RAW_FILE) -> pd.DataFrame:
    return pd.read_csv(path)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Snake-case names, accept any case/spacing, and map known aliases."""
    df = df.rename(columns=RENAME)
    df.columns = [re.sub(r"[^a-z0-9]+", "_", str(c).strip().lower()).strip("_") for c in df.columns]
    aliases = {"year_of_release": "year", "release_year": "year", "title": "name"}
    return df.rename(columns={k: v for k, v in aliases.items() if k in df.columns})


def clean(df: pd.DataFrame, report: dict | None = None) -> pd.DataFrame:
    """Fix types and inconsistent entries. `report` (if given) collects counts for the docs."""
    rep = report if report is not None else {}
    df = standardize_columns(df.copy())
    rep["rows_in"] = len(df)

    for col in df.select_dtypes(include="object"):
        df[col] = df[col].str.strip().replace({"": np.nan, "nan": np.nan, "NaN": np.nan})
        df[col] = df[col].where(df[col].notna(), np.nan)  # None (e.g. an empty form field) -> NaN, as in training

    if "user_score" in df:
        rep["user_score_tbd"] = int((df["user_score"].astype(str).str.lower() == "tbd").sum())
        df["user_score"] = pd.to_numeric(df["user_score"], errors="coerce")
    for col in ["year", "critic_score", "critic_count", "user_count", "n_platforms", "global_sales",
                "release_month"]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "publisher" in df:
        rep["publisher_unknown"] = int((df["publisher"] == "Unknown").sum())
        df["publisher"] = df["publisher"].replace("Unknown", np.nan)
    if "rating" in df:
        rep["rating_fixed"] = int(df["rating"].isin(RATING_FIX.keys()).sum())
        df["rating"] = df["rating"].replace(RATING_FIX)
    if "year" in df:
        launch = df["platform"].map(C.PLATFORM_LAUNCH) if "platform" in df else np.nan
        # After the snapshot, or before the console existed (e.g. a DS game dated 1985).
        bad = (df["year"] > C.SNAPSHOT_YEAR) | (df["year"] < 1970) | (df["year"] < launch - 1)
        rep["impossible_year"] = int(bad.sum())
        df.loc[bad, "year"] = np.nan
    if "release_month" in df:
        df.loc[~df["release_month"].isin(range(1, 13)), "release_month"] = np.nan
    for col, lo, hi in [("critic_score", 0, 100), ("user_score", 0, 10)]:
        if col in df:
            df.loc[(df[col] < lo) | (df[col] > hi), col] = np.nan

    if "global_sales" in df:  # training data only
        before = len(df)
        df = df.dropna(subset=["name", "genre"])
        df = df.drop_duplicates(subset=["name", "platform", "year"], keep="first")
        rep["rows_dropped"] = before - len(df)
    rep["rows_out"] = len(df)
    return df.reset_index(drop=True)


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Row-level features that need no fitting and never look at sales."""
    df = df.copy()
    for col in C.INPUT_COLUMNS:
        if col not in df:
            df[col] = np.nan
    name = df["name"].fillna("").astype(str)
    if df["n_platforms"].isna().all() and name.str.len().gt(0).any() and len(df) > 1000:
        # Training: how many platforms the same title shipped on (multi-platform launch).
        df["n_platforms"] = name.map(df.groupby("name")["platform"].nunique())
    df["n_platforms"] = df["n_platforms"].fillna(1).clip(lower=1)

    df["platform_family"] = df["platform"].map(C.PLATFORM_FAMILY).fillna("Other")
    df["is_handheld"] = df["platform"].isin(C.HANDHELDS).astype(int)
    df["platform_age"] = df["year"] - df["platform"].map(C.PLATFORM_LAUNCH)
    df["is_franchise"] = name.str.contains(SEQUEL_RE).astype(int)
    dev = df["developer"].fillna("").astype(str)
    df["developer_count"] = np.where(dev == "", np.nan, dev.str.count(",") + 1)
    df["developer"] = dev.str.split(",").str[0].str.strip().replace("", np.nan)  # lead studio
    df["dev_is_publisher"] = (df["developer"].notna()
                              & (df["developer"] == df["publisher"])).astype(int)
    df["release_q4"] = (df["release_month"] >= 10).astype(float).where(df["release_month"].notna())
    df["critic_count_log"] = np.log1p(df["critic_count"])
    df["has_reviews"] = df["critic_score"].notna().astype(int)
    return df


def _title_key(s: pd.Series) -> pd.Series:
    return s.fillna("").astype(str).str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()


def add_release_month(df: pd.DataFrame, path=C.RELEASE_DATES_FILE, report: dict | None = None) -> pd.DataFrame:
    """Training only: release month from the 2024 VGChartz scrape, matched on title + platform
    (year must agree within 1, against remakes), else on title + same year. About 93% match;
    the rest stay missing and the models treat them as unknown. Known on launch day: no leakage."""
    df = df.copy()
    if not path.exists():
        df["release_month"] = np.nan
        return df
    ext = pd.read_csv(path, usecols=["title", "console", "release_date"])
    ext["date"] = pd.to_datetime(ext["release_date"], errors="coerce")
    ext = ext.dropna(subset=["date"]).sort_values("date")
    ext["key"] = _title_key(ext["title"])
    key = _title_key(df["name"])

    exact = ext.drop_duplicates(["key", "console"]).set_index(["key", "console"])["date"]
    d = pd.Series(pd.MultiIndex.from_arrays([key, df["platform"]]).map(exact), index=df.index)
    d = d.where((pd.to_datetime(d).dt.year - df["year"]).abs() <= 1)
    byyear = ext.assign(y=ext["date"].dt.year).drop_duplicates(["key", "y"]).set_index(["key", "y"])["date"]
    fb = pd.Series(pd.MultiIndex.from_arrays([key, df["year"]]).map(byyear), index=df.index)
    d = pd.to_datetime(d.fillna(fb))
    df["release_month"] = d.dt.month.astype(float)
    if report is not None:
        report["release_month_matched"] = float(d.notna().mean())
    return df


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_sales"] = np.log1p(df["global_sales"])
    df["is_hit"] = (df["global_sales"] >= C.HIT_THRESHOLD_MILLIONS).astype(int)
    return df


def load_clean(report: dict | None = None, return_history: bool = False):
    """Raw file -> cleaned, engineered, with targets and track-record features.

    Used by training and experiments. With return_history, also returns the history tables
    that training saves for prediction time.
    """
    from .history import add_history, build_history
    df = add_targets(engineer(add_release_month(clean(load_raw(), report), report=report)))
    hist = build_history(df)
    df = add_history(df, hist)
    return (df, hist) if return_history else df
