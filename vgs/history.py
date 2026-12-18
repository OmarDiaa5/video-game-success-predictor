"""Track-record features: how earlier games of the same franchise, publisher, developer, genre
and platform sold. Only years strictly before a game's own release year are used, so every
value was public on launch day.

Training builds the history from the full dataset (`build_history`) and saves it; the app and
API look new games up in the saved copy (`add_history`), so both see the same numbers.
`add_history` computes every candidate column; config.HISTORY_FEATURES picks the ones the
models use.
"""
import re

import numpy as np
import pandas as pd

# prefix -> column holding the key
KEYS = {"franchise": "franchise_key", "publisher": "publisher", "developer": "developer"}
DROP_WORDS = {"the", "hd", "remastered", "remaster", "edition", "collection", "trilogy",
              "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x", "xi", "xii", "xiii"}
TOKEN_RE = re.compile(r"[^a-z0-9' ]")
RECENT_YEARS = 3


def franchise_key(name: pd.Series) -> pd.Series:
    """First two meaningful words of the main title: 'Final Fantasy X' -> 'final fantasy',
    'Call of Duty: Black Ops' -> 'call of', 'FIFA 14' -> 'fifa'. Crude, but it links sequels."""
    def key(n):
        main = re.split(r"[:/(]| - ", str(n).lower(), maxsplit=1)[0]
        words = [w for w in TOKEN_RE.sub(" ", main).split() if w not in DROP_WORDS and not w.isdigit()]
        return " ".join(words[:2]) or np.nan
    return name.where(name.notna() & (name.astype(str).str.strip() != "")).map(key, na_action="ignore")


def build_history(df: pd.DataFrame) -> dict:
    """Per key and year: that year's totals and cumulative totals. Needs log_sales and is_hit."""
    df = df.assign(franchise_key=franchise_key(df["name"]))
    hist = {}
    for prefix, col in KEYS.items():
        g = (df.dropna(subset=[col, "year"]).groupby([col, "year"])
             .agg(yn=("log_sales", "size"), ys=("log_sales", "sum"), h=("is_hit", "sum"),
                  mx=("log_sales", "max"))
             .reset_index().sort_values([col, "year"]))
        g["n"], g["s"] = g.groupby(col)["yn"].cumsum(), g.groupby(col)["ys"].cumsum()
        g["h"], g["mx"] = g.groupby(col)["h"].cumsum(), g.groupby(col)["mx"].cummax()
        hist[prefix] = g.rename(columns={col: "key"})
    for col in ["platform", "genre"]:
        hist[f"{col}_year"] = (df.dropna(subset=[col, "year"]).groupby([col, "year"])
                               .agg(sales=("global_sales", "sum"), games=("global_sales", "size"))
                               .reset_index())
    hist["market_year"] = df.dropna(subset=["year"]).groupby("year")["global_sales"].sum()
    return hist


def _asof(table: pd.DataFrame, keys: np.ndarray, years: np.ndarray) -> pd.DataFrame:
    """For each (key, year): the table row of the latest year strictly before `year` (NaN if none)."""
    pos = pd.RangeIndex(len(keys))
    q = pd.DataFrame({"key": keys, "year": years, "row": pos}).dropna(subset=["key", "year"])
    m = pd.merge_asof(q.sort_values("year"), table.sort_values("year").rename(columns={"year": "y_found"})
                      .assign(year=lambda t: t["y_found"]),
                      on="year", by="key", allow_exact_matches=False)
    out = m.set_index("row").reindex(pos)
    out["known"] = np.isin(pos, q["row"])
    return out


def _exact(table: pd.DataFrame, col: str, keys: pd.Series, years: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame({col: keys.to_numpy(), "year": years}).merge(table, on=[col, "year"], how="left")


def add_history(df: pd.DataFrame, hist: dict) -> pd.DataFrame:
    df = df.copy()
    df["franchise_key"] = franchise_key(df["name"]) if "name" in df else np.nan
    year = pd.to_numeric(df["year"], errors="coerce").to_numpy(dtype=float)
    new = {}
    with np.errstate(invalid="ignore", divide="ignore"):
        for prefix, col in KEYS.items():
            keys = df[col].to_numpy(dtype=object)
            m = _asof(hist[prefix], keys, year)
            n = np.where(m["known"], np.nan_to_num(m["n"].to_numpy(dtype=float)), np.nan)  # 0 = none earlier
            has = n > 0
            new[f"{prefix}_prev_games"] = np.log1p(n)  # counts are skewed: use log
            new[f"{prefix}_prev_log_sales"] = np.where(has, m["s"] / n, np.nan)
            new[f"{prefix}_prev_hit_rate"] = np.where(has, m["h"] / n, np.nan)
            new[f"{prefix}_prev_max_log_sales"] = np.where(has, m["mx"], np.nan)
            new[f"{prefix}_last_log_sales"] = np.where(has, m["ys"] / m["yn"], np.nan)  # latest earlier year
            new[f"{prefix}_years_since_last"] = np.where(has, year - m["y_found"], np.nan)
            # Recent form: games in the RECENT_YEARS years before release.
            old = _asof(hist[prefix], keys, year - RECENT_YEARS)
            rn = n - np.nan_to_num(old["n"].to_numpy(dtype=float))
            rs = m["s"].to_numpy(dtype=float) - np.nan_to_num(old["s"].to_numpy(dtype=float))
            new[f"{prefix}_recent_games"] = np.log1p(np.where(m["known"], rn, np.nan))
            new[f"{prefix}_recent_log_sales"] = np.where(rn > 0, rs / rn, np.nan)
        for col in ["platform", "genre"]:
            prev = _exact(hist[f"{col}_year"], col, df[col], year - 1)
            prev2 = _exact(hist[f"{col}_year"], col, df[col], year - 2)
            s1, s2 = prev["sales"].fillna(0).to_numpy(), prev2["sales"].fillna(0).to_numpy()
            new[f"{col}_prev_year_sales"] = np.where(np.isnan(year), np.nan, np.log1p(s1))
            new[f"{col}_prev_year_games"] = np.where(np.isnan(year), np.nan, np.log1p(prev["games"].fillna(0)))
            new[f"{col}_sales_trend"] = np.where(np.isnan(year), np.nan, np.log1p(s1) - np.log1p(s2))
        market = pd.Series(year - 1).map(hist["market_year"]).to_numpy(dtype=float)
        genre_prev = _exact(hist["genre_year"], "genre", df["genre"], year - 1)["sales"].fillna(0).to_numpy()
        new["genre_prev_year_share"] = np.where(market > 0, genre_prev / market, np.nan)
    for k, v in new.items():
        df[k] = np.asarray(v, dtype=float)
    return df
