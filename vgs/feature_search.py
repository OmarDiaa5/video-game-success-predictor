"""Which track-record feature groups help? Title-grouped 5-fold CV on the training split, with the
tuned native-categorical LightGBM (reports/tuning/best.json), averaged over two fold seeds.

Run:  python -m vgs.feature_search      ->  reports/tuning/feature_groups.csv
"""
import json

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import average_precision_score, root_mean_squared_error
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

from . import config as C
from .data import load_clean
from .train import split, title_groups

OUT = C.ROOT / "reports" / "tuning"
BASE = ["year", "critic_score", "critic_count", "n_platforms", "platform_age", "developer_count",
        "franchise_prev_games", "franchise_prev_log_sales", "franchise_prev_hit_rate",
        "publisher_prev_games", "publisher_prev_log_sales", "publisher_prev_hit_rate",
        "developer_prev_games", "developer_prev_log_sales", "platform_prev_year_sales"]
GROUPS = {
    "franchise extras": ["franchise_prev_max_log_sales", "franchise_last_log_sales",
                         "franchise_years_since_last", "franchise_recent_games", "franchise_recent_log_sales"],
    "publisher extras": ["publisher_prev_max_log_sales", "publisher_last_log_sales",
                         "publisher_years_since_last", "publisher_recent_games", "publisher_recent_log_sales"],
    "developer extras": ["developer_prev_hit_rate", "developer_prev_max_log_sales", "developer_last_log_sales",
                         "developer_years_since_last", "developer_recent_games", "developer_recent_log_sales"],
    "market trends": ["platform_prev_year_games", "platform_sales_trend", "genre_prev_year_sales",
                      "genre_prev_year_games", "genre_sales_trend", "genre_prev_year_share"],
}
SEEDS = [C.SEED, 7]


def params(task):
    p = dict(json.loads((OUT / "best.json").read_text())[f"lgbm_native/{task}"]["params"])
    return p | dict(subsample_freq=1, random_state=C.SEED, verbose=-1, n_jobs=8)


def evaluate(tr, titles, num, task):
    X = tr[num + C.BIN_FEATURES + C.CAT_FEATURES].copy()
    for c in C.CAT_FEATURES:
        X[c] = X[c].fillna("Missing").astype(str).astype("category")
    y = (tr["is_hit"] if task == "clf" else tr["log_sales"]).to_numpy()
    scores = []
    for seed in SEEDS:
        cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if task == "clf"
              else GroupKFold(5, shuffle=True, random_state=seed))
        oof = np.zeros(len(y))
        for a, b in cv.split(X, y, titles):
            m = (LGBMClassifier if task == "clf" else LGBMRegressor)(**params(task)).fit(X.iloc[a], y[a])
            oof[b] = m.predict_proba(X.iloc[b])[:, 1] if task == "clf" else m.predict(X.iloc[b])
        scores.append(average_precision_score(y, oof) if task == "clf" else root_mean_squared_error(y, oof))
    return float(np.mean(scores))


def main():
    tr, _ = split(load_clean())
    titles = title_groups(tr).to_numpy()
    sets = {"current (9 history cols)": BASE}
    sets |= {f"+ {g}": BASE + cols for g, cols in GROUPS.items()}
    sets["+ all groups"] = BASE + sum(GROUPS.values(), [])
    rows = []
    for label, num in sets.items():
        r = {"set": label, "n_num": len(num), "pr_auc": evaluate(tr, titles, num, "clf"),
             "rmse_log": evaluate(tr, titles, num, "reg")}
        rows.append(r)
        print(r, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "feature_groups.csv", index=False)


if __name__ == "__main__":
    main()
