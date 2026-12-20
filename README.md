# Video Game Success Predictor

An end-to-end machine learning system: from a messy public dataset to a deployed app.

**Live app:** https://video-game-success-predictor.streamlit.app
A game studio enters what it knows **before release** (platform, genre, publisher, developer,
age rating, critic reviews, release month) and gets three answers:

| Task | Question | Target |
|---|---|---|
| Regression | How many copies will it sell? | `log1p(global sales)` in millions |
| Classification | Will it be a hit? | `is_hit` = at least 1M copies (12.4% of games) |
| Clustering | What kind of game is it? | Market segment (K-Means++, 6 segments) |

Dataset: [Video Game Sales with Ratings](https://www.kaggle.com/datasets/rush4ratio/video-game-sales-with-ratings)
(16,719 games × 16 columns, scraped Dec 2016). Release months are joined from a second VGChartz scrape,
[Video Game Sales 2024](https://www.kaggle.com/datasets/asaniczka/video-game-sales-2024), by title and platform
(93% of games matched; see E10). Download it into `data/external/vgchartz2024/`:
`kaggle datasets download asaniczka/video-game-sales-2024 -p data/external/vgchartz2024 --unzip`.

## Results (held-out test set, 3,253 games, split grouped by title)

All platform versions of a game sit on the same side of the split. A plain random split had put 43% of
test rows next to the same title in training and inflated PR-AUC by about 0.05.

| Regression | RMSE (log) | R² (log) | MAE (millions) |
|---|---|---|---|
| Linear Regression | 0.284 | 0.478 | 0.366 |
| Decision Tree | 0.311 | 0.374 | 0.393 |
| AdaBoost | 0.308 | 0.384 | 0.414 |
| LightGBM (tuned, extra) | 0.240 | 0.628 | 0.308 |
| **Ensemble: LightGBM + XGBoost + CatBoost** (extra, default) | **0.239** | **0.629** | **0.303** |

| Classification | F1 | Precision | Recall | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.579 | 0.521 | 0.652 | 0.893 | 0.633 |
| Decision Tree | 0.505 | 0.463 | 0.556 | 0.842 | 0.493 |
| AdaBoost | 0.519 | 0.546 | 0.494 | 0.885 | 0.583 |
| LightGBM (tuned, extra) | 0.629 | 0.586 | 0.679 | 0.919 | 0.697 |
| Ensemble (extra) | 0.623 | 0.591 | 0.659 | 0.921 | 0.702 |
| LightGBM + sales blend (extra) | 0.642 | 0.601 | 0.689 | 0.924 | 0.713 |
| **Ensemble + sales blend** (extra, default) | **0.646** | **0.620** | **0.674** | **0.924** | **0.711** |

Models are chosen on title-grouped 5-fold CV of the training split; the test set is used once.
Decision thresholds are chosen on out-of-fold training predictions (best F1), never on the test set.
A **sales blend** averages the classifier's hit probability with P(hit | predicted sales): the sales
regressor ranks hits about as well as the classifier, and the two make different mistakes.
Clustering: K-Means++ silhouette 0.33 vs. agglomerative ward 0.30; DBSCAN (extra) labels 22% as noise.

**Time-split check** (`python -m vgs.time_check`): refit on games up to 2012, test on 2013–2016, as the model
would really be used. Hit PR-AUC: Logistic 0.677, LightGBM 0.691, ensemble 0.703, ensemble + sales blend **0.729**
(LightGBM + sales blend 0.734); sales R² (log): Linear 0.435, LightGBM **0.621**. Before the track-record features this check gave PR-AUC 0.545.

## What improved the scores

| Step | CV PR-AUC (hit) | Notes |
|---|---|---|
| Original features, LightGBM grid | 0.617 | E04 "+ engineered features" |
| + track-record history (14 columns) | 0.668 | earlier franchise/publisher/developer sales, strictly before release (`vgs/history.py`) |
| + Optuna tuning, native categories | 0.682 | `python -m vgs.tune` |
| + ensemble with XGBoost and CatBoost | 0.689 | |
| + sales blend | 0.704 | |
| + release month and Q4 flag (E10) | 0.708 | joined from a 2024 VGChartz scrape; also sales RMSE 0.2483 → 0.2462 |

## Data problems we fixed

- `User_Score` mixes numbers with the text `"tbd"` (2,425 rows) → missing.
- About half of critic/user scores, developer and rating are missing → median imputation + missing-indicator flags.
- Publisher `"Unknown"` is a hidden missing value (201 rows).
- Inconsistent ratings: `K-A` is the old name of `E`; `RP` means "rating pending".
- Impossible years: 2017/2020 in a 2016 snapshot, a DS game dated 1985.
- Duplicate (name, platform, year) rows; rows with no name/genre.
- Extremely skewed sales (skew ≈ 17) → log transform.
- 581 publishers / 1,696 developers → rare categories grouped, plus a "publisher size" feature and
  track-record features (how earlier games of the same franchise, publisher and studio sold).

**Leakage policy:** regional sales add up to the target, and user score/count build up after release,
so none of them are inputs. Experiment E04 shows how much they would inflate the scores.

## Experiments (E01–E10)

All supervised experiments use title-grouped 5-fold CV on the training split. Tables and figures are in `reports/experiments/`.

| | Question | Finding |
|---|---|---|
| E01 | Missing values | Median + missing indicator is best on the full data; dropping rows looks better only because it keeps the easy, reviewed half |
| E02 | Outliers | Training on log sales cuts the median error ~33% vs. raw sales |
| E03 | Scaling | Logistic converges ~5× faster; K-Means silhouette 0.21 → 0.30; trees unaffected |
| E04 | Features | Row-level features, now including release month, help (PR-AUC 0.605 → 0.629); track-record history is the big step (0.673); post-release user data would inflate it to 0.702 (leakage) |
| E05 | PCA | 80 components keep 99% of variance but every reduction lowers the scores |
| E06 | Tuning | GridSearchCV: tree PR-AUC +0.25, LightGBM +0.002 (the wide Optuna search in `vgs/tune.py` found more) |
| E07 | Tree vs. AdaBoost | An unlimited tree reaches train PR-AUC 1.00 but CV 0.27. AdaBoost on depth-2 trees reaches CV 0.61 with a 0.06 gap |
| E08 | K-Means init | Over 20 seeds both reach the same best inertia. On these 6 well-separated features, k-means++ gives no gain over random init |
| E09 | K-Means vs. hierarchical | K-Means wins on all 3 indexes for most k (k=6: silhouette 0.34 vs. 0.30). Their agreement is ARI ≈ 0.70 |
| E10 | Release month (`python -m vgs.release_month`) | Tuning had plateaued; the month adds PR-AUC +0.005 on all rows and +0.004 on matched rows only, RMSE 0.2507 → 0.2468. Oct–Nov launches are hits ~16% of the time vs ~10% otherwise. Adopted |

## Bonus challenges

1. **Explainable AI**: SHAP explanation for each prediction plus global importance (`vgs/explain.py`).
2. **Dynamic decision threshold**: the "Threshold lab" page updates precision, recall, F1, the confusion matrix and the PR curve live.
3. **Database integration**: every prediction (app and API) is stored in SQLite (`vgs/db.py`).
4. **REST API**: FastAPI with automatic docs at `/docs` (`api/main.py`).
5. **Docker**: `docker compose up` runs the app and the API.

## Run it

```bash
pip install -r requirements.txt
python -m vgs.train              # clean data, train all models (~20 min, 8 cores)
python -m vgs.time_check         # refit on <=2012, test on 2013-2016 (~5 min)
python -m vgs.tune               # optional: Optuna search for LightGBM/XGBoost/CatBoost (hours)
python -m vgs.experiments        # E01–E09 tables and figures (~15 min)
python -m vgs.release_month      # E10 release-month experiment (~25 min); add `plot` to redraw its figure
streamlit run app/streamlit_app.py
uvicorn api.main:app --port 8000 # API docs at http://localhost:8000/docs
pytest -q
```

Trained models are included in `models/`, so the app runs without retraining.
Other options: `python -m vgs.train --reuse` keeps the tuned models and recomputes the metrics;
`--clustering-only` refits only the segments.

Docker: `docker compose up --build` → app on http://localhost:8501, API on http://localhost:8000.

Try the CSV upload with `samples/games_messy.csv`. It has shuffled and mixed-case columns, an unknown column,
`"tbd"` scores, an unknown platform, a row without a genre and a year of 2030.
The app gives warnings for these problems and does not crash.

## Layout

```
vgs/          config, cleaning (data.py), history (track record), features, models, train, tune,
              feature_search, time_check, experiments, release_month (E10), predict, explain, db
app/          Streamlit app: overview, EDA dashboard, predict, demo games (held-out test games vs real outcome), threshold lab, segments, experiments, history
api/          FastAPI service
models/       trained pipelines + metrics.json + metadata.json
data/raw/     original Kaggle CSV;  data/external/ release dates (2024 scrape);  data/processed/ cleaned data, test set, clustered games
reports/      experiments/ (E01–E10), tuning/ (Optuna trials), technical report, Q&A sheet
samples/      CSVs for the live test (clean, messy, missing required column)
tests/        pytest suite
```
