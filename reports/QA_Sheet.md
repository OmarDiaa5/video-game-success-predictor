# Q&A Sheet: Video Game Success Predictor

Likely discussion questions with short answers from this project's real numbers. All results are on the held-out test set (3,253 games) unless marked CV (5-fold on the training split).

## 1. Data and cleaning

**Q1. What data do you use and how big is it?**

The Kaggle file 'Video Game Sales with Ratings': 16,719 games and 16 columns, scraped in Dec 2016. Sales come from VGChartz and critic scores from Metacritic. After cleaning we keep 16,716 rows. 12.4% of them are hits (at least 1 million copies).

**Q2. Which data problems did you find and fix?**

'tbd' text in User_Score (2,425 rows) became missing. Publisher 'Unknown' (201) became missing. Ratings K-A (old name of E) and RP (pending) were fixed (6 rows). 5 impossible years (2017, 2020 and a DS game dated 1985) became missing. 3 rows without a name/genre or duplicated (name, platform, year) were dropped. Sales are heavily skewed, so we log-transform them.

**Q3. How did you handle missing values?**

About 51% of critic scores, 40% of developers and 40% of ratings are missing. Numeric columns use median imputation plus a missing-indicator flag; categorical columns get an explicit 'Missing' category. All imputers are fitted on the training split only.

**Q4. Why not just drop rows with missing values?**

That would throw away about half of the games and the app could not score any unreviewed game. In E01 dropping rows looks better (PR-AUC 0.675 vs 0.619), but only because the 6,449 remaining rows are the reviewed ones, which are easier to predict (16.7% hits vs 8.4% among unreviewed). It is not a fair comparison.

**Q5. Why do you predict log(sales) and not sales?**

Sales are extremely skewed (skew 17.4; median 0.17M, max 82.53M for Wii Sports). After log1p the skew is 2.8. Linear models fit a roughly bell-shaped target much better. In E02, Linear Regression's median error falls from 0.23M to 0.15M with the log target.

**Q6. What did you do about outliers?**

We kept them. The 1,525 IQR outliers in the training target are real blockbusters, not errors, and the studio cares about them. We tamed them with the log transform. E02 also tried capping at the 99th percentile; log was best for the median error, and capping was as good for the tree's MAE.

## 2. Leakage

**Q7. What is target leakage and where could it happen here?**

Leakage means a model sees information it would not have when making the real prediction. Here the risk is regional sales (NA, EU, JP, Other), which add up to the target, and user score / user count, which pile up after release.

**Q8. Which columns did you remove and why?**

na_sales, eu_sales, jp_sales and other_sales (they sum to global sales; the largest gap is 0.02M, only rounding) and user_score, user_count (collected after launch). They never enter any model, the app or the API.

**Q9. How do you prove leakage would matter?**

E04 adds the user columns on purpose. LightGBM PR-AUC rises from 0.629 to 0.702 and R2 (log) from 0.536 to 0.620. The score looks better but the model would be useless on an unreleased game.

**Q10. Isn't critic score also post-release?**

Mostly no. Many reviews are published at or just before launch, so we treat critic score and count as optional inputs. It is an assumption, though: a studio far from launch may have no score, and the app lets the user leave it empty (the missing-indicator handles that). Only 49% of games have one.

**Q11. How did you avoid leakage inside the pipeline?**

One 80/20 split grouped by title and stratified by hit (13,463 train / 3,253 test): all platform versions of a game stay on one side, and CV folds are grouped the same way. The history features count only years before a game's release. Imputers, scalers, one-hot encoders and publisher_size are fitted inside a Pipeline on training data only. The decision threshold is picked on out-of-fold training predictions, never on the test set.

## 3. Features and preprocessing

**Q12. Which features did you engineer?**

n_platforms (how many platforms the title shipped on), platform_age (year minus console launch year), platform_family, is_handheld, is_franchise (sequel/remaster pattern in the title), developer_count, dev_is_publisher, release_month and a Q4 flag (joined from a second VGChartz scrape, see E10), publisher_size (log of the publisher's game count in the training data), and 14 track-record columns: for the franchise, publisher and lead developer, how many earlier games they had and how those sold (mean log sales, hit rate), plus the platform's sales in the previous year. Only strictly earlier years are counted, so all of it is known on launch day.

**Q13. Did the engineered features actually help?**

A little. In E04 LightGBM PR-AUC goes from 0.605 (raw columns) to 0.629, and R2 (log) from 0.504 to 0.536 with the row-level features: modest. The track-record features are the real gain: PR-AUC 0.673, R2 (log) 0.578.

**Q14. What is publisher_size and why is it leak-free?**

It replaces the publisher name by the log of how many games that publisher has in the training split. It never looks at the target. It is fitted on train only and unseen publishers get 0. It gives the model a 'big vs small publisher' signal without hundreds of one-hot columns.

**Q15. How do you handle the many publishers and developers?**

The one-hot encoder uses min_frequency=20: any category with fewer than 20 training rows is grouped into an 'infrequent' bucket. Unknown categories at prediction time go to the same bucket, so a new publisher never crashes the app. Only the lead developer is kept when a cell lists several.

**Q16. Describe the preprocessing pipeline.**

A ColumnTransformer: numeric columns -> median imputer (with missing flags) -> StandardScaler; publisher -> publisher_size -> scaler; binary flags pass through; categorical columns -> 'Missing' fill -> one-hot. It produces 257 columns. Each model is a Pipeline (preprocessor + estimator), so cross-validation refits the preprocessing on every fold.

## 4. Required models

**Q17. Linear Regression: why is it in the project and how does it do?**

It is the interpretable baseline on log sales. Test RMSE (log) 0.284, R2 0.478, MAE 0.366M. It beats the single tree and AdaBoost, which shows the log target and one-hot features already capture a lot of linear signal.

**Q18. Logistic Regression: setup and result?**

class_weight='balanced', C=0.1 (strong regularisation), scaled inputs. Test F1 0.579, ROC-AUC 0.893, PR-AUC 0.633. It is the best of the three required classifiers and trains in a few seconds.

**Q19. Decision Tree: what did tuning change?**

Grid search chose max_depth=12, min_samples_leaf=50 for classification (test F1 0.505, PR-AUC 0.493). In E06 tuning lifts tree PR-AUC from 0.270 to 0.523, because an unlimited tree memorises the training data.

**Q20. AdaBoost: how does it work and how does it compare?**

It fits many weak trees in turn, each one focusing on the games the previous ones got wrong. Ours uses depth-2 trees, 200 rounds, learning rate 0.5 (classification). Test F1 0.519, PR-AUC 0.583; better than the single tree, slightly behind Logistic Regression.

**Q21. K-Means++: what does it cluster and how did you pick k?**

It clusters all games on six standardised features (log sales, critic score, log critic count, has-reviews flag, year, n_platforms). We searched k=3 to 6 and took the highest silhouette: k=6 (silhouette 0.334). We limited the range so every segment stays nameable. k=7 and 8 score a hair higher but would be harder to explain.

**Q22. What are the six segments?**

Blockbuster (1,094 games, median sales 2.34M, hit rate 96%); Multi-platform title (1,606 games, median sales 0.35M, hit rate 14%); Retro classic (2,522 games, median sales 0.27M, hit rate 19%); Acclaimed mid-seller (3,522 games, median sales 0.24M, hit rate 5%); Poorly reviewed (2,554 games, median sales 0.12M, hit rate 3%); Niche unreviewed release (5,418 games, median sales 0.07M, hit rate 2%). Hit rate is high in 'Blockbuster' partly by construction, since sales is a clustering feature.

**Q23. Hierarchical clustering: what did you compare?**

Agglomerative clustering with ward, complete and average linkage on a 5,000-game sample (it needs O(n^2) memory). Ward silhouette 0.297, complete 0.160, average 0.251, versus K-Means++ 0.334. Complete and average create tiny clusters (sizes such as 1, 6 and 19) so only ward is usable.

**Q24. LightGBM: why is it the best?**

Boosted trees capture interactions (platform x year x critic score) and cope with sparse one-hot columns and missing values. Test R2 (log) 0.628 vs 0.478 for Linear Regression, MAE 0.308M vs 0.366M; classification F1 0.629, PR-AUC 0.697, ROC-AUC 0.919. It is our 'extra algorithm' for the supervised tasks.

**Q25. DBSCAN: what did it show?**

On the same 5,000-game sample (eps 0.8, min_samples 15) it found 4 dense clusters and labelled 22% of games as noise. Silhouette on the non-noise points is 0.294. Game data has no clear density gaps, so DBSCAN is less useful than K-Means for naming market segments. It is our extra clustering algorithm.

## 5. Metrics and evaluation

**Q26. Why is accuracy misleading for the hit classifier?**

Only 12.4% of games are hits. A model that always says 'not a hit' is 87.5% accurate on the test set and finds zero hits. LightGBM's accuracy is 90.0%, so accuracy barely separates a useless model from a good one. We use precision, recall, F1 and PR-AUC.

**Q27. PR-AUC or ROC-AUC, and why report both?**

PR-AUC focuses on the rare positive class, so it is the stricter metric and our tuning target (0.697 for LightGBM). ROC-AUC (0.919) is easier to read (1.0 perfect, 0.5 random) but looks flattering with 12% positives.

**Q28. How was the decision threshold chosen?**

We take the threshold with the best F1 on out-of-fold training predictions (LightGBM 0.602). The test set is not used for that choice. The Threshold lab page lets a user move it and see precision/recall trade off live.

**Q29. Read the LightGBM confusion matrix.**

On 3,253 test games (405 real hits): 275 hits found (TP), 130 missed (FN), 194 false alarms (FP), 2,654 correct non-hits (TN). Precision 0.586, recall 0.679. (Reconstructed from the saved precision and recall.)

**Q30. What do the regression metrics mean in plain words?**

RMSE and R2 are on log sales, which is the scale the models are trained on. MAE in millions is the one a business reads: LightGBM is off by 0.308M copies on average, against 0.45M if we always guessed the median. The log-scale MAE of 0.151 means a typical game is off by roughly 16%.

**Q31. Are the test results trustworthy?**

Mostly. The test set was never used for tuning or thresholds, and the CV scores on the training data agree with it (LightGBM PR-AUC 0.684 CV vs 0.697 test). The split is grouped by title, so a game's ports never help predict it; a plain random split had put 43% of test rows next to their own title in training and inflated PR-AUC by about 0.05. A stricter time split (train up to 2012, test 2013-2016) gives hit PR-AUC 0.729 for the best model, so the scores hold on future games. Caveats: no confidence intervals.

## 6. Experiments E01-E10

**Q32. E01 Missing values: what did you compare and what won?**

Drop rows, mean, median, median + indicator, and KNN imputation. Median + indicator is best on the full data (PR-AUC 0.619, RMSE 0.286); the gaps between the simple imputers are tiny. KNN is the slowest (53s) and worst. Dropping rows scores higher on PR-AUC (0.675) only because it evaluates the easier reviewed half; its regression RMSE is worse (0.306).

**Q33. E02 Outliers: what is the result?**

Training on log1p(sales) cuts Linear Regression's MAE from 0.471M to 0.379M and its median error from 0.23M to 0.15M. RMSE in millions does not improve, because the few huge hits dominate it. For the tree, capping at the 99th percentile gave a similar MAE. Outliers are real, so we transform rather than delete.

**Q34. E03 Scaling: who needs it?**

Logistic Regression needs it for speed: 27s without scaling vs 5.0s standardised, with PR-AUC about the same. K-Means needs it for quality: silhouette 0.208 unscaled vs 0.304 standardised (year in the thousands would dominate). The tree is unaffected (PR-AUC 0.435 for every scaler). We use StandardScaler.

**Q35. E04 Features: what did it show?**

Four sets with LightGBM and Logistic: raw columns (PR-AUC 0.605), plus engineered features (0.629), plus track-record history (0.673), plus post-release user data (0.702). Row-level engineering helps a little; the history features are the biggest honest gain. The last row is leakage on purpose, to show why the policy exists.

**Q36. E05 PCA: did dimensionality reduction help?**

No. 80 components keep 98.9% of the variance, but Logistic PR-AUC still drops from 0.619 to 0.611, and with 5 components it falls to 0.484. The 257 columns are mostly sparse one-hots, which are cheap, so PCA only loses information. We do not use it in the final models.

**Q37. E06 Tuning: what changed with GridSearchCV?**

Decision Tree PR-AUC 0.270 -> 0.523 (+0.253); LightGBM 0.673 -> 0.675 (+0.002). Tuning matters most for high-variance models. The best CV score from a grid is slightly optimistic because the folds were used to pick it.

**Q38. E07 Decision Tree vs AdaBoost: what is the point?**

It shows overfitting. An unlimited tree has train PR-AUC 1.000 but CV 0.270 (gap 0.73). The best single tree (depth 6) reaches CV 0.442. AdaBoost on depth-2 trees with 400 rounds reaches CV 0.611 with a gap of only 0.06. Boosting many weak trees generalises far better than one deep tree.

**Q39. E08 K-Means init: did k-means++ beat random?**

Not on our data. Over 20 seeds (k=5, one init each) mean inertia was 48,227 for k-means++ and 47,953 for random, with the same best value (47,275) and the same iterations (about 21). The six features form well-separated groups, so random starts also land well. k-means++ is still the safe default and is what the final model uses.

**Q40. E09 K-Means vs hierarchical: who wins?**

K-Means has the better Calinski-Harabasz in 7 of 7 values of k, the better silhouette in 6 and the better Davies-Bouldin in 6. At k=6: silhouette 0.335 vs 0.300. The two agree moderately (adjusted Rand index 0.70 at k=6). Hierarchical clustering gives a dendrogram and needs no k in advance, but costs O(n^2) memory, so we ran it on a sample.

**Q41. E10 Release month: where did it come from and did it help?**

The original file has only the year, so we joined release dates from a 2024 VGChartz scrape on Kaggle by title and platform. 93% of games matched, hits and non-hits at almost the same rate. On grouped CV, LightGBM PR-AUC went from 0.682 to 0.687, and on matched rows only from 0.687 to 0.691, so the gain is the month itself. October-November launches are hits 16.0% of the time vs 10.5% otherwise. Tuning had stopped helping; new information did.

**Q42. Is the release month leakage?**

No. A studio knows its launch month before release, and it is entered in the app as an input. A flag for 'a date was found' added nothing, so the model is not learning from which games are better documented.

## 7. App, API and deployment

**Q43. What does the app do?**

A Streamlit app with seven pages: Overview (cleaning report, leakage policy, test metrics), EDA dashboard (plotly charts with filters), Predict (manual form or CSV upload, model selection, SHAP explanation, CSV download), Threshold lab, Segments, Experiments, and History.

**Q44. Where is it deployed?**

On Streamlit Community Cloud at https://video-game-success-predictor.streamlit.app, built from the public GitHub repository OmarDiaa5/video-game-success-predictor with Python 3.13 and the pinned requirements. The trained models are in the repository, so nothing is retrained on the server, and every push to main redeploys the app. The API and Docker setup run locally.

**Q45. How does it cope with messy CSV files?**

The same clean() and engineer() functions used in training run on the upload. Column order and case do not matter, unknown columns are ignored, 'tbd' and text in numeric fields become missing, unknown categories go to the infrequent bucket, and a year of 2030 becomes missing. Each problem produces a warning, and only a row missing platform or genre is skipped. samples/games_messy.csv demonstrates this.

**Q46. What endpoints does the API have?**

FastAPI: GET /health, GET /models (available models, best model, thresholds), POST /predict (JSON list of games, optional model names and threshold), POST /predict/csv (file upload). Docs are at /docs. Bad input returns 422; missing model files return 503.

**Q47. What is stored in SQLite and why?**

Every prediction from the app or API: timestamp, source (app-manual, app-csv or api), inputs as JSON, predicted sales, hit probability, decision, segment, models and threshold. The History page reads it and can export it. The database path comes from VGS_DB_FILE.

**Q48. Does the Docker setup work?**

A Dockerfile (python 3.13-slim) and docker-compose.yml start the app on port 8501 and the API on port 8000 with a shared volume for the database. Docker is not installed on our development machine, so the images were not built or tested locally; the files are provided but untested.

**Q49. How is the code tested?**

pytest covers cleaning fixes, impossible years, feature engineering, clean and messy sample predictions, the missing-required-column error, and the API endpoints (health, models, predict, CSV, 422).

## 8. Bonus challenges and limitations

**Q50. Which bonus challenges did you do?**

Five: SHAP explanations (per prediction and global), dynamic decision threshold, SQLite database, REST API, and Docker. The brief needs three, so one failing would not cost the bonus.

**Q51. How does the SHAP explanation work?**

For LightGBM and Decision Tree we use shap.TreeExplainer; for linear models shap.LinearExplainer with a 200-game background sample; for AdaBoost the slower, model-agnostic KernelExplainer. The app shows green bars for features pushing the prediction up and red bars for those pushing it down, for both the sales estimate (log units) and the hit score.

**Q52. What does the Threshold lab show?**

A slider for the hit threshold. Precision, recall, F1, the confusion matrix and the precision-recall curve update live on the test set. Lower threshold: more hits found, more false alarms. Higher: fewer, more reliable calls.

**Q53. What are the main limitations?**

The data is a Dec 2016 snapshot. Sales are physical retail estimates from VGChartz, so digital and mobile games are missing. Critic score exists for only about half the games. n_platforms counts later ports, a slight look-ahead. The split is grouped by title, but a sequel can still be tested after its earlier entries trained the model; that is realistic for a studio planning a sequel. The hit cutoff of 1M is a choice, and segments describe the market rather than predict it.

**Q54. What would you do next?**

Report a time-based split (train on older years, test on the newest), add recent data including digital sales, calibrate the probabilities, add prediction intervals (quantile regression), and test the Docker images on a machine with Docker.
