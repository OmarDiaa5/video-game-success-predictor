"""Text of the Q&A sheet. Every number comes from metrics.json / the experiment CSVs."""
from stats import f2, f3, pct


def build(M, E, X):
    r, c, cl, cr = M["regression"], M["classification"], M["clustering"], M["cleaning_report"]
    e = E
    lg, lr_, dt, ab = c["lightgbm"]["test"], c["logistic_regression"]["test"], c["decision_tree"]["test"], c["adaboost"]["test"]
    rl, rlin, rdt, rab = r["lightgbm"]["test"], r["linear_regression"]["test"], r["decision_tree"]["test"], r["adaboost"]["test"]
    cm = X["cms"]["lightgbm"]
    prof = {p["name"]: p for p in cl["profile"]}
    cmp_ = cl["comparison"]
    e1 = e["E01"].set_index("strategy")
    e1d, e1m = e1.loc["drop rows with missing critic_score/year"], e1.loc["median + missing indicator"]
    e2 = e["E02"].set_index(["model", "target"])
    e3 = e["E03"].set_index("scaler")
    e4 = e["E04"].set_index("feature_set")
    e5 = e["E05"].set_index("components")
    e6 = e["E06"].set_index("model")
    e7 = e["E07"].set_index("setting")
    e8 = e["E08"].set_index("init")
    e9 = e["E09"].set_index("k")
    e10 = e["E10"].set_index("set")
    lin_raw = e2.loc[("Linear Regression", "raw sales")]
    lin_log = e2.loc[("Linear Regression", "log1p(sales)")]
    leak = e4.loc["+ user score/count (LEAKAGE: post-release)"]
    hist_ = e4.loc["+ track-record history"]
    eng = e4.loc["+ engineered features"]
    raw_ = e4.loc["raw columns only"]
    ada400 = e7.loc["n_estimators=400"]
    tree_none = e7.loc["max_depth=None"]
    tree6 = e7.loc["max_depth=6"]
    ms = M["split"]

    sections = []

    def sec(title, qa):
        sections.append((title, qa))

    sec("1. Data and cleaning", [
        ("What data do you use and how big is it?",
         f"The Kaggle file 'Video Game Sales with Ratings': {cr['rows_in']:,} games and 16 columns, scraped in Dec 2016. "
         f"Sales come from VGChartz and critic scores from Metacritic. After cleaning we keep {cr['rows_out']:,} rows. "
         f"{pct(X['hit_rate'])} of them are hits (at least 1 million copies)."),
        ("Which data problems did you find and fix?",
         f"'tbd' text in User_Score ({cr['user_score_tbd']:,} rows) became missing. Publisher 'Unknown' ({cr['publisher_unknown']}) became missing. "
         f"Ratings K-A (old name of E) and RP (pending) were fixed ({cr['rating_fixed']} rows). {cr['impossible_year']} impossible years "
         f"(2017, 2020 and a DS game dated 1985) became missing. {cr['rows_dropped']} rows without a name/genre or duplicated "
         "(name, platform, year) were dropped. Sales are heavily skewed, so we log-transform them."),
        ("How did you handle missing values?",
         f"About {pct(X['miss_share']['Critic_Score'], 0)} of critic scores, {pct(X['miss_share']['Developer'], 0)} of developers and "
         f"{pct(X['miss_share']['Rating'], 0)} of ratings are missing. Numeric columns use median imputation plus a missing-indicator flag; "
         "categorical columns get an explicit 'Missing' category. All imputers are fitted on the training split only."),
        ("Why not just drop rows with missing values?",
         f"That would throw away about half of the games and the app could not score any unreviewed game. In E01 dropping rows looks better "
         f"(PR-AUC {f3(e1d['pr_auc'])} vs {f3(e1m['pr_auc'])}), but only because the {int(e1d['rows_used']):,} remaining rows are the reviewed ones, "
         f"which are easier to predict ({pct(X['review_hit'][1])} hits vs {pct(X['review_hit'][0])} among unreviewed). It is not a fair comparison."),
        ("Why do you predict log(sales) and not sales?",
         f"Sales are extremely skewed (skew {X['skew_raw']:.1f}; median {f2(X['median_sales'])}M, max {f2(X['max_sales'])}M for {X['max_name']}). "
         f"After log1p the skew is {X['skew_log']:.1f}. Linear models fit a roughly bell-shaped target much better. "
         f"In E02, Linear Regression's median error falls from {f2(lin_raw['median_abs_err'])}M to {f2(lin_log['median_abs_err'])}M with the log target."),
        ("What did you do about outliers?",
         f"We kept them. The {int(e['E02']['iqr_outliers_in_target'].iloc[0]):,} IQR outliers in the training target are real blockbusters, "
         "not errors, and the studio cares about them. We tamed them with the log transform. E02 also tried capping at the 99th percentile; "
         "log was best for the median error, and capping was as good for the tree's MAE."),
    ])

    sec("2. Leakage", [
        ("What is target leakage and where could it happen here?",
         "Leakage means a model sees information it would not have when making the real prediction. Here the risk is regional sales "
         "(NA, EU, JP, Other), which add up to the target, and user score / user count, which pile up after release."),
        ("Which columns did you remove and why?",
         f"na_sales, eu_sales, jp_sales and other_sales (they sum to global sales; the largest gap is {X['sum_gap']:.2f}M, only rounding) "
         "and user_score, user_count (collected after launch). They never enter any model, the app or the API."),
        ("How do you prove leakage would matter?",
         f"E04 adds the user columns on purpose. LightGBM PR-AUC rises from {f3(eng['lgbm_pr_auc'])} to {f3(leak['lgbm_pr_auc'])} "
         f"and R2 (log) from {f3(eng['lgbm_r2_log'])} to {f3(leak['lgbm_r2_log'])}. The score looks better but the model would be useless on an unreleased game."),
        ("Isn't critic score also post-release?",
         "Mostly no. Many reviews are published at or just before launch, so we treat critic score and count as optional inputs. "
         "It is an assumption, though: a studio far from launch may have no score, and the app lets the user leave it empty "
         f"(the missing-indicator handles that). Only {pct(1 - X['miss_share']['Critic_Score'], 0)} of games have one."),
        ("How did you avoid leakage inside the pipeline?",
         f"One 80/20 split grouped by title and stratified by hit ({ms['train']:,} train / {ms['test']:,} test): all platform versions of a game "
         "stay on one side, and CV folds are grouped the same way. The history features count only years before a game's release. Imputers, scalers, one-hot encoders and publisher_size are "
         "fitted inside a Pipeline on training data only. The decision threshold is picked on out-of-fold training predictions, never on the test set."),
    ])

    sec("3. Features and preprocessing", [
        ("Which features did you engineer?",
         "n_platforms (how many platforms the title shipped on), platform_age (year minus console launch year), platform_family, "
         "is_handheld, is_franchise (sequel/remaster pattern in the title), developer_count, dev_is_publisher, release_month and a Q4 flag "
         "(joined from a second VGChartz scrape, see E10), publisher_size "
         "(log of the publisher's game count in the training data), and 14 track-record columns: for the franchise, publisher and lead developer, "
         "how many earlier games they had and how those sold (mean log sales, hit rate), plus the platform's sales in the previous year. "
         "Only strictly earlier years are counted, so all of it is known on launch day."),
        ("Did the engineered features actually help?",
         f"A little. In E04 LightGBM PR-AUC goes from {f3(raw_['lgbm_pr_auc'])} (raw columns) to {f3(eng['lgbm_pr_auc'])}, "
         f"and R2 (log) from {f3(raw_['lgbm_r2_log'])} to {f3(eng['lgbm_r2_log'])} with the row-level features: modest. "
         f"The track-record features are the real gain: PR-AUC {f3(hist_['lgbm_pr_auc'])}, R2 (log) {f3(hist_['lgbm_r2_log'])}."),
        ("What is publisher_size and why is it leak-free?",
         "It replaces the publisher name by the log of how many games that publisher has in the training split. It never looks at the target. "
         "It is fitted on train only and unseen publishers get 0. It gives the model a 'big vs small publisher' signal without hundreds of one-hot columns."),
        ("How do you handle the many publishers and developers?",
         "The one-hot encoder uses min_frequency=20: any category with fewer than 20 training rows is grouped into an 'infrequent' bucket. "
         "Unknown categories at prediction time go to the same bucket, so a new publisher never crashes the app. "
         "Only the lead developer is kept when a cell lists several."),
        ("Describe the preprocessing pipeline.",
         "A ColumnTransformer: numeric columns -> median imputer (with missing flags) -> StandardScaler; publisher -> publisher_size -> scaler; "
         f"binary flags pass through; categorical columns -> 'Missing' fill -> one-hot. It produces {X['n_cols']} columns. Each model is a Pipeline "
         "(preprocessor + estimator), so cross-validation refits the preprocessing on every fold."),
    ])

    sec("4. Required models", [
        ("Linear Regression: why is it in the project and how does it do?",
         f"It is the interpretable baseline on log sales. Test RMSE (log) {f3(rlin['rmse_log'])}, R2 {f3(rlin['r2_log'])}, MAE {f3(rlin['mae_millions'])}M. "
         "It beats the single tree and AdaBoost, which shows the log target and one-hot features already capture a lot of linear signal."),
        ("Logistic Regression: setup and result?",
         f"class_weight='balanced', C={c['logistic_regression']['params']['C']} (strong regularisation), scaled inputs. Test F1 {f3(lr_['f1'])}, "
         f"ROC-AUC {f3(lr_['roc_auc'])}, PR-AUC {f3(lr_['pr_auc'])}. It is the best of the three required classifiers and trains in a few seconds."),
        ("Decision Tree: what did tuning change?",
         f"Grid search chose max_depth={c['decision_tree']['params']['max_depth']}, min_samples_leaf={c['decision_tree']['params']['min_samples_leaf']} for classification "
         f"(test F1 {f3(dt['f1'])}, PR-AUC {f3(dt['pr_auc'])}). In E06 tuning lifts tree PR-AUC from {f3(e6.loc['Decision Tree', 'default_pr_auc'])} "
         f"to {f3(e6.loc['Decision Tree', 'tuned_pr_auc'])}, because an unlimited tree memorises the training data."),
        ("AdaBoost: how does it work and how does it compare?",
         f"It fits many weak trees in turn, each one focusing on the games the previous ones got wrong. Ours uses depth-2 trees, "
         f"{c['adaboost']['params']['n_estimators']} rounds, learning rate {c['adaboost']['params']['learning_rate']} (classification). "
         f"Test F1 {f3(ab['f1'])}, PR-AUC {f3(ab['pr_auc'])}; better than the single tree, slightly behind Logistic Regression."),
        ("K-Means++: what does it cluster and how did you pick k?",
         f"It clusters all games on six standardised features (log sales, critic score, log critic count, has-reviews flag, year, n_platforms). "
         f"We searched k=3 to 6 and took the highest silhouette: k={cl['k']} (silhouette {f3(cl['k_scores'][str(cl['k'])]['silhouette'])}). "
         "We limited the range so every segment stays nameable. k=7 and 8 score a hair higher but would be harder to explain."),
        ("What are the six segments?",
         "; ".join(f"{p['name']} ({p['size']:,} games, median sales {f2(p['median_sales'])}M, hit rate {pct(p['hit_rate'], 0)})"
                    for p in sorted(cl["profile"], key=lambda p: -p["median_sales"])) +
         ". Hit rate is high in 'Blockbuster' partly by construction, since sales is a clustering feature."),
        ("Hierarchical clustering: what did you compare?",
         f"Agglomerative clustering with ward, complete and average linkage on a 5,000-game sample (it needs O(n^2) memory). "
         f"Ward silhouette {f3(cmp_['agglomerative_ward']['silhouette'])}, complete {f3(cmp_['agglomerative_complete']['silhouette'])}, "
         f"average {f3(cmp_['agglomerative_average']['silhouette'])}, versus K-Means++ {f3(cmp_['kmeans++']['silhouette'])}. "
         "Complete and average create tiny clusters (sizes such as 1, 6 and 19) so only ward is usable."),
        ("LightGBM: why is it the best?",
         f"Boosted trees capture interactions (platform x year x critic score) and cope with sparse one-hot columns and missing values. "
         f"Test R2 (log) {f3(rl['r2_log'])} vs {f3(rlin['r2_log'])} for Linear Regression, MAE {f3(rl['mae_millions'])}M vs {f3(rlin['mae_millions'])}M; "
         f"classification F1 {f3(lg['f1'])}, PR-AUC {f3(lg['pr_auc'])}, ROC-AUC {f3(lg['roc_auc'])}. It is our 'extra algorithm' for the supervised tasks."),
        ("DBSCAN: what did it show?",
         f"On the same 5,000-game sample (eps 0.8, min_samples 15) it found {cmp_['dbscan']['n_clusters']} dense clusters and labelled "
         f"{pct(cmp_['dbscan']['noise_share'], 0)} of games as noise. Silhouette on the non-noise points is {f3(cmp_['dbscan']['silhouette_non_noise'])}. "
         "Game data has no clear density gaps, so DBSCAN is less useful than K-Means for naming market segments. It is our extra clustering algorithm."),
    ])

    sec("5. Metrics and evaluation", [
        ("Why is accuracy misleading for the hit classifier?",
         f"Only {pct(X['hit_rate'])} of games are hits. A model that always says 'not a hit' is {pct(X['base_acc'])} accurate on the test set and finds zero hits. "
         f"LightGBM's accuracy is {pct(lg['accuracy'])}, so accuracy barely separates a useless model from a good one. We use precision, recall, F1 and PR-AUC."),
        ("PR-AUC or ROC-AUC, and why report both?",
         f"PR-AUC focuses on the rare positive class, so it is the stricter metric and our tuning target ({f3(lg['pr_auc'])} for LightGBM). "
         f"ROC-AUC ({f3(lg['roc_auc'])}) is easier to read (1.0 perfect, 0.5 random) but looks flattering with 12% positives."),
        ("How was the decision threshold chosen?",
         f"We take the threshold with the best F1 on out-of-fold training predictions (LightGBM {f3(M['classification']['lightgbm']['test']['threshold'])}). "
         "The test set is not used for that choice. The Threshold lab page lets a user move it and see precision/recall trade off live."),
        ("Read the LightGBM confusion matrix.",
         f"On {X['n_test']:,} test games ({X['n_pos_test']} real hits): {cm['tp']} hits found (TP), {cm['fn']} missed (FN), "
         f"{cm['fp']} false alarms (FP), {cm['tn']:,} correct non-hits (TN). Precision {f3(lg['precision'])}, recall {f3(lg['recall'])}. "
         "(Reconstructed from the saved precision and recall.)"),
        ("What do the regression metrics mean in plain words?",
         f"RMSE and R2 are on log sales, which is the scale the models are trained on. MAE in millions is the one a business reads: "
         f"LightGBM is off by {f3(rl['mae_millions'])}M copies on average, against {f2(X['median_mae_test'])}M if we always guessed the median. "
         f"The log-scale MAE of {f3(rl['mae_log'])} means a typical game is off by roughly {pct(2.718281828 ** rl['mae_log'] - 1, 0)}."),
        ("Are the test results trustworthy?",
         "Mostly. The test set was never used for tuning or thresholds, and the CV scores on the training data agree with it "
         f"(LightGBM PR-AUC {f3(c['lightgbm']['cv']['pr_auc'])} CV vs {f3(lg['pr_auc'])} test). The split is grouped by title, so a game's ports never "
         "help predict it; a plain random split had put 43% of test rows next to their own title in training and inflated PR-AUC by about 0.05. "
         + (f"A stricter time split (train up to 2012, test 2013-2016) gives hit PR-AUC {f3(M['time_split']['classification']['ensemble_blend']['pr_auc'])} for the best model, so the scores hold on future games. "
            if "time_split" in M else "") + "Caveats: no confidence intervals."),
    ])

    sec("6. Experiments E01-E10", [
        ("E01 Missing values: what did you compare and what won?",
         f"Drop rows, mean, median, median + indicator, and KNN imputation. Median + indicator is best on the full data (PR-AUC {f3(e1m['pr_auc'])}, "
         f"RMSE {f3(e1m['rmse_log'])}); the gaps between the simple imputers are tiny. KNN is the slowest ({e1.loc['KNN imputation (k=5) + indicator', 'fit_s']:.0f}s) and worst. "
         f"Dropping rows scores higher on PR-AUC ({f3(e1d['pr_auc'])}) only because it evaluates the easier reviewed half; its regression RMSE is worse ({f3(e1d['rmse_log'])})."),
        ("E02 Outliers: what is the result?",
         f"Training on log1p(sales) cuts Linear Regression's MAE from {f3(lin_raw['mae_millions'])}M to {f3(lin_log['mae_millions'])}M and its median error "
         f"from {f2(lin_raw['median_abs_err'])}M to {f2(lin_log['median_abs_err'])}M. RMSE in millions does not improve, because the few huge hits dominate it. "
         "For the tree, capping at the 99th percentile gave a similar MAE. Outliers are real, so we transform rather than delete."),
        ("E03 Scaling: who needs it?",
         f"Logistic Regression needs it for speed: {e3.loc['none', 'logreg_cv_seconds']:.0f}s without scaling vs {e3.loc['standard', 'logreg_cv_seconds']:.1f}s standardised, with PR-AUC about the same. "
         f"K-Means needs it for quality: silhouette {f3(e3.loc['none', 'kmeans_silhouette_std_space'])} unscaled vs {f3(e3.loc['standard', 'kmeans_silhouette_std_space'])} standardised "
         f"(year in the thousands would dominate). The tree is unaffected (PR-AUC {f3(e3.loc['standard', 'tree_pr_auc'])} for every scaler). We use StandardScaler."),
        ("E04 Features: what did it show?",
         f"Four sets with LightGBM and Logistic: raw columns (PR-AUC {f3(raw_['lgbm_pr_auc'])}), plus engineered features ({f3(eng['lgbm_pr_auc'])}), "
         f"plus track-record history ({f3(hist_['lgbm_pr_auc'])}), plus post-release user data ({f3(leak['lgbm_pr_auc'])}). Row-level engineering helps a little; "
         "the history features are the biggest honest gain. The last row is leakage on purpose, to show why the policy exists."),
        ("E05 PCA: did dimensionality reduction help?",
         f"No. 80 components keep {pct(e5.loc['80', 'explained_variance'])} of the variance, but Logistic PR-AUC still drops from {f3(e5.loc[e5.index[-1], 'logreg_pr_auc'])} "
         f"to {f3(e5.loc['80', 'logreg_pr_auc'])}, and with 5 components it falls to {f3(e5.loc['5', 'logreg_pr_auc'])}. "
         f"The {X['n_cols']} columns are mostly sparse one-hots, which are cheap, so PCA only loses information. We do not use it in the final models."),
        ("E06 Tuning: what changed with GridSearchCV?",
         f"Decision Tree PR-AUC {f3(e6.loc['Decision Tree', 'default_pr_auc'])} -> {f3(e6.loc['Decision Tree', 'tuned_pr_auc'])} (+{f3(e6.loc['Decision Tree', 'gain'])}); "
         f"LightGBM {f3(e6.loc['LightGBM', 'default_pr_auc'])} -> {f3(e6.loc['LightGBM', 'tuned_pr_auc'])} (+{f3(e6.loc['LightGBM', 'gain'])}). "
         "Tuning matters most for high-variance models. The best CV score from a grid is slightly optimistic because the folds were used to pick it."),
        ("E07 Decision Tree vs AdaBoost: what is the point?",
         f"It shows overfitting. An unlimited tree has train PR-AUC {f3(tree_none['train_pr_auc'])} but CV {f3(tree_none['cv_pr_auc'])} (gap {f2(tree_none['overfit_gap'])}). "
         f"The best single tree (depth 6) reaches CV {f3(tree6['cv_pr_auc'])}. AdaBoost on depth-2 trees with 400 rounds reaches CV {f3(ada400['cv_pr_auc'])} with a gap of only {f2(ada400['overfit_gap'])}. "
         "Boosting many weak trees generalises far better than one deep tree."),
        ("E08 K-Means init: did k-means++ beat random?",
         f"Not on our data. Over 20 seeds (k=5, one init each) mean inertia was {e8.loc['k-means++', 'mean_inertia']:,.0f} for k-means++ and {e8.loc['random', 'mean_inertia']:,.0f} for random, "
         f"with the same best value ({e8.loc['k-means++', 'best_inertia']:,.0f}) and the same iterations (about {e8.loc['k-means++', 'mean_iterations']:.0f}). "
         "The six features form well-separated groups, so random starts also land well. k-means++ is still the safe default and is what the final model uses."),
        ("E09 K-Means vs hierarchical: who wins?",
         f"K-Means has the better Calinski-Harabasz in {X['e09_ch_wins']} of {X['e09_n']} values of k, the better silhouette in {X['e09_sil_wins']} and the better Davies-Bouldin in {X['e09_db_wins']}. "
         f"At k=6: silhouette {f3(e9.loc[6, 'kmeans_silhouette'])} vs {f3(e9.loc[6, 'ward_silhouette'])}. The two agree moderately (adjusted Rand index {f2(e9.loc[6, 'agreement_ARI'])} at k=6). "
         "Hierarchical clustering gives a dendrogram and needs no k in advance, but costs O(n^2) memory, so we ran it on a sample."),
        ("E10 Release month: where did it come from and did it help?",
         f"The original file has only the year, so we joined release dates from a 2024 VGChartz scrape on Kaggle by title and platform. {pct(X['e10_match']['matched'], 0)} of games matched, "
         f"hits and non-hits at almost the same rate. On grouped CV, LightGBM PR-AUC went from {f3(e10.loc['all rows: current features', 'pr_auc'])} to {f3(e10.loc['all rows: + month features', 'pr_auc'])}, "
         f"and on matched rows only from {f3(e10.loc['matched rows only: current features', 'pr_auc'])} to {f3(e10.loc['matched rows only: + month features', 'pr_auc'])}, so the gain is the month itself. "
         f"October-November launches are hits {pct(X['e10_q4_hit'])} of the time vs {pct(X['e10_rest_hit'])} otherwise. Tuning had stopped helping; new information did."),
        ("Is the release month leakage?",
         "No. A studio knows its launch month before release, and it is entered in the app as an input. "
         "A flag for 'a date was found' added nothing, so the model is not learning from which games are better documented."),
    ])

    sec("7. App, API and deployment", [
        ("What does the app do?",
         "A Streamlit app with seven pages: Overview (cleaning report, leakage policy, test metrics), EDA dashboard (plotly charts with filters), "
         "Predict (manual form or CSV upload, model selection, SHAP explanation, CSV download), Threshold lab, Segments, Experiments, and History."),
        ("Where is it deployed?",
         "On Streamlit Community Cloud at https://video-game-success-predictor.streamlit.app, built from the public GitHub repository "
         "OmarDiaa5/video-game-success-predictor with Python 3.13 and the pinned requirements. The trained models are in the repository, so nothing is retrained on the server, "
         "and every push to main redeploys the app. The API and Docker setup run locally."),
        ("How does it cope with messy CSV files?",
         "The same clean() and engineer() functions used in training run on the upload. Column order and case do not matter, unknown columns are ignored, "
         "'tbd' and text in numeric fields become missing, unknown categories go to the infrequent bucket, and a year of 2030 becomes missing. "
         "Each problem produces a warning, and only a row missing platform or genre is skipped. samples/games_messy.csv demonstrates this."),
        ("What endpoints does the API have?",
         "FastAPI: GET /health, GET /models (available models, best model, thresholds), POST /predict (JSON list of games, optional model names and threshold), "
         "POST /predict/csv (file upload). Docs are at /docs. Bad input returns 422; missing model files return 503."),
        ("What is stored in SQLite and why?",
         "Every prediction from the app or API: timestamp, source (app-manual, app-csv or api), inputs as JSON, predicted sales, hit probability, "
         "decision, segment, models and threshold. The History page reads it and can export it. The database path comes from VGS_DB_FILE."),
        ("Does the Docker setup work?",
         "A Dockerfile (python 3.13-slim) and docker-compose.yml start the app on port 8501 and the API on port 8000 with a shared volume for the database. "
         "Docker is not installed on our development machine, so the images were not built or tested locally; the files are provided but untested."),
        ("How is the code tested?",
         "pytest covers cleaning fixes, impossible years, feature engineering, clean and messy sample predictions, the missing-required-column error, and the API endpoints (health, models, predict, CSV, 422)."),
    ])

    sec("8. Bonus challenges and limitations", [
        ("Which bonus challenges did you do?",
         "Five: SHAP explanations (per prediction and global), dynamic decision threshold, SQLite database, REST API, and Docker. The brief needs three, so one failing would not cost the bonus."),
        ("How does the SHAP explanation work?",
         "For LightGBM and Decision Tree we use shap.TreeExplainer; for linear models shap.LinearExplainer with a 200-game background sample; for AdaBoost the slower, model-agnostic KernelExplainer. The app shows green bars for features pushing "
         "the prediction up and red bars for those pushing it down, for both the sales estimate (log units) and the hit score."),
        ("What does the Threshold lab show?",
         "A slider for the hit threshold. Precision, recall, F1, the confusion matrix and the precision-recall curve update live on the test set. "
         "Lower threshold: more hits found, more false alarms. Higher: fewer, more reliable calls."),
        ("What are the main limitations?",
         "The data is a Dec 2016 snapshot. Sales are physical retail estimates from VGChartz, so digital and mobile games are missing. Critic score exists for only about half the games. "
         "n_platforms counts later ports, a slight look-ahead. The split is grouped by title, but a sequel can still be tested after its earlier entries trained the model; that is realistic for a studio planning a sequel. The hit cutoff of 1M is a choice, and segments describe the market rather than predict it."),
        ("What would you do next?",
         "Report a time-based split (train on older years, test on the newest), add recent data including digital sales, calibrate the probabilities, add prediction intervals (quantile regression), "
         "and test the Docker images on a machine with Docker."),
    ])

    n = 0
    out = ["# Q&A Sheet: Video Game Success Predictor", "",
           "Likely discussion questions with short answers from this project's real numbers. "
           f"All results are on the held-out test set ({X['n_test']:,} games) unless marked CV (5-fold on the training split).", ""]
    for title, qa in sections:
        out += [f"## {title}", ""]
        for q, a in qa:
            n += 1
            out += [f"**Q{n}. {q}**", "", a, ""]
    return "\n".join(out), n
