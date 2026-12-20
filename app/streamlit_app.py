"""Video Game Success Predictor: Streamlit app.  Run:  streamlit run app/streamlit_app.py"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402

from vgs import config as C, db, demo, explain, predict as P  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import theme as T  # noqa: E402

st.set_page_config(page_title="Video Game Success Predictor", page_icon="🎮", layout="wide")
T.setup()
OTHER, UNKNOWN = "Other (type)", "(unknown)"


# ------------------------------------------------------------------ cached loaders
@st.cache_data
def games() -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED_DIR / "games_clean.csv")


@st.cache_data
def clustered() -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED_DIR / "clustered_games.csv")


@st.cache_data
def test_probabilities(clf_name: str):
    """Hit probabilities on the held-out test set, computed once per model."""
    X, kept, _ = P.prepare_input(pd.read_csv(C.PROCESSED_DIR / "test_set.csv"))
    proba = P.load_model("classification", clf_name).predict_proba(X[C.MODEL_FEATURES])[:, 1]
    return kept["is_hit"].to_numpy(), proba


@st.cache_data
def global_imp(task: str, name: str) -> dict:
    return explain.global_importance(task, name)


@st.cache_data
def demo_games() -> list[dict]:
    return demo.load()


@st.cache_data(show_spinner=False)
def demo_result(game_id: str):
    """Prediction and SHAP explanation for one demo game, with the default models (cached per game)."""
    g = next(x for x in demo_games() if x["id"] == game_id)
    row = pd.DataFrame([g["inputs"]])
    out, warns = P.predict(row)
    X = P.prepare_input(row)[0]
    r = out.iloc[0]
    return (out, warns, explain.explain_row("regression", r["regression_model"], X),
            explain.explain_row("classification", r["classification_model"], X))


def models_ready() -> bool:
    return (C.MODELS_DIR / "metadata.json").exists() and (C.MODELS_DIR / "metrics.json").exists()


def fmt(df: pd.DataFrame) -> pd.DataFrame:
    return df.round(3)


# ------------------------------------------------------------------ pages
def page_overview():
    T.hero("// Pre-launch intel", "Will your game be a hit?",
           "A studio is about to release a game. Before spending the marketing budget it wants three answers: "
           "<b>how many copies will it sell</b>, <b>how likely is it to be a hit</b> "
           f"(at least {C.HIT_THRESHOLD_MILLIONS:g}M copies), and <b>which market segment it will land in</b>. "
           "Everything here uses only what is known before launch.",
           ["Platform", "Genre", "Publisher", "Rating", "Release year", "Critic reviews"])
    if not models_ready():
        st.error("Models are missing. Run `python -m vgs.train` first.")
        return
    meta, metrics = P.load_metadata(), P.load_metrics()
    rep = metrics["cleaning_report"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Games after cleaning", f"{rep['rows_out']:,}")
    c2.metric("Train / test", f"{metrics['split']['train']:,} / {metrics['split']['test']:,}")
    c3.metric("Hit rate", f"{metrics['split']['hit_rate']:.1%}")
    c4.metric("Trained", meta["trained_at"][:10])

    st.subheader("Data cleaning report")
    st.dataframe(pd.DataFrame({"count": rep}).rename_axis("check"), width="stretch")
    st.subheader("Leakage policy")
    st.info(f"Regional sales ({', '.join(C.REGIONAL_SALES)}) add up to the target, and user score / user "
            "count only exist after release. All of them are excluded from the models, and the "
            "prediction service ignores them if a file contains them. Fitted steps (imputation, "
            "scaling, publisher size) are learned on the training split only.")

    for task, key, label in [("regression", "rmse_log", "Regression: log(1 + sales in millions)"),
                             ("classification", "pr_auc", "Classification: hit vs not hit")]:
        st.subheader(f"Test metrics - {label}")
        t = pd.DataFrame({m: r["test"] for m, r in metrics[task].items()}).T
        best = meta["best_model"][task]
        st.dataframe(fmt(t).style.apply(
            lambda r: ["background-color: rgba(34,211,238,.22); color: #fff; font-weight: 700" if r.name == best else "" for _ in r], axis=1),
            width="stretch")
        st.caption(f"Best model (by cross-validation on the training split): **{best}**.")


def page_eda():
    T.hero("// Level map", "Exploratory data analysis",
           "Filter by platform family, genre and years in the sidebar; every chart follows.")
    df = games()
    fam = st.sidebar.multiselect("Platform family", sorted(df["platform_family"].unique()),
                                 default=sorted(df["platform_family"].unique()))
    gen = st.sidebar.multiselect("Genre", sorted(df["genre"].unique()), default=sorted(df["genre"].unique()))
    lo, hi = int(df["year"].min()), int(df["year"].max())
    yrs = st.sidebar.slider("Year range", lo, hi, (lo, hi))
    d = df[df["platform_family"].isin(fam) & df["genre"].isin(gen) & df["year"].between(*yrs)]
    if d.empty:
        st.warning("No games match these filters.")
        return
    st.caption(f"{len(d):,} games selected")

    a, b = st.columns(2)
    per_year = d.groupby("year").size().reset_index(name="games")
    a.plotly_chart(px.line(per_year, x="year", y="games", title="Games released per year"), width="stretch")
    area = d.groupby(["year", "platform_family"])["global_sales"].sum().reset_index()
    b.plotly_chart(px.area(area, x="year", y="global_sales", color="platform_family",
                           title="Global sales (M) by year and platform family"), width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.histogram(d, x="log_sales", nbins=50, title="Distribution of log(1 + sales)"),
                   width="stretch")
    pubs = d.groupby("publisher")["global_sales"].sum().nlargest(10).reset_index()
    b.plotly_chart(px.bar(pubs, x="global_sales", y="publisher", orientation="h",
                          title="Top 10 publishers by total sales (M)").update_yaxes(autorange="reversed"),
                   width="stretch")
    a, b = st.columns(2)
    a.plotly_chart(px.pie(d, names="genre", title="Genre share of games"), width="stretch")
    b.plotly_chart(px.box(d.dropna(subset=["critic_score"]), x="genre", y="critic_score",
                          title="Critic score by genre"), width="stretch")
    sc = d.dropna(subset=["critic_score"])
    st.plotly_chart(px.scatter(sc.sample(min(len(sc), 3000), random_state=C.SEED), x="critic_score",
                               y="log_sales", color="platform_family", opacity=0.5, hover_name="name",
                               title="Critic score vs log sales"), width="stretch")
    bub = d.groupby(["genre", "platform_family"]).agg(avg_critic=("critic_score", "mean"),
                                                      avg_sales=("global_sales", "mean"),
                                                      games=("name", "size")).reset_index().dropna()
    st.plotly_chart(px.scatter(bub, x="avg_critic", y="avg_sales", size="games", color="platform_family",
                               hover_name="genre", size_max=45,
                               title="Genre x platform family: average critic score vs average sales (size = games)"),
                    width="stretch")


def pick(label, options, key=None):
    """Selectbox with an 'Other (type)' escape hatch for long free-text categories."""
    choice = st.selectbox(label, [UNKNOWN] + options + [OTHER], key=key)
    if choice == OTHER:
        return st.text_input(f"{label} (type it)", key=f"{key}_txt") or None
    return None if choice == UNKNOWN else choice


def importance_chart(df: pd.DataFrame, title: str):
    df = df.iloc[::-1]
    fig = go.Figure(go.Bar(x=df["shap"], y=df["feature"], orientation="h",
                           marker_color=np.where(df["shap"] >= 0, T.LIME, T.CORAL)))
    fig.update_layout(title=title, height=360, margin=dict(l=10, r=10, t=40, b=10))
    return fig


MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def prefill_form(inputs: dict, title: str):
    """Fill the Predict form from a demo game (runs as a button callback, before the widgets)."""
    ss, ch = st.session_state, P.load_metadata()["choices"]

    def put(key, value, options):
        if value is None:
            ss[key] = UNKNOWN
        elif value in options:
            ss[key] = value
        else:
            ss[key], ss[f"{key}_txt"] = OTHER, value

    ss["f_name"], ss["f_year"] = inputs["name"], int(inputs["year"])
    ss["f_platform"], ss["f_genre"] = inputs["platform"], inputs["genre"]
    put("rating", inputs["rating"], ch["rating"])
    put("pub", inputs["publisher"], ch["publisher"])
    put("dev", inputs["developer"], ch["developer"])
    m = inputs.get("release_month")
    ss["f_month"] = MONTHS[int(m) - 1] if m else "Unknown"
    ss["f_reviews"] = inputs["critic_score"] is not None
    if ss["f_reviews"]:
        ss["f_score"], ss["f_count"] = int(inputs["critic_score"]), int(inputs["critic_count"] or 0)
    ss["f_nplat"] = int(inputs["n_platforms"])
    ss.pop("manual", None)
    ss["prefilled_from"] = title
    ss["page"] = "Predict"


def show_result(out, warns, e_reg, e_clf, real: dict | None = None):
    """Verdict, metrics and SHAP charts for one predicted game (shared by Predict and Demo games)."""
    for w in warns:
        st.warning(w)
    r = out.iloc[0]
    T.verdict(r.get("name", "Your game"), bool(r["predicted_hit"]), float(r["hit_probability"]),
              float(r["threshold"]), float(r["predicted_sales_millions"]))
    if real:
        c1, c2, c3 = st.columns(3)
        c1.metric("Real sales", f"{real['sales']:.2f} M")
        c2.metric("Real outcome", "HIT" if real["hit"] else "NOT A HIT")
        c3.metric("Model was", "CORRECT" if real["correct"] else "WRONG")
    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted sales", f"{r['predicted_sales_millions']:.2f} M")
    m2.metric("Hit probability", f"{r['hit_probability']:.0%}", help=f"threshold {r['threshold']:.2f}")
    m3.metric("Market segment", r["segment"])
    a, b = st.columns(2)
    a.plotly_chart(importance_chart(e_reg, f"Why this sales estimate ({r['regression_model']}, log units)"),
                   width="stretch")
    b.plotly_chart(importance_chart(e_clf, f"Why this hit decision ({r['classification_model']})"),
                   width="stretch")
    st.caption("Green bars push the prediction up, red bars push it down (SHAP values).")


def manual_tab(reg, clf, thr):
    ch = P.load_metadata()["choices"]
    d = P.load_metadata()["defaults"]
    for k, v in {"f_name": "My New Game", "f_platform": "PS4" if "PS4" in ch["platform"] else ch["platform"][0],
                 "f_year": int(d["year"]), "f_month": "Unknown", "f_reviews": False, "f_score": int(d["critic_score"]),
                 "f_count": int(d["critic_count"]), "f_nplat": int(d["n_platforms"])}.items():
        st.session_state.setdefault(k, v)
    if "prefilled_from" in st.session_state:
        st.info(f"The form is filled in from the demo game **{st.session_state.pop('prefilled_from')}**. "
                "Press Predict to run it.")
    c1, c2, c3 = st.columns(3)
    with c1:
        name = st.text_input("Game name", key="f_name")
        platform = st.selectbox("Platform *", ch["platform"], key="f_platform")
        genre = st.selectbox("Genre *", ch["genre"], key="f_genre")
        rating = pick("Rating", ch["rating"], key="rating")
    with c2:
        publisher = pick("Publisher", ch["publisher"], key="pub")
        developer = pick("Developer", ch["developer"], key="dev")
        year = st.number_input("Release year", 1980, 2030, key="f_year")
        month = st.selectbox("Release month", ["Unknown"] + MONTHS, key="f_month")
    with c3:
        has_reviews = st.checkbox("Critic reviews are available", key="f_reviews")
        score = st.slider("Critic score (0-100)", 0, 100, key="f_score") if has_reviews else None
        count = st.number_input("Number of critic reviews", 0, 200, key="f_count") if has_reviews else None
        n_plat = st.number_input("Platforms it ships on", 1, 12, key="f_nplat")
    if st.button("Predict", type="primary"):
        row = pd.DataFrame([{"name": name, "platform": platform, "year": year, "genre": genre,
                             "publisher": publisher, "developer": developer, "rating": rating,
                             "critic_score": score, "critic_count": count, "n_platforms": n_plat,
                             "release_month": None if month == "Unknown" else MONTHS.index(month) + 1}])
        try:
            out, warns = P.predict(row, reg, clf, thr)
            db.log_predictions(out, "app-manual")
            X = P.prepare_input(row)[0]
            with st.spinner("Computing explanations..."):
                st.session_state["manual"] = (out, warns, explain.explain_row("regression", reg, X),
                                              explain.explain_row("classification", clf, X))
        except P.InputError as e:
            st.error(str(e))
            return
        except Exception:
            st.error("Something went wrong while predicting. Please check the values and try again.")
            return
    if "manual" in st.session_state:
        show_result(*st.session_state["manual"])


def csv_tab(reg, clf, thr):
    st.markdown("Upload a CSV with at least `platform` and `genre`. Optional: "
                + ", ".join(f"`{c}`" for c in C.INPUT_COLUMNS if c not in C.REQUIRED_INPUT)
                + ". Column order and case do not matter. Samples are in the `samples/` folder.")
    up = st.file_uploader("CSV file", type="csv")
    if up is None:
        return
    try:
        raw = pd.read_csv(up)
    except Exception:
        st.error("That file could not be read as a CSV.")
        return
    try:
        out, warns = P.predict(raw, reg, clf, thr)
    except P.InputError as e:
        st.error(str(e))
        return
    except Exception:
        st.error("The file could not be processed. Check that it is a plain CSV with a header row.")
        return
    for w in warns:
        st.warning(w)
    db.log_predictions(out, "app-csv")
    st.success(f"Predicted {len(out)} game(s).")
    st.dataframe(out, width="stretch")
    st.download_button("Download results (CSV)", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")


def page_predict():
    T.hero("// Player one ready", "Predict a game",
           "Describe a game, pick the models, and get sales, hit chance and segment with the reasons behind them.")
    if not models_ready():
        st.error("Models are missing. Run `python -m vgs.train` first.")
        return
    meta = P.load_metadata()
    c1, c2, c3 = st.columns(3)
    regs, clfs = P.available_models("regression"), P.available_models("classification")
    reg = c1.selectbox("Regression model (sales)", regs, index=regs.index(meta["best_model"]["regression"]))
    clf = c2.selectbox("Classification model (hit)", clfs, index=clfs.index(meta["best_model"]["classification"]))
    thr = c3.slider("Hit decision threshold", 0.0, 1.0, float(meta["thresholds"][clf]), 0.01,
                    key=f"thr_{clf}", help="Tuned on training cross-validation; lower it to catch more hits.")
    tab_a, tab_b = st.tabs(["Single game", "CSV upload"])
    with tab_a:
        manual_tab(reg, clf, thr)
    with tab_b:
        csv_tab(reg, clf, thr)
    with st.expander("Global feature importance (mean |SHAP|)"):
        task = st.radio("Model", ["regression", "classification"], horizontal=True)
        name = reg if task == "regression" else clf
        if st.button("Compute / load"):
            imp = pd.Series(global_imp(task, name)).head(12).iloc[::-1]
            st.plotly_chart(px.bar(x=imp.values, y=imp.index, orientation="h", labels={"x": "mean |SHAP|", "y": ""},
                                   title=f"{task}: {name}"), width="stretch")


def select_demo(game_id: str):
    st.session_state["demo_sel"] = game_id


def page_demo():
    T.hero("// Quick play", "Demo games",
           "Pick a game and the model says <b>HIT</b> or <b>NOT A HIT</b> (at least "
           f"{C.HIT_THRESHOLD_MILLIONS:g}M copies). The real games come from the held-out test split, so the model "
           "never trained on them and we can compare its call with what really happened. "
           "What-if games are made up and have no real outcome.",
           ["Held-out test games", "Real vs predicted", "What-if scenarios", "SHAP reasons"])
    if not models_ready():
        st.error("Models are missing. Run `python -m vgs.train` first.")
        return
    games = demo_games()
    ok, n = demo.summary(games)
    hits = [g for g in games if g["real_hit"] == 1]
    non = [g for g in games if g["real_hit"] == 0]
    caught = sum(g["correct"] for g in hits)
    cleared = sum(g["correct"] for g in non)
    best = P.load_metadata()["best_model"]["classification"]
    tm = P.load_metrics()["classification"][best]["test"]
    T.scoreline(f"Correct on {ok} of {n}", [
        f"real hits caught: <b>{caught} of {len(hits)}</b>", f"real non-hits cleared: <b>{cleared} of {len(non)}</b>",
        f"{len(games) - n} what-if games have no real outcome"])
    st.caption(f"These games were picked because people know them, so {ok}/{n} is not the model's accuracy. "
               f"On all {P.load_metrics()['split']['test']:,} test games ({best}) accuracy is {tm['accuracy']:.1%} "
               f"and PR-AUC is {tm['pr_auc']:.2f}. The two misses are on purpose: they show where it fails.")

    sel = st.session_state.get("demo_sel")
    left, right = st.columns([4, 7], gap="large")
    with left:
        with st.container(height=780, border=False):
            for group, label in [("hit", "Real hits"), ("not_hit", "Real non-hits"),
                                 ("miss", "Honest misses"), ("whatif", "What-if (made up)")]:
                members = [g for g in games if g["group"] == group]
                if not members:
                    continue
                st.markdown(f"##### {label}")
                for g in members:
                    i = g["inputs"]
                    if g["kind"] == "real":
                        badges = [("info", f"real {g['real_sales_millions']:g}M"),
                                  ("ok", "model correct") if g["correct"] else ("bad", "model wrong")]
                    else:
                        badges = [("what", "what-if")]
                    T.demo_card(g["title"], f"{i['platform']} · {i['year']} · {i['genre']}", badges, g["id"] == sel)
                    st.button("Run this game", key=f"run_{g['id']}", width="stretch",
                              type="primary" if g["id"] == sel else "secondary",
                              on_click=select_demo, args=(g["id"],))
    with right:
        g = next((x for x in games if x["id"] == sel), None)
        if g is None:
            st.info("Choose a game on the left to see the model's call, the real outcome and the reasons.")
            return
        i = g["inputs"]
        st.subheader(g["title"])
        st.caption(f"{i['platform']} · {i['year']} · {i['genre']} · publisher: {i['publisher'] or 'unknown'} · "
                   f"critic score: {i['critic_score'] if i['critic_score'] is not None else 'none'}")
        st.markdown(g["note"])
        out, warns, e_reg, e_clf = demo_result(g["id"])
        real = None if g["kind"] != "real" else {"sales": g["real_sales_millions"], "hit": g["real_hit"],
                                                  "correct": g["correct"]}
        if real is None:
            st.warning("What-if game: made up for the demo, so there is no real outcome to compare with.")
        show_result(out, warns, e_reg, e_clf, real)
        st.button("Open in the Predict page (form pre-filled)", on_click=prefill_form, args=(i, g["title"]))


def page_threshold():
    T.hero("// Difficulty settings", "Threshold lab",
           "Move the decision threshold and watch precision, recall and the confusion matrix change on the "
           "held-out test set. A studio that hates missing hits picks a low threshold; one with a small "
           "marketing budget picks a high one.")
    if not models_ready():
        st.error("Models are missing. Run `python -m vgs.train` first.")
        return
    meta = P.load_metadata()
    clf = st.selectbox("Classifier", P.available_models("classification"),
                       index=P.available_models("classification").index(meta["best_model"]["classification"]))
    y, proba = test_probabilities(clf)
    thr = st.slider("Threshold", 0.0, 1.0, float(meta["thresholds"][clf]), 0.01, key=f"lab_{clf}")
    pred = proba >= thr
    tp, fp = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum())
    fn, tn = int((~pred & (y == 1)).sum()), int((~pred & (y == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    m1, m2, m3 = st.columns(3)
    m1.metric("Precision", f"{prec:.3f}")
    m2.metric("Recall", f"{rec:.3f}")
    m3.metric("F1", f"{f1:.3f}")
    a, b = st.columns(2)
    cm = px.imshow([[tn, fp], [fn, tp]], text_auto=True, color_continuous_scale=T.NEON_SCALE,
                   x=["Predicted not hit", "Predicted hit"], y=["Actual not hit", "Actual hit"],
                   title="Confusion matrix")
    a.plotly_chart(cm, width="stretch")
    p, r, _ = precision_recall_curve(y, proba)
    fig = go.Figure(go.Scatter(x=r, y=p, mode="lines", name="PR curve", line=dict(color=T.CYAN, width=3),
                               fill="tozeroy", fillcolor="rgba(34,211,238,.08)"))
    fig.add_trace(go.Scatter(x=[rec], y=[prec], mode="markers", name="current threshold",
                             marker=dict(size=16, color=T.MAGENTA, line=dict(width=2, color="#fff"))))
    fig.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision")
    b.plotly_chart(fig, width="stretch")


def page_segments():
    T.hero("// Factions", "Market segments",
           "Games grouped by K-Means into segments that behave alike.")
    if not models_ready():
        st.error("Models are missing. Run `python -m vgs.train` first.")
        return
    clu = P.load_metrics()["clustering"]
    st.markdown(f"K-Means chose **k = {clu['k']}** segments by silhouette score.")
    prof = pd.DataFrame(clu["profile"]).set_index("name")
    st.subheader("Segment profiles")
    st.dataframe(fmt(prof), width="stretch")
    ks = pd.DataFrame(clu["k_scores"]).T.rename_axis("k").reset_index()
    ks["k"] = ks["k"].astype(int)
    a, b = st.columns(2)
    a.plotly_chart(px.line(ks, x="k", y="silhouette", markers=True, title="Silhouette by k"), width="stretch")
    b.plotly_chart(px.line(ks, x="k", y="inertia", markers=True, title="Inertia by k (elbow)"), width="stretch")
    st.subheader("K-Means vs agglomerative vs DBSCAN")
    st.dataframe(pd.DataFrame(clu["comparison"]).T.astype(str), width="stretch")
    cg = clustered()
    cg = cg.dropna(subset=["critic_score"]).sample(min(4000, len(cg)), random_state=C.SEED)
    cg["log_sales"] = np.log1p(cg["global_sales"])
    st.plotly_chart(px.scatter(cg, x="critic_score", y="log_sales", color="cluster_name", opacity=0.6,
                               hover_name="name", title="Reviewed games coloured by segment"), width="stretch")


def page_experiments():
    T.hero("// Lab notes", "Experiments", "Every design choice tested, with the table and the figure side by side.")
    tables = sorted(t for t in C.EXPERIMENTS_DIR.glob("E[0-9][0-9]_*.csv")
                    if not t.stem.endswith(("_by_month", "_match_rates")))
    if not tables:
        st.info("No experiment results yet. Run `python -m vgs.experiments`.")
        return
    for t in tables:
        st.subheader(t.stem.replace("_", " "))
        a, b = st.columns(2)
        a.dataframe(pd.read_csv(t), width="stretch")
        png = t.with_suffix(".png")
        if png.exists():
            b.image(str(png))
        else:
            b.info("Figure missing. Run `python -m vgs.experiments`.")


def page_history():
    T.hero("// Save files", "Prediction history", "The latest predictions from the app and the API.")
    h = db.recent(200)
    if h.empty:
        st.info("No predictions yet. Make one on the Predict page or through the API.")
        return
    st.dataframe(h, width="stretch")
    st.download_button("Download history (CSV)", h.to_csv(index=False).encode(), "history.csv", "text/csv")


PAGES = {"Overview": page_overview, "EDA dashboard": page_eda, "Predict": page_predict,
         "Demo games": page_demo, "Threshold lab": page_threshold, "Segments": page_segments,
         "Experiments": page_experiments, "History": page_history}
T.brand()
choice = st.sidebar.radio("Page", list(PAGES), key="page", label_visibility="collapsed")
T.side_footer("Hit = at least <b>" + f"{C.HIT_THRESHOLD_MILLIONS:g}M" + "</b> copies worldwide. "
              "Models use only pre-launch information.")
PAGES[choice]()
