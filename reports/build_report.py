"""Build reports/Technical_Report.pdf, reports/QA_Sheet.md and reports/QA_Sheet.pdf.

Run from anywhere:  python reports/build_report.py
Numbers are read from models/metrics.json, reports/experiments/*.csv and data/processed/*.csv,
so re-running after retraining keeps the documents in sync.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.enums import TA_CENTER  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.lib.utils import ImageReader  # noqa: E402
from reportlab.platypus.tableofcontents import TableOfContents  # noqa: E402
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,  # noqa: E402
                                Spacer, Table, TableStyle)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa_content  # noqa: E402
from stats import EXP_DIR, FIG_DIR, ROOT, f2, f3, load, pct  # noqa: E402

REPORTS = ROOT / "reports"
W = A4[0] - 4 * cm  # usable width

# ------------------------------------------------------------------ styles
ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["BodyText"], fontName="Helvetica", fontSize=9.5, leading=13.2, spaceAfter=5)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15, leading=18,
                    spaceBefore=6, spaceAfter=8, textColor=colors.HexColor("#1F3A5F"))
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.5, leading=14,
                    spaceBefore=8, spaceAfter=4, textColor=colors.HexColor("#1F3A5F"))
CAP = ParagraphStyle("cap", parent=BODY, fontSize=8, leading=10, textColor=colors.HexColor("#444444"), spaceAfter=8)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=7.6, leading=9.4, spaceAfter=0)
CELLH = ParagraphStyle("cellh", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=14, bulletIndent=3, spaceAfter=2.5)
QSTY = ParagraphStyle("q", parent=BODY, fontName="Helvetica-Bold", fontSize=10, spaceBefore=6, spaceAfter=1, textColor=colors.HexColor("#1F3A5F"))
CODE = ParagraphStyle("code", parent=BODY, fontName="Courier", fontSize=8, leading=10)


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def P(text, style=BODY):
    return Paragraph(text, style)


def bullets(items, style=BUL):
    return [Paragraph(t, style, bulletText="•") for t in items]


def table(rows, widths=None, fs=None, zebra=True, bold_rows=()):
    """rows[0] is the header. All cells are wrapped in Paragraphs."""
    cs, ch = CELL, CELLH
    if fs:
        cs = ParagraphStyle("c", parent=CELL, fontSize=fs, leading=fs * 1.25)
        ch = ParagraphStyle("ch", parent=CELLH, fontSize=fs, leading=fs * 1.25)
    data = []
    for i, row in enumerate(rows):
        data.append([Paragraph(esc(c) if not str(c).startswith("<") else str(c), ch if i == 0 else cs)
                     for c in row])
    n = len(rows[0])
    if widths is None:
        widths = [1] * n
    tot = sum(widths)
    t = Table(data, colWidths=[W * w / tot for w in widths], repeatRows=1)
    style = [("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3A5F")),
             ("GRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#B8C2CC")),
             ("VALIGN", (0, 0), (-1, -1), "TOP"),
             ("TOPPADDING", (0, 0), (-1, -1), 2.5), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
             ("LEFTPADDING", (0, 0), (-1, -1), 3.5), ("RIGHTPADDING", (0, 0), (-1, -1), 3.5)]
    if zebra:
        for i in range(1, len(rows)):
            if i % 2 == 0:
                style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#F2F5F8")))
    for i in bold_rows:
        style.append(("BACKGROUND", (0, i), (-1, i), colors.HexColor("#E3EEDC")))
    t.setStyle(TableStyle(style))
    return [t, Spacer(1, 7)]


def df_table(df, rename=None, dec=3, widths=None, fs=None, bold_rows=()):
    rename = rename or {}
    rows = [[rename.get(c, c) for c in df.columns]]
    for _, r in df.iterrows():
        row = []
        for c in df.columns:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                row.append(f"{v:,.{dec}f}" if abs(v) < 1000 else f"{v:,.0f}")
            elif isinstance(v, (int, np.integer)):
                row.append(f"{v:,}")
            else:
                row.append(str(v))
        rows.append(row)
    if widths is None:
        widths = [2.2 if df[c].dtype == object else 1 for c in df.columns]
    return table(rows, widths, fs, bold_rows=bold_rows)


def figure(path, width_cm, caption):
    path = Path(path)
    iw, ih = ImageReader(str(path)).getSize()
    w = width_cm * cm
    return KeepTogether([Image(str(path), width=w, height=w * ih / iw), P(caption, CAP)])


# ------------------------------------------------------------------ EDA figures
def make_eda_figures(X):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    d = X["d"]
    blue, red, green = "#4C72B0", "#C44E52", "#55A868"

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].hist(d["global_sales"], bins=80, color=red)
    ax[0].set_yscale("log")
    ax[0].set(title=f"Global sales, raw (skew {X['skew_raw']:.1f})", xlabel="millions of copies", ylabel="games (log axis)")
    ax[1].hist(np.log1p(d["global_sales"]), bins=60, color=blue)
    ax[1].set(title=f"log(1 + sales) (skew {X['skew_log']:.1f})", xlabel="log(1 + millions)", ylabel="games")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_sales_distribution.png", dpi=140)
    plt.close(fig)

    g = X["genre_hit"]
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.barh([f"{i} (n={int(n):,})" for i, n in zip(g.index, g["size"])], g["mean"] * 100, color=green)
    ax.axvline(X["hit_rate"] * 100, color="k", ls="--", lw=1)
    ax.text(X["hit_rate"] * 100 + 0.3, 0.2, f"overall {X['hit_rate'] * 100:.1f}%", fontsize=8)
    ax.set(title="Hit rate by genre (share of games selling at least 1M)", xlabel="% of games that are hits")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_hit_rate_by_genre.png", dpi=140)
    plt.close(fig)

    s = d.dropna(subset=["critic_score"])
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.scatter(s["critic_score"], s["log_sales"], s=5, alpha=0.25, color=blue)
    bins = pd.cut(s["critic_score"], np.arange(0, 101, 10))
    med = s.groupby(bins, observed=True).agg(x=("critic_score", "median"), y=("log_sales", "median"))
    ax.plot(med["x"], med["y"], color=red, marker="o", label="median per 10-point bin")
    ax.set(title=f"Critic score vs log(1 + sales) (Spearman {X['spearman_critic']:.2f})",
           xlabel="critic score", ylabel="log(1 + sales in millions)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_critic_vs_sales.png", dpi=140)
    plt.close(fig)

    t = d.dropna(subset=["year"]).pivot_table(index="year", columns="platform_family", values="name",
                                              aggfunc="count", fill_value=0)
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.stackplot(t.index, t.T.values, labels=t.columns, alpha=0.9)
    ax.legend(loc="upper left", fontsize=8, ncol=2)
    ax.set(title="Games released per year by platform family", xlabel="release year", ylabel="games")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "eda_games_per_year.png", dpi=140)
    plt.close(fig)


# ------------------------------------------------------------------ page decoration
class ReportDoc(SimpleDocTemplate):
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name == 'h1':
            self.notify('TOCEntry', (0, fl.getPlainText(), self.page))


def on_page(canvas, doc):
    if doc.page == 1:
        return
    canvas.saveState()
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(2 * cm, 1.2 * cm, "Video Game Success Predictor")
    canvas.drawRightString(A4[0] - 2 * cm, 1.2 * cm, f"Page {doc.page}")
    canvas.restoreState()


# ------------------------------------------------------------------ the report
def build_report(M, E, X):
    r, c, cl, cr, ms = M["regression"], M["classification"], M["clustering"], M["cleaning_report"], M["split"]
    meta = X["meta"]
    raw = X["raw"]
    S = []
    add = S.extend

    # ---- cover
    S.append(Spacer(1, 3.2 * cm))
    S.append(P("Video Game Success Predictor — End-to-End Machine Learning System",
               ParagraphStyle("t", parent=H1, fontSize=24, leading=30, alignment=TA_CENTER)))
    S.append(Spacer(1, 0.6 * cm))
    cen = ParagraphStyle("cen", parent=BODY, alignment=TA_CENTER, fontSize=13, leading=18)
    S.append(P("Advanced Machine Learning", cen))
    S.append(P("Benha National University", cen))
    S.append(P("December 2026", cen))
    S.append(Spacer(1, 1.4 * cm))
    team = [["Student Name", "Section", "Student Code", "Grade"]] + [["", "", "", ""] for _ in range(5)]
    t = table(team, [5, 1.6, 2.6, 1.6], fs=10, zebra=False)[0]
    t.setStyle(TableStyle([("TOPPADDING", (0, 1), (-1, -1), 11), ("BOTTOMPADDING", (0, 1), (-1, -1), 11)]))
    S.append(t)
    S.append(Spacer(1, 1.2 * cm))
    S.append(P("Predicts how many copies a new game will sell, whether it will be a hit, and which kind of game it is, "
               "using only information known before release.", ParagraphStyle("sub", parent=cen, fontSize=10.5, leading=14)))
    S.append(PageBreak())
    toc = TableOfContents()
    toc.levelStyles = [ParagraphStyle('toc0', parent=BODY, fontSize=10.5, leading=19)]
    S.append(P('Contents', ParagraphStyle('ctitle', parent=H1)))
    S.append(toc)
    S.append(PageBreak())

    # ---- 1
    S.append(P("1. Problem and business story", H1))
    S.append(P("A game studio has to decide how much to spend on a game long before it knows how well it will sell. "
               "We built a system that answers three questions from facts known before release (platform, genre, publisher, "
               "developer, age rating, critic reviews):"))
    add(table([["Task", "Question", "Target"],
               ["Regression", "How many copies will it sell?", "log(1 + global sales in millions)"],
               ["Classification", "Will it be a hit?", f"is_hit = at least 1 million copies ({pct(X['hit_rate'])} of games)"],
               ["Clustering", "What kind of game is it?", "Market segment (K-Means++, 6 segments)"]], [1.3, 2.2, 3]))
    S.append(P("The project covers the whole pipeline: cleaning a messy public dataset, a leakage policy, feature engineering, "
               "required models plus extras, ten controlled experiments (E01–E10), a Streamlit app, a REST API and a Docker setup. "
               "LightGBM is the extra supervised algorithm and DBSCAN the extra clustering algorithm. "
               "Everything below is on a held-out test set that was never used for tuning."))

    # ---- 2
    S.append(P("2. Dataset", H1))
    S.append(P(f"<b>Source:</b> Kaggle, <i>Video Game Sales with Ratings</i> (sales from VGChartz, critic and user scores from Metacritic), "
               f"scraped on 22 December 2016. <b>Size:</b> {len(raw):,} games × 16 columns, "
               f"{X['year_min']}–{X['year_max']}. It meets the brief (at least 10,000 rows and 10 columns, mixed numeric and categorical, real cleaning problems)."))
    nun, ms_ = X["raw_nunique"], X["miss_share"]

    def mrow(col, typ, meaning, extra=""):
        return [col, typ, meaning, f"{pct(ms_[col], 1)}", extra]
    cols = [["Column", "Type", "Meaning", "Missing", "Note"],
            mrow("Name", "text", "Game title", "2 rows have no name"),
            mrow("Platform", "categorical", "Console or system (31 values)"),
            mrow("Year_of_Release", "numeric", "Release year", "includes impossible values"),
            mrow("Genre", "categorical", "Genre (12 values)"),
            mrow("Publisher", "categorical", f"Publishing company ({nun['Publisher']} values)", "'Unknown' is a hidden missing value"),
            mrow("NA_Sales", "numeric", "North America sales, millions", "leakage: part of the target"),
            mrow("EU_Sales", "numeric", "Europe sales, millions", "leakage"),
            mrow("JP_Sales", "numeric", "Japan sales, millions", "leakage"),
            mrow("Other_Sales", "numeric", "Rest of world sales, millions", "leakage"),
            mrow("Global_Sales", "numeric", "Worldwide sales, millions", "the target"),
            mrow("Critic_Score", "numeric", "Metacritic score, 0–100"),
            mrow("Critic_Count", "numeric", "Number of critic reviews"),
            mrow("User_Score", "text", "User score, 0–10", "contains text 'tbd'; post-release, not used"),
            mrow("User_Count", "numeric", "Number of user reviews", "post-release, not used"),
            mrow("Developer", "categorical", f"Studio ({nun['Developer']:,} values)", "may list several studios"),
            mrow("Rating", "categorical", "ESRB age rating")]
    add(table(cols, [1.4, 1, 2.4, 0.8, 2.2]))
    S.append(P("<b>Targets.</b> Regression predicts <font face='Courier'>log1p(Global_Sales)</font>; predictions are converted back to millions with expm1. "
               f"Classification predicts <font face='Courier'>is_hit = Global_Sales ≥ 1.0</font>: {X['n_hits']:,} of {cr['rows_out']:,} games ({pct(X['hit_rate'])}). "
               "Clustering uses six standardised features and describes the market, so it may use sales."))

    # ---- 3
    S.append(P("3. Data cleaning", H1))
    S.append(P("All fixes live in one function (<font face='Courier'>vgs/data.py: clean</font>). The same function runs on training data, "
               "uploaded CSVs and API requests, so a messy upload gets exactly the treatment the training data got."))
    mr = X["raw_missing"]
    add(table([["Problem found", "Fix", "Count"],
               ["User_Score stores the text 'tbd' next to numbers", "Converted to a number; 'tbd' becomes missing", f"{cr['user_score_tbd']:,} rows"],
               ["Publisher 'Unknown' is a hidden missing value", "Replaced by missing", f"{cr['publisher_unknown']} rows"],
               ["Old or pending ratings: 'K-A' (old name of E), 'RP' (rating pending)", "K-A -> E; RP -> missing", f"{cr['rating_fixed']} rows"],
               ["Impossible release years: after the 2016 snapshot (2017, 2020) or before the console existed (a DS game dated 1985)", "Year set to missing", f"{cr['impossible_year']} rows"],
               ["Rows with no name or genre, and duplicate (name, platform, year)", "Dropped", f"{cr['rows_dropped']} rows"],
               ["Critic score and count missing", "Median imputation + missing-indicator flag (kept as signal)", f"{mr['Critic_Score']:,} rows ({pct(ms_['Critic_Score'], 0)})"],
               ["Developer and rating missing", "Explicit 'Missing' category", f"{mr['Developer']:,} / {mr['Rating']:,} rows"],
               ["Year of release missing", "Median imputation + indicator", f"{mr['Year_of_Release']} rows"],
               ["Out-of-range scores (critic outside 0–100, user outside 0–10)", "Set to missing (safety rule; matters for uploaded files)", "0 in this file"],
               ["Stray whitespace and empty strings", "Trimmed; empty text becomes missing", "all text columns"],
               [f"Very skewed sales (skew {X['skew_raw']:.1f})", f"log1p transform of the target (skew {X['skew_log']:.1f})", "target"],
               [f"High-cardinality categories ({nun['Publisher']} publishers, {nun['Developer']:,} developers)", "Rare categories grouped (min frequency 20) + publisher_size feature", "see section 5"]],
              [3.2, 2.7, 1.3]))
    S.append(P(f"Result: {cr['rows_in']:,} rows in, {cr['rows_out']:,} rows out. Validity rules (year vs console launch, score ranges) are applied to every input, "
               "not only to the training file."))

    # ---- 4
    S.append(P("4. Leakage policy", H1))
    S.append(P("Rule: only information known on launch day may be an input. Two groups of columns break it."))
    add(bullets([
        f"<b>Regional sales</b> (NA, EU, JP, Other) add up to the target (the largest gap to Global_Sales is {X['sum_gap']:.2f}M, rounding only). Using them would be copying the answer.",
        f"<b>User score and user count</b> accumulate after release. They correlate with sales (Spearman {X['spearman_user_score']:.2f} and {X['spearman_user_count']:.2f} with log sales), but a studio cannot know them in advance.",
        "<b>Critic score and count</b> are allowed because reviews are usually published at or just before launch. This is an assumption; the inputs are optional and a missing-indicator covers games without reviews."]))
    e4 = E["E04"].set_index("feature_set")
    eng, leak = e4.loc["+ engineered features"], e4.loc["+ user score/count (LEAKAGE: post-release)"]
    S.append(P(f"<b>Evidence (E04).</b> Adding the post-release user columns lifts LightGBM PR-AUC from {f3(eng['lgbm_pr_auc'])} to {f3(leak['lgbm_pr_auc'])} "
               f"and R² (log) from {f3(eng['lgbm_r2_log'])} to {f3(leak['lgbm_r2_log'])}. The scores look better, but the model would not work on an unreleased game. "
               "The same discipline applies inside the pipeline: imputers, scalers, encoders and publisher_size are fitted on training data only, and the "
               "classification threshold is chosen on out-of-fold training predictions."))

    # ---- 5
    S.append(P("5. Feature engineering", H1))
    nh = X["nplat_hit"]
    add(table([["Feature", "How it is built", "Why / what we saw"],
               ["n_platforms", "Number of platforms the same title shipped on (training); the user enters it at prediction time (default 1)",
                f"Multi-platform games are bigger bets: hit rate {pct(nh.loc[1, 'mean'])} for 1 platform, {pct(nh.loc[5, 'mean'])} for 5. Slight look-ahead (see section 14)"],
               ["release_month, release_q4", "Month of release (1–12) and a flag for October–December. Joined from a second Kaggle scrape of VGChartz (2024) by title and platform; "
                f"{pct(X['e10_match']['matched'], 0)} of games matched, the rest stay missing. The user enters it (optional)",
                f"Holiday launches sell more: hit rate {pct(X['e10_q4_hit'])} for October–November vs {pct(X['e10_rest_hit'])} for other months. Known on launch day, so no leakage (see E10)"],
               ["platform_age", "Release year minus the console's launch year (PC has none, left missing)", "A game on a new console is not the same as one at the end of its life"],
               ["platform_family", "Nintendo, Sony, Microsoft, Sega, PC, Other", "Groups 31 platforms into a few stable families for the one-hot encoder"],
               ["is_handheld", "1 for GB, GBA, DS, 3DS, PSP, PSV, GG, WS", f"Handheld hit rate {pct(X['handheld_hit'][1])} vs {pct(X['handheld_hit'][0])} for others"],
               ["is_franchise", "Title has a number 2–19, a Roman numeral, a colon, 'remaster' or 'HD'", f"A rough sequel proxy; weak signal alone ({pct(X['franchise_hit'][1])} vs {pct(X['franchise_hit'][0])} hits)"],
               ["developer_count", "Number of studios listed in the Developer cell", "Co-developed games are usually larger productions; developer is also reduced to the lead studio"],
               ["dev_is_publisher", "1 if the lead developer equals the publisher", f"In-house games ({pct(X['devpub_hit'][1])} hits vs {pct(X['devpub_hit'][0])})"],
               ["publisher_size", "log(1 + number of games the publisher has in the training split); unseen publishers get 0", "Replaces hundreds of publisher dummies with a 'big vs small publisher' signal. Fitted on train only, never uses the target"],
               ["Track record (14 columns)", "For the franchise (first two title words, e.g. 'final fantasy'), publisher and lead developer: number of earlier games (log), their mean log sales and hit rate (franchise, publisher). For the franchise also: best and latest earlier entry, years since the last one, and entries in the last 3 years. Plus the platform's total sales in the previous year",
                "Only years strictly before the game's own release are counted, so every value was public on launch day. The largest single gain in the project (see E04)"],
               ["Missing indicators", "A 0/1 flag per numeric column that had missing values (SimpleImputer add_indicator)", "'No critic score' is information: unreviewed games sell less (hit rate " + f"{pct(X['review_hit'][0])} vs {pct(X['review_hit'][1])})"],
               ["Rare-category grouping", "One-hot encoder with min_frequency = 20; unknown categories go to an 'infrequent' bucket", "Keeps the matrix small and lets the app accept a publisher it has never seen"]],
              [1.3, 3, 3.2]))
    S.append(P("Two more columns, <font face='Courier'>critic_count_log</font> and <font face='Courier'>has_reviews</font>, are built for clustering only."))

    # ---- 6
    S.append(P("6. Preprocessing pipeline", H1))
    add(bullets([
        f"<b>Split.</b> One 80/20 split grouped by title and stratified on is_hit (seed 42): {ms['train']:,} training and {ms['test']:,} test games. "
        "All platform versions of a game fall on the same side; a plain random split had put 43% of test rows next to the same title in training, which inflated every score. The test set is touched once, for the final numbers.",
        "<b>ColumnTransformer.</b> Numeric (year, critic score, critic count, n_platforms, platform_age, developer_count, release month, the Q4 flag and the 14 track-record columns): median imputer with missing flags, then StandardScaler. "
        f"Publisher: publisher_size, then scaled. Binary flags: passed through. Categorical (platform, genre, rating, platform family, publisher, developer): fill 'Missing', then one-hot. Output: {X['n_cols']} columns. "
        "LightGBM itself skips this one-hot step: it is tuned with its own categorical splits on the raw category columns.",
        "<b>Pipeline.</b> Each model is a scikit-learn Pipeline (preprocessor + estimator), so every cross-validation fold refits the preprocessing on its own training part. Nothing is learned from validation or test rows.",
        "<b>Validation and tuning.</b> 5-fold CV grouped by title (and stratified for classification) on the training split. GridSearchCV optimises RMSE for regression and PR-AUC for classification.",
        "<b>Imbalance.</b> class_weight='balanced' (Logistic, Decision Tree) and is_unbalance (LightGBM). AdaBoost uses no weighting; its threshold is tuned instead.",
        "<b>Threshold.</b> For each classifier we pick the probability cut-off with the best F1 on out-of-fold training predictions.",
        "<b>Wide tuning (extras).</b> LightGBM, XGBoost and CatBoost were tuned with Optuna (python -m vgs.tune) on the same title-grouped CV, never on the test set. "
        "LightGBM did best with its own categorical splits instead of one-hot columns. The ensemble averages the three tuned models. "
        "A hit blend averages a classifier's probability with P(hit | predicted sales), a one-variable logistic map fitted on out-of-fold regression predictions."]))
    ptab = [["Model", "Regression best params", "Classification best params"]]
    nm = {"linear_regression": "Linear / Logistic Regression", "decision_tree": "Decision Tree", "adaboost": "AdaBoost", "lightgbm": "LightGBM (extra)", "ensemble": "Ensemble: LGBM + XGB + CatBoost"}
    for k in ["linear_regression", "decision_tree", "adaboost", "lightgbm", "ensemble"]:
        ck = "logistic_regression" if k == "linear_regression" else k
        ptab.append([nm[k], str(r[k]["params"]) if r[k]["params"] else "none (no hyperparameters)", str(c[ck]["params"])])
    add(table(ptab, [1.6, 2.4, 2.4]))

    # ---- 7
    S.append(P("7. EDA highlights", H1))
    S.append(figure(FIG_DIR / "eda_sales_distribution.png", 15.5,
                    f"Figure 1. Sales are extremely skewed: median {f2(X['median_sales'])}M, mean {f2(X['mean_sales'])}M, maximum {f2(X['max_sales'])}M ({X['max_name']}). The log transform makes them workable."))
    g = X["genre_hit"]
    S.append(figure(FIG_DIR / "eda_hit_rate_by_genre.png", 12.5,
                    f"Figure 2. {g.index[-1]} games hit most often ({pct(g['mean'].iloc[-1])}); {g.index[0]} least ({pct(g['mean'].iloc[0])}). The overall rate is {pct(X['hit_rate'])}."))
    S.append(figure(FIG_DIR / "eda_critic_vs_sales.png", 12.5,
                    f"Figure 3. Better-reviewed games sell more (Spearman {X['spearman_critic']:.2f}), but the spread is wide: a good score does not guarantee a hit. Only {pct(1 - ms_['Critic_Score'], 0)} of games have a score."))
    S.append(figure(FIG_DIR / "eda_games_per_year.png", 14,
                    f"Figure 4. Releases peaked in {X['peak_year']} ({X['peak_games']:,} games) and fall after that, so the data reflects the PS2/Wii/DS/X360 era much more than the last years of 2016."))
    S.append(P("Other observations: Nintendo games are the largest group by count but Sony and Microsoft titles have higher hit rates "
               f"({pct(X['family_hit'].loc['Sony', 'mean'])} and {pct(X['family_hit'].loc['Microsoft', 'mean'])} vs {pct(X['family_hit'].loc['Nintendo', 'mean'])}); "
               f"PC has the lowest of the large groups ({pct(X['family_hit'].loc['PC', 'mean'])}) likely because this source tracks mostly physical retail sales."))

    # ---- 8
    S.append(P("8. Regression results", H1))
    S.append(P(f"Target: log1p(global sales). Test set, {ms['test']:,} games. RMSE, MAE and R² are on the log scale; MAE (millions) is after converting back. "
               "CV columns are 5-fold results on the training split and agree closely with test."))
    rows = [["Model", "CV RMSE", "Test RMSE", "Test R²", "Test MAE (log)", "Test MAE (millions)", "Fit time (s)"]]
    names = {"linear_regression": "Linear Regression", "decision_tree": "Decision Tree", "adaboost": "AdaBoost", "lightgbm": "LightGBM (extra)", "ensemble": "Ensemble: LGBM + XGB + CatBoost"}
    for k, v in r.items():
        rows.append([names[k], f3(v["cv"]["rmse_log"]), f3(v["test"]["rmse_log"]), f3(v["test"]["r2_log"]),
                     f3(v["test"]["mae_log"]), f3(v["test"]["mae_millions"]), f"{v['fit_seconds']:.1f}"])
    add(table(rows, [2.2, 1, 1, 1, 1.2, 1.5, 1.1], bold_rows=(4, 5)))
    rl, rlin = r["lightgbm"]["test"], r["linear_regression"]["test"]
    add(bullets([
        f"<b>Why a log target.</b> With skew {X['skew_raw']:.1f}, a squared-error model chases a handful of mega-hits. In log space the target is roughly bell-shaped and errors are relative: "
        f"a log-MAE of {f3(rl['mae_log'])} means a typical game is off by about {100 * (np.exp(rl['mae_log']) - 1):.0f}%. Experiment E02 confirms it.",
        f"<b>Why LightGBM wins.</b> R² {f3(rl['r2_log'])} against {f3(rlin['r2_log'])} for Linear Regression. Boosted trees model interactions (a platform, in a year, with a critic score) and handle the one-hot columns and missing values well. "
        f"In millions it is wrong by {f3(rl['mae_millions'])}M on average, against {f2(X['median_mae_test'])}M if we always guessed the median game.",
        "<b>Linear beats the single tree and AdaBoost.</b> Once the target is logged and categories are one-hot encoded, a linear model is a strong baseline. The depth-12 tree and the shallow-learner AdaBoost both lose to it.",
        f"<b>Honest limit.</b> R² of {f2(rl['r2_log'])} means about {pct(1 - rl['r2_log'], 0)} of the variation in log sales is unexplained. Marketing budget and release timing are not in the data."]))

    # ---- 9
    S.append(P("9. Classification results", H1))
    S.append(P(f"Target: is_hit. Test set: {X['n_test']:,} games, {X['n_pos_test']} hits. Thresholds are chosen on out-of-fold training predictions."))
    rows = [["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC", "PR-AUC", "Threshold"]]
    cn = {"logistic_regression": "Logistic Regression", "decision_tree": "Decision Tree", "adaboost": "AdaBoost", "lightgbm": "LightGBM (extra)", "ensemble": "Ensemble: LGBM + XGB + CatBoost", "lightgbm_blend": "LightGBM + sales blend", "ensemble_blend": "Ensemble + sales blend"}
    for k, v in c.items():
        t = v["test"]
        rows.append([cn[k], f3(t["accuracy"]), f3(t["precision"]), f3(t["recall"]), f3(t["f1"]), f3(t["roc_auc"]), f3(t["pr_auc"]), f3(t["threshold"])])
    add(table(rows, [2.2, 1, 1, 1, 0.8, 1, 1, 1], bold_rows=(4, 5)))
    lg, cmx = c["lightgbm"]["test"], X["cms"]["lightgbm"]
    best_c = X["meta"]["best_model"]["classification"]
    bt, bcv = c[best_c]["test"], c[best_c]["cv"]
    add(table([["LightGBM confusion matrix (test)", "Predicted not hit", "Predicted hit"],
               ["Actually not hit", f"{cmx['tn']:,}", f"{cmx['fp']:,} (false alarms)"],
               ["Actually a hit", f"{cmx['fn']:,} (missed hits)", f"{cmx['tp']:,}"]], [2.4, 1.6, 1.6]))
    add(bullets([
        f"<b>Best hit model: {cn[best_c]}</b> (picked by CV PR-AUC {f3(bcv['pr_auc'])}). Test PR-AUC {f3(bt['pr_auc'])}, F1 {f3(bt['f1'])}, ROC-AUC {f3(bt['roc_auc'])}. "
        f"The sales regressor ranks hits about as well as the classifiers, and the two make different mistakes, so blending them gives the largest single gain after the track-record features "
        f"(LightGBM PR-AUC {f3(c['lightgbm']['cv']['pr_auc'])} alone vs {f3(c['lightgbm_blend']['cv']['pr_auc'])} blended, CV). "
        f"The ensemble and LightGBM are within noise of each other on the test set; the app explains any of the boosted models through LightGBM's SHAP values.",
        *([f"<b>Time-split check.</b> Refit on games up to 2012 and tested on {M['time_split']['n_test']:,} games from 2013-2016, as a studio would really use it: "
           f"hit PR-AUC {f3(M['time_split']['classification']['ensemble_blend']['pr_auc'])} (ensemble + sales blend), {f3(M['time_split']['classification']['lightgbm']['pr_auc'])} (LightGBM), "
           f"{f3(M['time_split']['classification']['logistic_regression']['pr_auc'])} (Logistic); sales R² {f3(M['time_split']['regression']['lightgbm']['r2_log'])} (LightGBM). "
           "The scores hold up on genuinely future games. We also used this check to reject a feature (the title's first word as a category) that looked good on grouped CV "
           "but only worked by learning a franchise from its future entries."] if "time_split" in M else []),
        f"<b>Accuracy is misleading.</b> Only {pct(X['hit_rate'])} of games are hits, so answering 'not a hit' for every game is {pct(X['base_acc'])} accurate and finds no hit. "
        f"LightGBM's {pct(lg['accuracy'])} accuracy is only {100 * (lg['accuracy'] - X['base_acc']):.1f} points above that useless baseline. The question that matters is how many hits we find (recall) and how many of our calls are right (precision).",
        f"<b>PR-AUC</b> is the main metric. It summarises the precision-recall trade-off across all thresholds and is not inflated by the many easy negatives. Random guessing scores about {pct(X['hit_rate'])}; LightGBM scores {f3(lg['pr_auc'])}. "
        f"ROC-AUC ({f3(lg['roc_auc'])}) looks stronger but flatters models on imbalanced data.",
        f"<b>Threshold.</b> The default 0.5 is not optimal when positives are rare. We take the cut-off with the best F1 on out-of-fold training predictions (LightGBM {f3(lg['threshold'])}), so the test set stays untouched. The app's Threshold lab lets users trade recall for precision.",
        f"<b>Ranking.</b> LightGBM > Logistic Regression > AdaBoost > Decision Tree on every metric. Logistic Regression is a strong, fast, interpretable second. "
        f"With about {cmx['tp'] + cmx['fn']} real hits in the test set, differences of 0.01–0.02 between close models should not be over-read."]))

    # ---- 10
    S.append(P("10. Clustering", H1))
    ks = cl["k_scores"]
    S.append(P(f"<b>Features.</b> log sales, critic score, log critic count, has-reviews flag, year and n_platforms, median-imputed and standardised. "
               f"<b>Choosing k.</b> We computed silhouette and inertia for k = 2–8 and picked the best silhouette among k = 3–6, which gave k = {cl['k']} "
               f"(silhouette {f3(ks[str(cl['k'])]['silhouette'])}). Larger k scores slightly higher (k = 8: {f3(ks['8']['silhouette'])}) but gives segments that are hard to name; inertia has no sharp elbow."))
    add(table([["k", "Silhouette", "Inertia"]] + [[k, f3(v["silhouette"]), f"{v['inertia']:,.0f}"] for k, v in ks.items()], [1, 1, 1.4]))
    rows = [["Segment", "Games", "Median sales (M)", "Hit rate", "Median critic", "Reviewed", "Median year", "Median platforms", "Top genre", "Top family"]]
    for p in sorted(cl["profile"], key=lambda p: -p["median_sales"]):
        mc = "none" if p["median_critic"] != p["median_critic"] else f"{p['median_critic']:.0f}"
        rows.append([p["name"], f"{p['size']:,}", f2(p["median_sales"]), pct(p["hit_rate"]), mc, pct(p["reviewed_share"], 0),
                     f"{p['median_year']:.0f}", f"{p['median_platforms']:.0f}", p["top_genre"], p["top_family"]])
    S.append(P("Segment profiles (sorted by median sales). Names are assigned by rules from each profile."))
    add(table(rows, [2.2, 0.8, 1, 0.8, 0.9, 1.1, 0.9, 1.1, 1, 1]))
    S.append(P("Because sales is a clustering feature, the hit rate in 'Blockbuster' is high by construction; the segments describe the market, "
               "they do not predict it. For a new game the app first predicts sales, then assigns the nearest segment."))
    cmp_ = cl["comparison"]
    crow = [["Algorithm", "Clusters", "Silhouette", "Davies-Bouldin (lower is better)", "Calinski-Harabasz", "Cluster sizes (5,000-game sample)"]]
    lab = {"kmeans++": "K-Means++", "agglomerative_ward": "Agglomerative, ward", "agglomerative_complete": "Agglomerative, complete", "agglomerative_average": "Agglomerative, average"}
    for k in ["kmeans++", "agglomerative_ward", "agglomerative_complete", "agglomerative_average"]:
        v = cmp_[k]
        crow.append([lab[k], str(cl["k"]), f3(v["silhouette"]), f3(v["davies_bouldin"]), f"{v['calinski_harabasz']:,.0f}", ", ".join(map(str, v["cluster_sizes"]))])
    db = cmp_["dbscan"]
    crow.append(["DBSCAN (extra), eps 0.8, min 15", str(db["n_clusters"]), f"{f3(db['silhouette_non_noise'])} (non-noise)", "-", "-", f"{pct(db['noise_share'], 0)} of games labelled noise"])
    add(table(crow, [2.2, 0.8, 1.2, 1.5, 1.2, 2.4]))
    S.append(P("<b>Reading the comparison.</b> K-Means++ has the best silhouette and Calinski-Harabasz. Ward is close behind. Complete and average linkage produce degenerate "
               "clusters (some with 1 to 19 games) because outliers chain together, so they are unusable here. Average linkage's low Davies-Bouldin comes from those tiny clusters, not from better segments. "
               "DBSCAN finds four dense regions but throws away about a fifth of the games as noise; game data has no clear density gaps, so it is a poor segmentation tool. "
               "We ship K-Means++."))

    # ---- 11
    S.append(P("11. Experiments E01–E10", H1))
    S.append(P("All supervised experiments use 5-fold cross-validation on the training split only; the test set is not touched. "
               "Tables are rounded and show the key columns; full CSVs and PNGs are in <font face='Courier'>reports/experiments/</font>."))

    def exp(code, title, question, setup, df, ren, concl, widths=None, dec=3, img_w=15.5, bold=()):
        S.append(P(f"{code}. {title}", H2))
        S.append(P(f"<b>Question.</b> {question}"))
        S.append(P(f"<b>Setup.</b> {setup}"))
        add(df_table(df, ren, dec, widths, fs=7.2, bold_rows=bold))
        png = EXP_DIR / (f"{code}_" + {"E01": "missing_values", "E02": "outliers", "E03": "scaling", "E04": "features", "E05": "pca",
                                        "E06": "tuning", "E07": "tree_vs_adaboost", "E08": "kmeans_init", "E09": "kmeans_vs_hierarchical",
                                        "E10": "release_month"}[code] + ".png")
        S.append(figure(png, img_w, f"Figure: {code} output."))
        S.append(P(f"<b>Conclusion.</b> {concl}"))

    e1 = E["E01"]
    e1i = e1.set_index("strategy")
    d1, m1, k1 = e1i.loc["drop rows with missing critic_score/year"], e1i.loc["median + missing indicator"], e1i.loc["KNN imputation (k=5) + indicator"]
    exp("E01", "Missing values", "How should the many missing scores, years and developers be handled?",
        "Five strategies, Logistic Regression (classification) and Linear Regression (regression), 5-fold CV.",
        e1, {"strategy": "Strategy", "rows_used": "Rows", "f1": "F1", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "fit_s": "Fit (s)", "rmse_log": "RMSE (log)", "r2_log": "R² (log)"},
        f"Dropping rows looks best on classification (PR-AUC {f3(d1['pr_auc'])} vs {f3(m1['pr_auc'])}), but this is not a fair win. It keeps only the {int(d1['rows_used']):,} games that have a critic score, "
        f"which are the easier half (hit rate {pct(X['review_hit'][1])} vs {pct(X['review_hit'][0])} for unreviewed games), and its regression RMSE is actually worse ({f3(d1['rmse_log'])} vs {f3(m1['rmse_log'])}). "
        f"It also cannot score any unreviewed game. On the full data, median imputation with a missing-indicator is best on every metric, though the gap to mean and median imputation is tiny. "
        f"KNN imputation is the slowest ({k1['fit_s']:.0f}s) and the worst. We use median + indicator.",
        [2.6, 0.8, 0.8, 0.9, 0.9, 0.8, 0.9, 0.9], bold=(4,))

    e2 = E["E02"]
    e2i = e2.set_index(["model", "target"])
    a, b = e2i.loc[("Linear Regression", "raw sales")], e2i.loc[("Linear Regression", "log1p(sales)")]
    exp("E02", "Outliers", "Do the huge hits hurt the regression models, and is a log transform or capping better than leaving them?",
        f"Linear Regression and a depth-8 tree trained on raw sales, sales capped at the 99th percentile, and log1p(sales); errors measured in millions after converting back. "
        f"{int(e2['iqr_outliers_in_target'].iloc[0]):,} training targets are IQR outliers.",
        e2.drop(columns="iqr_outliers_in_target"), {"model": "Model", "target": "Target", "mae_millions": "MAE (M)", "rmse_millions": "RMSE (M)", "median_abs_err": "Median abs. error (M)"},
        f"The log target is best for typical errors: Linear Regression's MAE drops from {f3(a['mae_millions'])}M to {f3(b['mae_millions'])}M and its median error from {f3(a['median_abs_err'])}M to {f3(b['median_abs_err'])}M (about 30% lower). "
        f"RMSE in millions does not improve, because back-transformed predictions underestimate the few mega-hits and RMSE is dominated by them. For the tree, capping gave a similar MAE to the log target. "
        "The outliers are genuine blockbusters, so we keep them and transform the target instead of deleting rows.",
        [2.2, 2.2, 1, 1, 1.4], img_w=16)

    e3 = E["E03"]
    e3i = e3.set_index("scaler")
    exp("E03", "Scaling", "Which algorithms need scaling, and which scaler is best?",
        "No scaling, StandardScaler, MinMax and Robust, with Logistic Regression, a depth-8 tree and K-Means (k=4; silhouette measured in one common standardised space so scores are comparable).",
        e3, {"scaler": "Scaler", "logreg_pr_auc": "Logistic PR-AUC", "logreg_cv_seconds": "Logistic CV time (s)", "tree_pr_auc": "Tree PR-AUC",
             "kmeans_silhouette_std_space": "K-Means silhouette", "kmeans_cluster_sizes": "K-Means cluster sizes"},
        f"Trees do not care (PR-AUC {f3(e3i.loc['standard', 'tree_pr_auc'])} for every scaler). Logistic Regression reaches about the same PR-AUC without scaling, but takes {e3i.loc['none', 'logreg_cv_seconds']:.0f}s instead of "
        f"{e3i.loc['standard', 'logreg_cv_seconds']:.1f}s (about {e3i.loc['none', 'logreg_cv_seconds'] / e3i.loc['standard', 'logreg_cv_seconds']:.0f}x slower) because the solver converges poorly on unscaled features. "
        f"K-Means suffers most: silhouette {f3(e3i.loc['none', 'kmeans_silhouette_std_space'])} unscaled against {f3(e3i.loc['standard', 'kmeans_silhouette_std_space'])} standardised, since the year (values around 2000) swamps the other features. "
        "Robust scaling gives a lopsided clustering. We use StandardScaler.",
        [0.8, 1, 1.1, 1, 1.1, 1.8], img_w=11)

    e4 = E["E04"]
    e4i = e4.set_index("feature_set")
    exp("E04", "Features", "Do engineered features help, and how much would leaked post-release data inflate the scores?",
        "Four feature sets, evaluated with LightGBM and Logistic Regression (and LightGBM regression).",
        e4[["feature_set", "n_inputs", "lgbm_f1", "lgbm_pr_auc", "logreg_f1", "logreg_pr_auc", "lgbm_rmse_log", "lgbm_r2_log"]],
        {"feature_set": "Feature set", "n_inputs": "Inputs", "lgbm_f1": "LGBM F1", "lgbm_pr_auc": "LGBM PR-AUC", "logreg_f1": "Logit F1", "logreg_pr_auc": "Logit PR-AUC",
         "lgbm_rmse_log": "LGBM RMSE (log)", "lgbm_r2_log": "LGBM R² (log)"},
        f"The row-level engineered features give a small gain (LightGBM PR-AUC {f3(e4i.iloc[0]['lgbm_pr_auc'])} to {f3(e4i.iloc[1]['lgbm_pr_auc'])}, R² {f3(e4i.iloc[0]['lgbm_r2_log'])} to {f3(e4i.iloc[1]['lgbm_r2_log'])}). "
        f"The track-record features are the big step: PR-AUC {f3(e4i.iloc[2]['lgbm_pr_auc'])} and R² {f3(e4i.iloc[2]['lgbm_r2_log'])}, with Logistic Regression PR-AUC rising from {f3(e4i.iloc[1]['logreg_pr_auc'])} to {f3(e4i.iloc[2]['logreg_pr_auc'])}. "
        f"How earlier games of the same franchise, publisher and studio sold is information a studio really has on launch day. "
        f"The leaked set lifts PR-AUC further to {f3(e4i.iloc[3]['lgbm_pr_auc'])} and R² to {f3(e4i.iloc[3]['lgbm_r2_log'])}, which is exactly why the policy excludes it: those columns only exist after release.",
        [2.7, 0.7, 0.8, 1, 0.8, 1, 1, 1], img_w=13)

    e5 = E["E05"]
    e5i = e5.set_index("components")
    exp("E05", "PCA", f"Can PCA shrink the {X['n_cols']} preprocessed columns without losing accuracy?",
        "PCA after preprocessing with 5, 10, 20, 40, 80 and all components; Logistic Regression and Linear Regression, 5-fold CV.",
        e5[["components", "explained_variance", "logreg_f1", "logreg_pr_auc", "linreg_rmse_log", "linreg_r2_log"]],
        {"components": "Components", "explained_variance": "Variance kept", "logreg_f1": "Logit F1", "logreg_pr_auc": "Logit PR-AUC", "linreg_rmse_log": "Linear RMSE (log)", "linreg_r2_log": "Linear R² (log)"},
        f"Every reduction lowers the scores. 80 components keep {pct(e5i.loc['80', 'explained_variance'])} of the variance but PR-AUC still falls from {f3(e5i.loc[e5i.index[-1], 'logreg_pr_auc'])} to {f3(e5i.loc['80', 'logreg_pr_auc'])}; "
        f"5 components keep only {pct(e5i.loc['5', 'explained_variance'], 0)} and drop PR-AUC to {f3(e5i.loc['5', 'logreg_pr_auc'])}. The input is mostly sparse one-hot columns, so there is little redundancy to remove and "
        "fit time barely improves. PCA is not used in the final models.",
        [1, 1, 0.9, 1, 1.1, 1.1], img_w=15)

    e6 = E["E06"]
    e6i = e6.set_index("model")
    exp("E06", "Hyper-parameter tuning", "How much does GridSearchCV improve a model over its defaults?",
        "Decision Tree grid (depth, min samples per leaf, criterion; 40 combinations) and LightGBM grid (trees, learning rate, leaves, min child samples; 24 combinations); scoring PR-AUC, 5-fold CV.",
        e6, {"model": "Model", "default_pr_auc": "Default PR-AUC", "tuned_pr_auc": "Tuned PR-AUC", "gain": "Gain", "combinations": "Combos", "best_params": "Best parameters"},
        f"Tuning matters most for the high-variance model: the Decision Tree gains {f3(e6i.loc['Decision Tree', 'gain'])} PR-AUC because the default tree grows until it memorises the training data. "
        f"LightGBM, already well regularised, gains only {f3(e6i.loc['LightGBM', 'gain'])}. The tuned scores are slightly optimistic because the same folds picked the winner; the test-set results in sections 8–9 are the honest numbers. "
        "The production grids in train.py are smaller than this experiment's.",
        [1.1, 1, 1, 0.7, 0.7, 3.2], img_w=10.5)

    e7 = E["E07"]
    e7i = e7.set_index("setting")
    exp("E07", "Decision Tree vs AdaBoost", "Is a boosted ensemble of weak trees better than one tree, and how does each overfit?",
        "Trees of depth 1 to unlimited; AdaBoost on depth-2 trees with 10 to 400 rounds (learning rate 0.5). Train and 5-fold CV PR-AUC.",
        e7, {"model": "Model", "setting": "Setting", "train_pr_auc": "Train PR-AUC", "cv_pr_auc": "CV PR-AUC", "overfit_gap": "Gap"},
        f"A single tree overfits badly as it deepens: unlimited depth scores {f3(e7i.loc['max_depth=None', 'train_pr_auc'])} on training data but only {f3(e7i.loc['max_depth=None', 'cv_pr_auc'])} in CV (gap {f2(e7i.loc['max_depth=None', 'overfit_gap'])}); "
        f"its best CV result is {f3(e7i.loc['max_depth=6', 'cv_pr_auc'])} at depth 6. AdaBoost with 400 depth-2 trees reaches CV {f3(e7i.loc['n_estimators=400', 'cv_pr_auc'])} with a gap of only {f2(e7i.loc['n_estimators=400', 'overfit_gap'])}. "
        "Combining many weak learners that each fix the previous one's mistakes generalises much better than one deep tree. The curve is still rising at 400 rounds, so more rounds could help slightly.",
        [2, 1.8, 1, 1, 0.8], img_w=15.5)

    e8 = E["E08"]
    e8i = e8.set_index("init")
    exp("E08", "K-Means initialisation", "Does k-means++ initialisation beat random initialisation?",
        "K-Means with k = 5, a single initialisation per run, 20 seeds for each method; we compare inertia, iterations and time.",
        e8, {"init": "Init", "mean_inertia": "Mean inertia", "std_inertia": "Std", "best_inertia": "Best", "worst_inertia": "Worst", "mean_iterations": "Mean iterations", "mean_seconds": "Mean time (s)"},
        f"No advantage on this data. Both methods reach the same best inertia ({e8i.loc['k-means++', 'best_inertia']:,.0f}), need about the same iterations ({e8i.loc['k-means++', 'mean_iterations']:.1f} vs {e8i.loc['random', 'mean_iterations']:.1f}), "
        f"and random's mean inertia is even slightly lower ({e8i.loc['random', 'mean_inertia']:,.0f} vs {e8i.loc['k-means++', 'mean_inertia']:,.0f}); k-means++ is slower per run because seeding costs time. "
        "With six well-separated features and n_init = 10 in the final model, random starts also find the good solution. We still use k-means++ because it is the standard, safe default and the project requires it, "
        "but we do not claim it helped here.",
        [1, 1.2, 0.8, 1, 1, 1.1, 1.1], dec=3, img_w=14)

    e9 = E["E09"]
    exp("E09", "K-Means vs hierarchical clustering", "Which clustering method gives better segments for k = 2 to 8?",
        "K-Means++ (n_init 10) vs agglomerative with ward linkage on a 5,000-game sample (hierarchical needs O(n²) memory); silhouette, Davies-Bouldin, Calinski-Harabasz and the adjusted Rand index (ARI) between the two.",
        e9, {"k": "k", "kmeans_silhouette": "KM silhouette", "ward_silhouette": "Ward silhouette", "kmeans_davies_bouldin": "KM DB", "ward_davies_bouldin": "Ward DB",
             "kmeans_calinski": "KM CH", "ward_calinski": "Ward CH", "agreement_ARI": "ARI"},
        f"K-Means is better on the Calinski-Harabasz index at {X['e09_ch_wins']} of {X['e09_n']} values of k, and on silhouette at {X['e09_sil_wins']} and Davies-Bouldin at {X['e09_db_wins']} "
        f"(at k = 6: silhouette {f3(e9.set_index('k').loc[6, 'kmeans_silhouette'])} vs {f3(e9.set_index('k').loc[6, 'ward_silhouette'])}). The two methods agree moderately (ARI {f2(e9.set_index('k').loc[6, 'agreement_ARI'])} at k = 6), "
        "so the segment structure is real, not an artefact of one algorithm. Hierarchical clustering's strengths are the dendrogram and no need to fix k in advance; its cost is memory, so we ran it on a sample.",
        [0.4, 1, 1, 0.9, 0.9, 1, 1, 0.8], img_w=15.5)

    e10 = E["E10"].set_index("set")
    mt = X["e10_match"]
    g_all = e10.loc["all rows: + month features", "pr_auc"] - e10.loc["all rows: current features", "pr_auc"]
    g_sub = e10.loc["matched rows only: + month features", "pr_auc"] - e10.loc["matched rows only: current features", "pr_auc"]
    exp("E10", "Release month from a second source", "The models had stopped improving with tuning. Does new information, the release month, help?",
        "Release dates come from a 2024 VGChartz scrape on Kaggle (asaniczka/video-game-sales-2024), matched on title + platform (year within 1) and otherwise on title + year. "
        f"{pct(mt['matched'])} of games matched ({pct(mt['matched_hits'])} of hits, {pct(mt['matched_non_hits'])} of non-hits, so matching does not favour hits). "
        "Tuned LightGBM, title-grouped 5-fold CV on the training split, averaged over two fold seeds. Month features: month, Q4 flag and weeks before Christmas. "
        "The matched-rows comparison checks that the gain is not just from which games found a date.",
        E["E10"], {"set": "Feature set", "rows": "Rows", "pr_auc": "PR-AUC", "rmse_log": "RMSE (log)"},
        f"The month helps on both tasks: PR-AUC +{g_all:.3f} on all rows and +{g_sub:.3f} on matched rows only, and RMSE falls from {e10.loc['all rows: current features', 'rmse_log']:.4f} to {e10.loc['all rows: + month features', 'rmse_log']:.4f}. "
        "A flag for 'date found' adds nothing, so the gain comes from the month itself. This is several times larger than any tuning change in the last round, which supports the view that the models were limited by data, not settings. "
        "October and November launches are hits far more often; December is weak because it misses most of the holiday buying. We adopted month and the Q4 flag (the app asks for a month, not a full date). "
        "The final test numbers in sections 8 and 9 include them.",
        [3.2, 0.8, 1, 1], dec=4, img_w=15.5)

    # ---- 12
    S.append(P("12. Application and deployment", H1))
    S.append(P("<b>Live deployment.</b> The app is deployed on Streamlit Community Cloud at "
               "<font face='Courier'>https://video-game-success-predictor.streamlit.app</font>, built from the public repository "
               "<font face='Courier'>https://github.com/OmarDiaa5/video-game-success-predictor</font> (Python 3.13, the pinned requirements.txt and the trained models in the repository; nothing is retrained on the server). "
               "Every push to the main branch redeploys it. The cloud file system is temporary, so the prediction history there resets when the app restarts."))
    S.append(P("<b>Streamlit app</b> (<font face='Courier'>app/streamlit_app.py</font>), seven pages:"))
    add(bullets([
        "<b>Overview</b>: project summary, the cleaning report, the leakage policy and test metrics for every model.",
        "<b>EDA dashboard</b>: interactive plotly charts (games per year, sales by platform family, distributions, publishers, genres, critic score vs sales) with filters.",
        "<b>Predict</b>: manual form (platform and genre required; the rest optional) or CSV upload; choice of regression and classification model; adjustable threshold; "
        "SHAP explanation of each prediction; warnings for bad input; download of results as CSV.",
        "<b>Threshold lab</b>: slider that updates precision, recall, F1, the confusion matrix and the precision-recall curve live.",
        "<b>Segments</b>: segment profiles, silhouette and inertia by k, and the K-Means vs agglomerative vs DBSCAN comparison.",
        "<b>Experiments</b>: every E01–E10 table and figure.",
        "<b>History</b>: every stored prediction, with CSV export."]))
    S.append(P("<b>Handling messy input.</b> Uploads pass through the same clean and engineer functions as the training data. Column order and case do not matter, extra columns are ignored, "
               "text in numeric fields and impossible years become missing, unknown categories go to the 'infrequent' bucket, and only rows without platform or genre are skipped, each with a warning. "
               "<font face='Courier'>samples/games_messy.csv</font> shows this."))
    add(table([["Method and path", "What it does"],
               ["GET /health", "Status and whether the models are loaded"],
               ["GET /models", "Available regression and classification models, best model, thresholds"],
               ["POST /predict", "JSON list of games, optional model names and threshold; returns predicted sales (millions), hit probability, hit decision and segment, plus warnings"],
               ["POST /predict/csv", "Same, from an uploaded CSV file"],
               ["/docs", "Automatic interactive documentation (FastAPI)"]], [1.4, 4.5]))
    add(bullets([
        "<b>SQLite.</b> Every prediction from the app or API is stored (time, source, inputs as JSON, outputs, models, threshold) in <font face='Courier'>data/predictions.db</font>; the path can be changed with VGS_DB_FILE.",
        "<b>Docker.</b> A Dockerfile (python:3.13-slim) and docker-compose.yml start the app on port 8501 and the API on 8000, sharing a volume for the database. "
        "<b>Docker is not installed on the development machine, so the images were not built or run locally; these files are provided but untested.</b>",
        "<b>Tests.</b> pytest covers the cleaning fixes, feature engineering, clean and messy sample predictions, the missing-column error and the API endpoints.",
        f"<b>Artifacts.</b> Models trained {meta['trained_at'][:10]} with scikit-learn {meta['sklearn_version']}; best models: {meta['best_model']['regression']} (regression) and {meta['best_model']['classification']} (classification)."]))

    # ---- 13
    S.append(P("13. Bonus challenges", H1))
    S.append(P("The brief asks for any three; we completed five."))
    add(table([["Challenge", "What we built", "Where"],
               ["Explainable AI (SHAP)", "Per-prediction explanation (top features, green up / red down) and global mean |SHAP| importance. TreeExplainer for LightGBM and trees, LinearExplainer for linear models, KernelExplainer for AdaBoost", "vgs/explain.py, Predict page"],
               ["Dynamic decision threshold", "Slider updates precision, recall, F1, confusion matrix and PR curve live", "Threshold lab page"],
               ["Database integration", "SQLite log of every prediction from app and API, viewable and exportable", "vgs/db.py, History page"],
               ["REST API", "FastAPI with typed request models, validation errors (422) and automatic docs", "api/main.py"],
               ["Docker", "One image, two services via docker compose (untested locally, see section 12)", "Dockerfile, docker-compose.yml, start.sh"]], [1.6, 4, 1.8]))

    # ---- 14
    S.append(P("14. Limitations and future work", H1))
    add(bullets([
        "<b>2016 snapshot.</b> The newest games are from 2016 and the market has changed (digital stores, live-service games, mobile). Predictions for a 2026 game extrapolate beyond the data. Releases also thin out after 2011 in this source.",
        "<b>Sales are physical retail only.</b> The sales figures are VGChartz estimates of boxed copies, so digital-only and mobile games, and most PC sales, are missing or understated.",
        f"<b>Critic score availability.</b> Only {pct(1 - ms_['Critic_Score'], 0)} of games have a score. We assume the score is known near launch; for a game far from release the studio must leave it empty and the prediction becomes less certain.",
        "<b>n_platforms looks slightly ahead.</b> In training it counts every platform the title ever appeared on, including later ports. In use, the studio enters the number it plans. The effect is probably small, but it is a mild look-ahead.",
        "<b>Split.</b> The split is grouped by title, so ports of one game never sit on both sides (a random split inflated PR-AUC by about 0.05). Sequels are still tested after earlier entries trained the model, which matches a studio planning a sequel. A time-based split (train on older years, test on the newest) would be stricter still.",
        f"<b>Modest accuracy.</b> R² of about {f2(rl['r2_log'])} and F1 of about {f2(lg['f1'])} leave a lot unexplained; marketing spend, brand strength and price are not in the data (release month was added in E10 and helped). One split and no confidence intervals: small differences between close models are not conclusive.",
        f"<b>Release month comes from a second scrape.</b> It is matched by title and platform, and {pct(1 - X['e10_match']['matched'], 0)} of games found no date; the model treats those as unknown. A few matches may pick the wrong edition. The app asks only for the month.",
        "<b>Hit definition and segments.</b> The 1M threshold is a choice. Segments use sales, so they describe the market rather than predict it.",
        "<b>Future work.</b> A time-based split; recent data including digital sales; probability calibration; prediction intervals (quantile regression); a segment model that does not use sales; building and testing the Docker images."]))

    doc = ReportDoc(str(REPORTS / "Technical_Report.pdf"), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.8 * cm, title="Video Game Success Predictor - Technical Report",
                            author="")
    doc.multiBuild(S, onFirstPage=on_page, onLaterPages=on_page)
    return REPORTS / "Technical_Report.pdf"


# ------------------------------------------------------------------ markdown -> PDF (small converter)
def inline(s):
    s = esc(s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"`(.+?)`", r"<font face='Courier'>\1</font>", s)
    return s


def md_to_pdf(md_text, out_path, title):
    S, para = [], []

    def flush():
        if para:
            S.append(Paragraph(inline(" ".join(para)), BODY))
            para.clear()
    for line in md_text.splitlines():
        if line.startswith("# "):
            flush(); S.append(Paragraph(inline(line[2:]), ParagraphStyle("mdt", parent=H1, fontSize=19, leading=23)))
        elif line.startswith("## "):
            flush(); S.append(Paragraph(inline(line[3:]), H1))
        elif line.startswith("### "):
            flush(); S.append(Paragraph(inline(line[4:]), H2))
        elif line.startswith("**Q"):
            flush(); S.append(Paragraph(inline(line), QSTY))
        elif line.startswith("- "):
            flush(); S.append(Paragraph(inline(line[2:]), BUL, bulletText="•"))
        elif not line.strip():
            flush()
        else:
            para.append(line.strip())
    flush()
    SimpleDocTemplate(str(out_path), pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                      bottomMargin=1.8 * cm, title=title, author="").build(S, onFirstPage=lambda c, d: None, onLaterPages=on_page)


def main():
    M, E, X = load()
    make_eda_figures(X)
    pdf = build_report(M, E, X)
    md, n = qa_content.build(M, E, X)
    (REPORTS / "QA_Sheet.md").write_text(md, encoding="utf-8")
    md_to_pdf(md, REPORTS / "QA_Sheet.pdf", "Q&A Sheet")
    print(f"wrote {pdf.name}, QA_Sheet.md ({n} questions), QA_Sheet.pdf")


if __name__ == "__main__":
    main()
