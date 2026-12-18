"""Paths, constants and the feature schema shared by training, the app and the API."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "Video_Games_Sales_as_at_22_Dec_2016.csv"
# Release dates (Kaggle asaniczka/video-game-sales-2024, a 2024 VGChartz scrape), joined by title + platform.
RELEASE_DATES_FILE = ROOT / "data" / "external" / "vgchartz2024" / "vgchartz-2024.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
EXPERIMENTS_DIR = ROOT / "reports" / "experiments"
FIGURES_DIR = ROOT / "reports" / "figures"
DB_FILE = Path(os.environ.get("VGS_DB_FILE", ROOT / "data" / "predictions.db"))

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
HIT_THRESHOLD_MILLIONS = 1.0   # a "hit" sells at least 1M copies worldwide
SNAPSHOT_YEAR = 2016           # the dataset was scraped in Dec 2016

# Leakage policy: only information known on launch day may be an input.
REGIONAL_SALES = ["na_sales", "eu_sales", "jp_sales", "other_sales"]  # they sum to the target
POST_RELEASE = ["user_score", "user_count"]                            # accumulate after launch

# What a user types in (the app form, CSV upload and API all use this schema).
INPUT_COLUMNS = ["name", "platform", "year", "genre", "publisher", "developer",
                 "rating", "critic_score", "critic_count", "n_platforms", "release_month"]
REQUIRED_INPUT = ["platform", "genre"]

# Model features after engineering.
BASE_NUM_FEATURES = ["year", "critic_score", "critic_count", "n_platforms",
                     "platform_age", "developer_count",
                     # release month (1-12, optional) and holiday quarter; added after E10
                     "release_month", "release_q4"]
# Track record from strictly earlier years (vgs/history.py), so it is known on launch day.
HISTORY_FEATURES = ["franchise_prev_games", "franchise_prev_log_sales", "franchise_prev_hit_rate",
                    "publisher_prev_games", "publisher_prev_log_sales", "publisher_prev_hit_rate",
                    "developer_prev_games", "developer_prev_log_sales", "platform_prev_year_sales",
                    # kept after vgs.feature_search (other candidate groups lowered CV scores)
                    "franchise_prev_max_log_sales", "franchise_last_log_sales", "franchise_years_since_last",
                    "franchise_recent_games", "franchise_recent_log_sales"]
NUM_FEATURES = BASE_NUM_FEATURES + HISTORY_FEATURES
BIN_FEATURES = ["is_franchise", "dev_is_publisher", "is_handheld"]
# `publisher` also feeds a fitted "publisher_size" feature inside the pipeline (features.py).
CAT_FEATURES = ["platform", "genre", "rating", "platform_family", "publisher", "developer"]
MODEL_FEATURES = NUM_FEATURES + BIN_FEATURES + CAT_FEATURES

# Clustering describes the market, so it may use sales (actual, or predicted for a new game).
CLUSTER_FEATURES = ["log_sales", "critic_score", "critic_count_log", "has_reviews",
                    "year", "n_platforms"]

PLATFORM_FAMILY = {
    **dict.fromkeys(["NES", "SNES", "N64", "GC", "Wii", "WiiU", "GB", "GBA", "DS", "3DS"], "Nintendo"),
    **dict.fromkeys(["PS", "PS2", "PS3", "PS4", "PSP", "PSV"], "Sony"),
    **dict.fromkeys(["XB", "X360", "XOne"], "Microsoft"),
    **dict.fromkeys(["GEN", "SCD", "SAT", "DC", "GG"], "Sega"),
    "PC": "PC",
}
HANDHELDS = {"GB", "GBA", "DS", "3DS", "PSP", "PSV", "GG", "WS"}
PLATFORM_LAUNCH = {  # first release year; PC has none, so its age is left missing
    "2600": 1977, "NES": 1983, "SNES": 1990, "N64": 1996, "GC": 2001, "Wii": 2006,
    "WiiU": 2012, "GB": 1989, "GBA": 2001, "DS": 2004, "3DS": 2011, "PS": 1994,
    "PS2": 2000, "PS3": 2006, "PS4": 2013, "PSP": 2004, "PSV": 2011, "XB": 2001,
    "X360": 2005, "XOne": 2013, "GEN": 1988, "SCD": 1991, "SAT": 1994, "DC": 1998,
    "GG": 1990, "NG": 1990, "WS": 1999, "3DO": 1993, "TG16": 1987, "PCFX": 1994,
}
