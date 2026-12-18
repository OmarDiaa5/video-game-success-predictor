"""SQLite log of every prediction made through the app or the API."""
import json
import sqlite3
from datetime import datetime

import pandas as pd

from . import config as C

OUT_COLS = ["predicted_sales_millions", "hit_probability", "predicted_hit", "segment",
            "regression_model", "classification_model", "threshold"]
SCHEMA = """CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT, source TEXT, inputs TEXT,
    predicted_sales_millions REAL, hit_probability REAL, predicted_hit INTEGER, segment TEXT,
    regression_model TEXT, classification_model TEXT, threshold REAL)"""


def _connect() -> sqlite3.Connection:
    C.DB_FILE.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(C.DB_FILE)
    con.execute(SCHEMA)
    return con


def log_predictions(out: pd.DataFrame, source: str) -> int:
    """Store each output row; `source` is 'app-manual', 'app-csv' or 'api'."""
    now = datetime.now().isoformat(timespec="seconds")
    rows = []
    for _, r in out.iterrows():
        inputs = {c: (None if pd.isna(r[c]) else r[c]) for c in C.INPUT_COLUMNS if c in out.columns}
        rows.append((now, source, json.dumps(inputs, default=str),
                     *[r[c].item() if hasattr(r[c], "item") else r[c] for c in OUT_COLS]))
    with _connect() as con:
        con.executemany("INSERT INTO predictions (created_at, source, inputs, "
                        + ", ".join(OUT_COLS) + ") VALUES (?,?,?," + ",".join("?" * len(OUT_COLS)) + ")", rows)
    return len(rows)


def recent(n: int = 200) -> pd.DataFrame:
    con = _connect()
    try:
        return pd.read_sql_query("SELECT * FROM predictions ORDER BY id DESC LIMIT ?", con, params=(n,))
    finally:
        con.close()
