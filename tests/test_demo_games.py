import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgs import config as C  # noqa: E402
from vgs import demo  # noqa: E402
from vgs import predict as P  # noqa: E402

pytestmark = pytest.mark.skipif(not (C.MODELS_DIR / "metadata.json").exists(), reason="models not trained")
GAMES = demo.load()
TEST_SET = pd.read_csv(C.PROCESSED_DIR / "test_set.csv")


def test_demo_file_shape():
    assert 10 <= len(GAMES) <= 16
    assert len({g["id"] for g in GAMES}) == len(GAMES)
    assert {g["kind"] for g in GAMES} == {"real", "whatif"}
    assert sum(g["kind"] == "whatif" for g in GAMES) >= 2
    ok, n = demo.summary(GAMES)
    assert 0 < ok < n  # a mix of right calls and honest misses


@pytest.mark.parametrize("g", GAMES, ids=[g["id"] for g in GAMES])
def test_demo_game_inputs_are_allowed(g):
    assert set(g["inputs"]) == set(C.INPUT_COLUMNS)  # no sales, user score or other leaked columns
    choices = P.load_metadata()["choices"]
    assert g["inputs"]["platform"] in choices["platform"] and g["inputs"]["genre"] in choices["genre"]


@pytest.mark.parametrize("g", [g for g in GAMES if g["kind"] == "real"], ids=lambda g: g["id"])
def test_real_demo_game_is_held_out_with_real_outcome(g):
    i = g["inputs"]
    row = TEST_SET[(TEST_SET["name"] == i["name"]) & (TEST_SET["platform"] == i["platform"])
                   & (TEST_SET["year"] == i["year"])]
    assert len(row) == 1
    assert row.iloc[0]["global_sales"] == pytest.approx(g["real_sales_millions"], abs=0.005)
    assert int(row.iloc[0]["is_hit"]) == g["real_hit"] == int(g["real_sales_millions"] >= C.HIT_THRESHOLD_MILLIONS)
    assert g["correct"] == (g["expected"]["predicted_hit"] == g["real_hit"])


@pytest.mark.parametrize("g", GAMES, ids=[g["id"] for g in GAMES])
def test_model_still_matches_recorded_prediction(g):
    out, _ = P.predict(pd.DataFrame([g["inputs"]]))
    r, e = out.iloc[0], g["expected"]
    assert (r["regression_model"], r["classification_model"]) == (e["regression_model"], e["classification_model"])
    assert int(r["predicted_hit"]) == e["predicted_hit"]
    assert r["hit_probability"] == pytest.approx(e["hit_probability"], abs=0.01)
    assert r["predicted_sales_millions"] == pytest.approx(e["predicted_sales_millions"], rel=0.05, abs=0.02)
    assert r["segment"] == e["segment"]
