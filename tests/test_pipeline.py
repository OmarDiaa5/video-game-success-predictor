import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vgs import config as C  # noqa: E402
from vgs import predict as P  # noqa: E402
from vgs.data import clean, engineer  # noqa: E402

SAMPLES = ROOT / "samples"
needs_models = pytest.mark.skipif(not (C.MODELS_DIR / "metadata.json").exists(),
                                  reason="models not trained")


def raw_frame(**over):
    row = {"Name": "Test Game 2", "platform": "PS4", "Year_of_Release": 2015, "genre": "Action",
           "publisher": "Unknown", "critic_score": 80, "user_score": "tbd", "rating": "K-A",
           "global_sales": 1.0}
    row.update(over)
    return pd.DataFrame([row])


def test_cleaning_fixes_entries():
    out = clean(raw_frame())
    assert np.isnan(out.loc[0, "user_score"])           # tbd -> NaN
    assert out.loc[0, "rating"] == "E"                  # K-A -> E
    assert pd.isna(out.loc[0, "publisher"])             # Unknown -> NaN


@pytest.mark.parametrize("year", [2030, 1850])
def test_impossible_years_become_nan(year):
    assert np.isnan(clean(raw_frame(Year_of_Release=year)).loc[0, "year"])


def test_year_before_console_launch_is_nan():
    assert np.isnan(clean(raw_frame(platform="PS4", Year_of_Release=1990)).loc[0, "year"])


def test_engineer_features():
    df = engineer(clean(raw_frame(Name="Mario Kart 8", developer="Nintendo, Retro", platform="WiiU",
                                  publisher="Nintendo")))
    r = df.iloc[0]
    assert r["platform_family"] == "Nintendo" and r["is_handheld"] == 0
    assert r["platform_age"] == 3 and r["is_franchise"] == 1
    assert r["developer_count"] == 2 and r["developer"] == "Nintendo"
    assert r["n_platforms"] == 1


@pytest.mark.parametrize("month, q4", [("11", 1.0), (3, 0.0), ("13", None), ("soon", None), (None, None)])
def test_release_month_parsed_and_holiday_flag(month, q4):
    r = engineer(clean(raw_frame(release_month=month))).iloc[0]
    if q4 is None:
        assert pd.isna(r["release_month"]) and pd.isna(r["release_q4"])
    else:
        assert r["release_q4"] == q4


def test_history_uses_only_earlier_years():
    from vgs.history import add_history, build_history
    past = pd.DataFrame({"name": ["Halo 2", "Halo 3", "Halo 3"], "platform": ["XB", "X360", "PC"],
                         "year": [2004.0, 2007.0, 2007.0], "publisher": ["MS"] * 3,
                         "developer": ["Bungie"] * 3, "genre": ["Shooter"] * 3,
                         "global_sales": [8.0, 12.0, 0.5]})
    past = past.assign(log_sales=np.log1p(past["global_sales"]), is_hit=1)
    out = add_history(past, build_history(past))
    assert out.loc[0, "franchise_prev_games"] == 0            # nothing before 2004
    assert np.isnan(out.loc[0, "franchise_prev_log_sales"])
    # Halo 3 sees only Halo 2 (2004), not itself or its same-year PC port.
    assert out.loc[1, "franchise_prev_games"] == np.log1p(1)
    assert out.loc[1, "franchise_prev_log_sales"] == pytest.approx(np.log1p(8.0))
    assert out.loc[1, "platform_prev_year_sales"] == 0        # no X360 sales listed for 2006


@needs_models
def test_predict_clean_sample():
    out, warns = P.predict(pd.read_csv(SAMPLES / "games_clean_example.csv"))
    assert len(out) == 10 and out["hit_probability"].between(0, 1).all()
    assert (out["predicted_sales_millions"] >= 0).all() and out["segment"].notna().all()


@needs_models
def test_predict_messy_sample_warns_and_skips_bad_row():
    out, warns = P.predict(pd.read_csv(SAMPLES / "games_messy.csv"))
    assert len(out) == 8  # the row with no genre is skipped
    text = " ".join(warns)
    assert "Skipped 1 row" in text and "Ignored unknown columns" in text and "Switch" in text


@needs_models
def test_predict_missing_required_raises():
    with pytest.raises(P.InputError, match="genre"):
        P.predict(pd.read_csv(SAMPLES / "games_missing_required.csv"))


@pytest.fixture
def client(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setattr(C, "DB_FILE", tmp_path / "test.db")
    from api.main import app
    return TestClient(app)


def test_api_health(client):
    assert client.get("/health").json()["status"] == "ok"


@needs_models
def test_api_models_and_predict(client):
    assert "best" in client.get("/models").json()
    body = {"games": [{"platform": "PS4", "genre": "Shooter", "year": 2016, "critic_score": 85}]}
    r = client.post("/predict", json=body)
    assert r.status_code == 200
    assert 0 <= r.json()["predictions"][0]["hit_probability"] <= 1


@needs_models
def test_api_csv_and_422(client):
    with open(SAMPLES / "games_clean_example.csv", "rb") as f:
        assert client.post("/predict/csv", files={"file": ("g.csv", f, "text/csv")}).status_code == 200
    with open(SAMPLES / "games_missing_required.csv", "rb") as f:
        assert client.post("/predict/csv", files={"file": ("g.csv", f, "text/csv")}).status_code == 422
    assert client.post("/predict", json={"games": [{"platform": "PS4"}]}).status_code == 422
