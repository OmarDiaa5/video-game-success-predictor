"""REST API for the video-game success predictor.  Run:  uvicorn api.main:app --port 8000"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402
from fastapi import FastAPI, File, HTTPException, UploadFile  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from vgs import db, predict as P  # noqa: E402

app = FastAPI(title="Video Game Success Predictor", version="1.0",
              description="Predicts global sales (millions), hit probability and market segment "
                          "for a game using only information known before release.")

EXAMPLE_GAME = {"name": "Galaxy Raiders 2", "platform": "PS4", "year": 2016, "genre": "Shooter",
                "publisher": "Electronic Arts", "developer": "DICE", "rating": "M",
                "critic_score": 84, "critic_count": 70, "n_platforms": 3,
                "release_month": 11}


class Game(BaseModel):
    name: str | None = None
    platform: str
    genre: str
    year: float | None = None
    publisher: str | None = None
    developer: str | None = None
    rating: str | None = None
    critic_score: float | None = Field(None, description="0-100")
    critic_count: float | None = None
    n_platforms: float | None = None
    release_month: float | None = Field(None, description="1-12; leave out if unknown")


class PredictRequest(BaseModel):
    games: list[Game] = Field(min_length=1)
    regression_model: str | None = None
    classification_model: str | None = None
    threshold: float | None = Field(None, ge=0, le=1)
    model_config = {"json_schema_extra": {"examples": [{"games": [EXAMPLE_GAME], "threshold": 0.5}]}}


class PredictResponse(BaseModel):
    predictions: list[dict]
    warnings: list[str]


def _run(df: pd.DataFrame, reg=None, clf=None, thr=None) -> PredictResponse:
    try:
        out, warnings = P.predict(df, reg, clf, thr)
    except P.InputError as e:
        raise HTTPException(422, str(e))
    except (KeyError, FileNotFoundError):
        raise HTTPException(503, "Models are not available. Run `python -m vgs.train` first.")
    db.log_predictions(out, "api")
    return PredictResponse(predictions=out.astype(object).where(out.notna(), None).to_dict("records"),
                           warnings=warnings)


@app.get("/health")
def health():
    return {"status": "ok", "models_loaded": (P.C.MODELS_DIR / "metadata.json").exists()}


@app.get("/models")
def models():
    try:
        meta = P.load_metadata()
    except FileNotFoundError:
        raise HTTPException(503, "Models are not available. Run `python -m vgs.train` first.")
    return {"regression": P.available_models("regression"),
            "classification": P.available_models("classification"),
            "best": meta["best_model"], "thresholds": meta["thresholds"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    df = pd.DataFrame([g.model_dump() for g in req.games])
    return _run(df, req.regression_model, req.classification_model, req.threshold)


@app.post("/predict/csv", response_model=PredictResponse)
async def predict_csv(file: UploadFile = File(...), regression_model: str | None = None,
                      classification_model: str | None = None, threshold: float | None = None):
    try:
        df = pd.read_csv(io.BytesIO(await file.read()))
    except Exception:
        raise HTTPException(422, "Could not read the file as a CSV.")
    return _run(df, regression_model, classification_model, threshold)
