"""Módulo de Serviço: API REST que encapsula o modelo PMS treinado."""
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.config import API_INPUT_FEATURES, FEATURES, MODELS_DIR

STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    d = Path(os.environ.get("PMS_MODEL_DIR", MODELS_DIR))
    try:
        STATE["model"] = joblib.load(d / "pms_model.joblib")
        STATE["card"] = json.loads((d / "model_card.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        STATE.clear()
    yield
    STATE.clear()


app = FastAPI(title="PMS - Predição de Mudança de Software", version="1.0.0", lifespan=lifespan)


class FileMetrics(BaseModel):
    file: Optional[str] = Field(None, description="caminho do arquivo (apenas informativo)")
    n_changes: float = Field(..., ge=0, description="nº de commits que alteraram o arquivo na janela")
    lines_added: float = Field(..., ge=0)
    lines_removed: float = Field(..., ge=0)
    cc_accum: float = Field(..., ge=0, description="complexidade ciclomática acumulada na janela")
    n_authors: float = Field(..., ge=0)
    n_changes_3m: float = Field(..., ge=0, description="commits nos últimos 3 meses")
    cc_last: float = Field(..., ge=0, description="complexidade na última alteração")
    nloc_last: float = Field(..., ge=0, description="linhas de código na última alteração")
    age_days: float = Field(..., ge=0)
    days_since_last_change: float = Field(..., ge=0)


class PredictRequest(BaseModel):
    files: List[FileMetrics] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    file: Optional[str]
    probability_change: float
    will_change: bool


class PredictResponse(BaseModel):
    model: str
    threshold: float
    predictions: List[Prediction]


def _require_model():
    if "model" not in STATE:
        raise HTTPException(503, "Modelo não carregado. Rode: python -m src.model_pipeline.run")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model")
def model_info():
    _require_model()
    c = STATE["card"]
    return {k: c[k] for k in ["champion", "trained_at", "features", "threshold",
                              "feature_months", "label_months", "holdout_date", "holdout_metrics"]}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    _require_model()
    rows = [f.model_dump() for f in req.files]
    X = pd.DataFrame(rows)
    X["churn"] = X["lines_added"] + X["lines_removed"]
    X = X[FEATURES]
    thr = STATE["card"]["threshold"]
    proba = STATE["model"].predict_proba(X)[:, 1]
    preds = [Prediction(file=r["file"], probability_change=round(float(p), 4), will_change=bool(p >= thr))
             for r, p in zip(rows, proba)]
    return PredictResponse(model=STATE["card"]["champion"], threshold=thr, predictions=preds)
