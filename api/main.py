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

# Dicionário global em memória para armazenar o modelo carregado e seus metadados durante o ciclo de vida da API
STATE = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Gerencia a inicialização e o encerramento da aplicação FastAPI."""
    # Obtém o diretório dos modelos via variável de ambiente ou usa o padrão definido em config.py
    d = Path(os.environ.get("PMS_MODEL_DIR", MODELS_DIR))
    try:
        # Carrega o pipeline/modelo serializado (joblib) e o cartão de metadados (JSON) para a memória
        STATE["model"] = joblib.load(d / "pms_model.joblib")
        STATE["card"] = json.loads((d / "model_card.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        # Caso os arquivos não existam ainda, limpa o estado para evitar falhas na subida do servidor
        STATE.clear()
    
    yield  # Ponto em que a API fica ativa recebendo requisições
    
    # Limpa os recursos da memória ao desligar o servidor
    STATE.clear()


# Inicializa a instância principal da API vinculada ao gerenciador de ciclo de vida
app = FastAPI(
    title="PMS - Predição de Mudança de Software",
    version="1.0.0",
    lifespan=lifespan
)


# --- Modelos de Dados (Schemas Pydantic para validação de entrada e saída) ---

class FileMetrics(BaseModel):
    """Representa as métricas históricas e estruturais de um único arquivo de código."""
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
    """Payload de entrada da rota /predict, aceitando um lote de 1 a 1000 arquivos."""
    files: List[FileMetrics] = Field(..., min_length=1, max_length=1000)


class Prediction(BaseModel):
    """Resultado individual da predição para um arquivo."""
    file: Optional[str]
    probability_change: float  # Probabilidade calculada pelo modelo (0.0 a 1.0)
    will_change: bool          # Classificação binária final baseada no threshold


class PredictResponse(BaseModel):
    """Payload de saída contendo o nome do modelo, o limiar utilizado e a lista de predições."""
    model: str
    threshold: float
    predictions: List[Prediction]


# --- Funções Auxiliares ---

def _require_model():
    """Verifica se o modelo está carregado em memória; caso contrário, retorna erro HTTP 503."""
    if "model" not in STATE:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Rode: python -m src.model_pipeline.run"
        )


# --- Endpoints da API ---

@app.get("/health")
def health():
    """Endpoint de verificação de saúde (healthcheck) para monitoramento da API."""
    return {"status": "ok", "model_loaded": "model" in STATE}


@app.get("/model")
def model_info():
    """Retorna os metadados e métricas de avaliação do modelo campeão atualmente em produção."""
    _require_model()
    c = STATE["card"]
    return {
        k: c[k] for k in [
            "champion", "trained_at", "features", "threshold",
            "feature_months", "label_months", "holdout_date", "holdout_metrics"
        ]
    }


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    """Recebe métricas de arquivos, calcula features derivadas e retorna a probabilidade de mudança."""
    _require_model()
    
    # Converte os objetos Pydantic recebidos em dicionários e cria um DataFrame do pandas
    rows = [f.model_dump() for f in req.files]
    X = pd.DataFrame(rows)
    
    # Engenharia de features em tempo real: calcula o churn total (linhas adicionadas + removidas)
    X["churn"] = X["lines_added"] + X["lines_removed"]
    
    # Garante que as colunas estejam exatamente na ordem esperada pelo modelo treinado
    X = X[FEATURES]
    
    # Recupera o limiar (threshold) ótimo definido durante o treinamento
    thr = STATE["card"]["threshold"]
    
    # Executa a inferência extraindo apenas a probabilidade da classe positiva (índice 1 = vai mudar)
    proba = STATE["model"].predict_proba(X)[:, 1]
    
    # Monta a lista de objetos de resposta aplicando o threshold para definir o booleano `will_change`
    preds = [
        Prediction(
            file=r["file"],
            probability_change=round(float(p), 4),
            will_change=bool(p >= thr)
        )
        for r, p in zip(rows, proba)
    ]
    
    return PredictResponse(
        model=STATE["card"]["champion"],
        threshold=thr,
        predictions=preds
    )