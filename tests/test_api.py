import json

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier

from src.config import API_INPUT_FEATURES, FEATURES


@pytest.fixture()
def client(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.integers(0, 50, size=(200, len(FEATURES))), columns=FEATURES)
    y = (X["n_changes"] > 25).astype(int)
    joblib.dump(RandomForestClassifier(n_estimators=10, random_state=0).fit(X, y), tmp_path / "pms_model.joblib")
    (tmp_path / "model_card.json").write_text(json.dumps({
        "champion": "teste", "threshold": 0.5, "trained_at": "x", "features": FEATURES,
        "feature_months": 6, "label_months": 3, "holdout_date": "x", "holdout_metrics": {}}))
    monkeypatch.setenv("PMS_MODEL_DIR", str(tmp_path))
    from api.main import app
    with TestClient(app) as c:
        yield c


def _file(**kw):
    base = {f: 10 for f in API_INPUT_FEATURES}
    return {"file": "a.py", **base, **kw}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict_ok(client):
    r = client.post("/predict", json={"files": [_file(n_changes=40), _file(n_changes=1)]})
    assert r.status_code == 200
    preds = r.json()["predictions"]
    assert len(preds) == 2 and all(0 <= p["probability_change"] <= 1 for p in preds)


def test_predict_validation(client):
    assert client.post("/predict", json={"files": [_file(n_changes=-5)]}).status_code == 422
