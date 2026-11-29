"""Demonstração do serviço: pega arquivos reais do dataset e consulta a API.

  1) uvicorn api.main:app --port 8000
  2) python demo.py
"""
import argparse

import pandas as pd
import requests

from src.config import API_INPUT_FEATURES, DATASET, TARGET

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--n", type=int, default=10)
a = ap.parse_args()

print("GET /health ->", requests.get(f"{a.url}/health").json())
info = requests.get(f"{a.url}/model").json()
print(f"GET /model  -> campeão: {info['champion']} | métricas no holdout: "
      f"{ {k: round(v, 3) for k, v in info['holdout_metrics'][info['champion']].items()} }")

df = pd.read_csv(DATASET)
sample = df[df.split_date == df.split_date.max()].sample(a.n, random_state=1)
payload = {"files": [{"file": r.file, **{f: float(getattr(r, f)) for f in API_INPUT_FEATURES}}
                     for r in sample.itertuples()]}
resp = requests.post(f"{a.url}/predict", json=payload)
resp.raise_for_status()

out = pd.DataFrame(resp.json()["predictions"])
out["real"] = sample[TARGET].values
print("\nPOST /predict (ordenado por probabilidade de mudança):")
print(out.sort_values("probability_change", ascending=False).to_string(index=False))

print("\nExemplo de erro de validação (valor negativo):")
bad = {"files": [{**payload["files"][0], "n_changes": -1}]}
print(requests.post(f"{a.url}/predict", json=bad).status_code, "(422 esperado)")
