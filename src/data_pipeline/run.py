"""Executa o pipeline de dados: extração -> limpeza -> dataset."""
import argparse

from src.config import FEATURE_MONTHS, LABEL_MONTHS, MAX_SPLITS, RAW_HISTORY
from src.data_pipeline.build_dataset import build_dataset
from src.data_pipeline.clean import clean_history
from src.data_pipeline.extract import extract_history, parse_date

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Pipeline de dados PMS")
    ap.add_argument("--repo", help="caminho local (ou URL) do repositório Git")
    ap.add_argument("--since", help="YYYY-MM-DD (opcional): início do histórico extraído")
    ap.add_argument("--to", help="YYYY-MM-DD (opcional): fim do histórico extraído")
    ap.add_argument("--skip-extract", action="store_true", help="reaproveita data/raw/history.csv")
    ap.add_argument("--feature-months", type=int, default=FEATURE_MONTHS)
    ap.add_argument("--label-months", type=int, default=LABEL_MONTHS)
    ap.add_argument("--max-splits", type=int, default=MAX_SPLITS)
    a = ap.parse_args()

    if not a.skip_extract:
        if not a.repo:
            ap.error("--repo é obrigatório (ou use --skip-extract)")
        extract_history(a.repo, parse_date(a.since), parse_date(a.to))
    elif not RAW_HISTORY.exists():
        ap.error(f"{RAW_HISTORY} não existe; rode sem --skip-extract")

    clean_history()
    build_dataset(fm=a.feature_months, lm=a.label_months, max_splits=a.max_splits)
