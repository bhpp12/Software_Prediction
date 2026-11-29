"""Configuração central do projeto PMS (Predição de Mudança de Software)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

RAW_HISTORY = RAW_DIR / "history.csv"            # saída do PyDriller (1 linha = 1 arquivo em 1 commit)
CLEAN_HISTORY = PROCESSED_DIR / "history_clean.csv"
DATASET = PROCESSED_DIR / "dataset.csv"          # 1 linha = 1 arquivo em 1 data de corte
CLEANING_REPORT = REPORTS_DIR / "cleaning_report.json"

MODEL_FILE = MODELS_DIR / "pms_model.joblib"
MODEL_CARD = MODELS_DIR / "model_card.json"
EXPERIMENTS_FILE = MODELS_DIR / "experiments.csv"

# ---- Recorte dos dados (decisões documentadas em docs/racional_dados.md) ----
CODE_EXT = (".py",)
EXCLUDE_PATTERN = (
    r"(?:^|/)(?:tests?|testing|docs?|examples?|vendor|third_party|node_modules|"
    r"migrations|build|dist)(?:/|$)"
    r"|(?:^|/)(?:test_[^/]*|[^/]*_test\.[a-z]+|conftest\.py|[^/]*\.min\.js)$"
)
MAX_COMMIT_FILES = 50      # commits que tocam mais arquivos que isso (refactor em massa, reformatação) são descartados
FEATURE_MONTHS = 6         # janela de observação das métricas
LABEL_MONTHS = 3           # janela de rotulagem (aprox. "próxima release")
MAX_SPLITS = 12            # nº máximo de datas de corte (snapshots)

# ---- Modelo ----
FEATURES = [
    "n_changes", "lines_added", "lines_removed", "churn", "cc_accum", "n_authors",
    "n_changes_3m", "cc_last", "nloc_last", "age_days", "days_since_last_change",
]
API_INPUT_FEATURES = [f for f in FEATURES if f != "churn"]   # churn = added + removed (calculado na API)
TARGET = "changed_next"
SEED = 42
THRESHOLD = 0.5
