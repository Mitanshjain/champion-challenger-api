from pathlib import Path

# Fraction of traffic routed to the Challenger model (0.10 = 10%)
CHALLENGER_TRAFFIC_PERCENT: float = 0.10

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent  # -> app/
MODELS_DIR = BASE_DIR / "models"
LOGS_DIR = BASE_DIR / "logs"

CHAMPION_MODEL_PATH = MODELS_DIR / "champion_model.pkl"
CHALLENGER_MODEL_PATH = MODELS_DIR / "challenger_model.pkl"
PREDICTIONS_DB_PATH = LOGS_DIR / "predictions.db"