from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
LOGS = ROOT / "logs"
REPORTS = ROOT / "reports"
TRACKING_URI = "sqlite:///" + (ROOT / "mlflow.db").as_posix()
MODEL_NAME = "digits-3-8"
API_URL = "http://127.0.0.1:5000"

SEED = 42
FEATURES = [f"pixel_{i}" for i in range(64)]
DRIFT_THRESHOLD = 0.25
MIN_F1 = 0.85
B_PERCENT = 50
MIN_GROUP_SIZE = 40
ALPHA = 0.05
