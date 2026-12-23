from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "ml-1m"
ML32M_DATA_DIR = PROJECT_ROOT / "data" / "ml-32m"
CONTENT_DATA_DIR = PROJECT_ROOT / "data" / "content_based"
CONTENT_MODELS_DIR = PROJECT_ROOT / "models" / "content_based"
CONTENT_RESULTS_DIR = PROJECT_ROOT / "results" / "content_based"
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results" / "runs"
SPLIT_SEED = 42
TOP_K = 10
LIKE_THRESHOLD = 4
SMOOTHING_M = 20
DIMENSIONS = (4, 8, 16)
TRAINING_SETTINGS = {
    "maksimum_epoch": 50,
    "kontrol_araligi": 5,
    "ogrenme_orani": 0.01,
    "duzenlilestirme": 0.05,
    "seed": 42,
}

