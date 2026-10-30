"""Raporlardaki deney ayarları; öğrenilen model parametreleri değildir."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "ml-1m"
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
