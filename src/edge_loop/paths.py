from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "configs" / "default.yaml"
MODELS_DIR = ROOT / "models"
DATA_DIR = ROOT / "data"
VIDEO_DIR = DATA_DIR / "videos"
OUTPUT_DIR = ROOT / "outputs"
EXPERIMENTS_DIR = ROOT / "experiments"
METRICS_CSV = EXPERIMENTS_DIR / "metrics.csv"
