from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DETECTION_DIR = DATA_DIR / "detection"
RESULTS_DIR = BASE_DIR / "results"

DATASET_ZIP = RAW_DIR / "tbFcZE-RodoSol-ALPR.zip"
DATASET_YAML = DETECTION_DIR / "dataset.yaml"
ANNOTATIONS_CSV = DETECTION_DIR / "annotations.csv"

# Reproducibility
DEFAULT_TRAIN_SEED = 83

# Dataset
SPLITS = ["train", "val", "test"]
CLASSES = ["license_plate"]

# Models
MODELS = [
    "yolo11s",
    "yolo11m",
    "rtdetr-l",
    "rtdetr-x",
]

# Training
IMAGE_SIZE = 640
BATCH_SIZE = 8
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 20
NUM_WORKERS = 4