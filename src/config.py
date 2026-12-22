from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DETECTION_DIR = DATA_DIR / "detection"
OCR_DIR = DATA_DIR / "ocr"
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

# Detector training (defaults)
IMAGE_SIZE = 640
BATCH_SIZE = 16
MAX_EPOCHS = 50
EARLY_STOPPING_PATIENCE = 20
NUM_WORKERS = 4

# OCR crops: margin added around the plate box (fraction of box width/height, per side).
# Used both for the ground-truth crops (preprocess_ocr.py) and for the crops
# made from predicted boxes (evaluate_pipeline.py), so that OCR sees the same kind of input.
OCR_CROP_PADDING = 0.1

# OCR (TrOCR)
OCR_MODEL_NAME = "microsoft/trocr-small-printed"
OCR_BATCH_SIZE = 32
OCR_EPOCHS = 10
OCR_LEARNING_RATE = 5e-5
OCR_MAX_TARGET_LENGTH = 16  # token length of the target text (plates have 7 characters)
OCR_NUM_BEAMS = 4
