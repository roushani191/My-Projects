"""
Central configuration. Every other script imports from here,
so you only ever change settings in ONE place.
"""

from pathlib import Path

# ---------------- Paths (independent of where you run the script from) ----------------
ROOT = Path(__file__).resolve().parent.parent

# Folder that directly contains the 6 class folders (cardboard, glass, ...).
# Change this if your unzipped dataset folder has a different name.
RAW_DIR = ROOT / "data" / "raw" / "dataset-resized"

PROCESSED_DIR = ROOT / "data" / "processed"
TRAIN_DIR = PROCESSED_DIR / "train"
VAL_DIR = PROCESSED_DIR / "val"
TEST_DIR = PROCESSED_DIR / "test"
CUSTOM_TEST_DIR = ROOT / "data" / "custom_test"   # your own photos, same class-folder layout

MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ---------------- Dataset ----------------
CLASS_NAMES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]  # alphabetical
NUM_CLASSES = len(CLASS_NAMES)
IMG_EXTS = (".jpg", ".jpeg", ".png")
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# ---------------- Training ----------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

EPOCHS_BASELINE = 30      # baseline CNN trained from scratch
EPOCHS_HEAD = 10          # transfer learning phase 1 (frozen base)
EPOCHS_FINE = 15          # transfer learning phase 2 (fine-tuning)
LR_BASELINE = 1e-3
LR_HEAD = 1e-3
LR_FINE = 1e-5
FINE_TUNE_LAST_N = 30     # how many of the base model's last layers to unfreeze

# ---------------- Models ----------------
MODEL_NAMES = ["baseline", "mobilenetv2", "resnet50v2", "efficientnetb0"]


def model_path(name: str) -> Path:
    return MODELS_DIR / f"{name}.keras"


# ---------------- Prediction / demo ----------------
CONF_THRESHOLD = 0.60     # below this, the app says "Uncertain" instead of guessing

BIN_MAP = {
    "cardboard": "Recyclable (dry) bin",
    "glass": "Recyclable (dry) bin",
    "metal": "Recyclable (dry) bin",
    "paper": "Recyclable (dry) bin",
    "plastic": "Recyclable (dry) bin",
    "trash": "General waste bin",
}
