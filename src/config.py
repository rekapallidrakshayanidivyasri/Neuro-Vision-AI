"""Central configuration for NeuroVision AI – Brain MRI Analysis Platform."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_ROOT / "dataset" / "Brain Tumor MRI"
SPLIT_MANIFEST_PATH = PROJECT_ROOT / "dataset" / "split_manifest.csv"

MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "efficientnet_b0_head_weights.npz"
MODEL_METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVALUATION_RESULTS_PATH = MODELS_DIR / "evaluation_results.json"
CONFUSION_MATRIX_PATH = MODELS_DIR / "confusion_matrix.png"
TRAINING_CURVES_PATH = MODELS_DIR / "training_curves.png"

# Canonical 4-class order matching dataset/split_manifest.csv label_idx (0, 1, 2, 3)
CLASS_NAMES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
TUMOR_CLASSES = {"Glioma", "Meningioma", "Pituitary"}
NO_TUMOR_CLASS = "No Tumor"

# Model input specification
MODEL_NAME = "EfficientNetB0"
MODEL_VERSION = "1.0.0-efficientnetb0-tf"
IMG_SIZE = (224, 224)
INPUT_SHAPE = (224, 224, 3)
USE_ROI_CROP = True

# Experimental review flagging threshold (NOT clinically validated)
CONFIDENCE_THRESHOLD = 0.70

# Supported upload formats (explicitly enforced on backend & frontend)
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}
MAX_FILE_SIZE_MB = 15
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024
MAX_MULTI_SLICE_FILES = 25
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 8192

# Research safety disclaimer
DISCLAIMER_TEXT = (
    "NeuroVision AI is a research prototype. Its predictions are not confirmed "
    "medical diagnoses. Radiologist review is required."
)

THRESHOLD_DISCLAIMER = (
    "The 70% confidence threshold and experimental flagging rule are research "
    "heuristics only and are not clinically validated."
)
