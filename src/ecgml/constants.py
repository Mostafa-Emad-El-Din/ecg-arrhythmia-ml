"""Names and formats shared by data, evaluation, and the app."""

from src.config import CLASSES as CLASS_NAMES
from src.config import LENGTH
from src.config import NAMES

N_SAMPLES = LENGTH
CLASS_LONG = dict(zip(CLASS_NAMES, NAMES, strict=True))
CLASS_COLORS = dict(zip(CLASS_NAMES, ("#30c7ac", "#6ba4ff", "#f9828e", "#f5bf69", "#b9a0ff"), strict=True))
CLASS_IDS = tuple(range(len(CLASS_NAMES)))
MODEL_LABELS = {
    "svm_rbf": "RBF SVM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp": "MLP",
    "cnn1d": "1D-CNN",
}
MODEL_IDS = tuple(MODEL_LABELS)
DEEP_IDS = {"mlp": "mlp", "cnn1d": "cnn"}
DISCLAIMER = "Educational/research prototype. Not a medical device. Not for clinical decisions."

WEB_IDS = (
    "xgboost-s-moderate", "svm_rbf-optimized", "random_forest-optimized",
    "mlp-optimized", "cnn1d-optimized",
)
