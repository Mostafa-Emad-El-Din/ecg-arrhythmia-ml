from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"
PUBLIC = ROOT / "web" / "public"
SAMPLES = ROOT / "data" / "samples"
LENGTH = 187
SAMPLE_RATE = 125
SEED = 42
CLASSES = ("N", "S", "V", "F", "Q")
NAMES = ("Normal", "Supraventricular ectopic", "Ventricular ectopic", "Fusion", "Unclassifiable or paced")
MODEL_NAMES = ("svm", "rf", "xgb", "mlp", "cnn", "hybrid")


def normalize(beats):
    values = np.asarray(beats, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != LENGTH or not np.isfinite(values).all():
        raise ValueError(f"Expected finite heartbeat samples in rows of {LENGTH}.")
    scaled = values.astype(np.float64)
    low = scaled.min(axis=1, keepdims=True)
    width = scaled.max(axis=1, keepdims=True) - low
    return ((scaled - low) / np.maximum(width, 1e-6)).astype(np.float32)
