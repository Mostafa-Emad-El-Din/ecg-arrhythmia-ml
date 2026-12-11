"""Persist the same signal transformations for fitting and inference."""

import numpy as np
from scipy.signal import savgol_filter
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

from src.config import normalize as beat_minmax  # noqa: F401

from .constants import N_SAMPLES
from .features import extract_features


def validate_beats(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != N_SAMPLES or not np.isfinite(x).all():
        raise ValueError(f"Expected a finite array with shape (beats, {N_SAMPLES}).")
    return x


class BeatPreprocessor(TransformerMixin, BaseEstimator):
    """Optional smoothing, fixed feature map, and an optional training-fitted scaler."""

    def __init__(self, mode="raw", scale=False, smooth=False, window=7, poly=3):
        self.mode = mode
        self.scale = scale
        self.smooth = smooth
        self.window = window
        self.poly = poly

    def map_beats(self, x: np.ndarray) -> np.ndarray:
        x = validate_beats(x)
        if self.smooth:
            x = savgol_filter(x, self.window, self.poly, axis=1).astype(np.float32)
        if self.mode == "raw":
            return x
        features = extract_features(x)
        if self.mode == "both":
            return np.column_stack((features, x[:, ::2]))
        return features

    def fit(self, x: np.ndarray, y: np.ndarray | None = None):
        self.scaler_ = StandardScaler().fit(self.map_beats(x)) if self.scale else None
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        mapped = self.map_beats(x)
        return self.scaler_.transform(mapped) if self.scaler_ is not None else mapped

    def fit_transform(self, x: np.ndarray, y: np.ndarray | None = None, **params) -> np.ndarray:
        mapped = self.map_beats(x)
        self.scaler_ = StandardScaler() if self.scale else None
        return self.scaler_.fit_transform(mapped) if self.scaler_ is not None else mapped
