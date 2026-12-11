"""Estimate beat type from an image crop and check sensitivity to preprocessing."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d
from xgboost import XGBClassifier

from src.config import SAMPLE_RATE

from .config import ARTIFACTS
from .constants import CLASS_NAMES, N_SAMPLES
from .image import ImageBeat
from .inference import Predictor

IMAGE_MODEL_PATH = ARTIFACTS / "image_model.ubj"
TIMING_FEATURES = 6


@dataclass
class ImagePrediction:
    scores: np.ndarray
    image_label: str
    reference_label: str

    @property
    def estimate(self) -> str | None:
        if self.image_label == self.reference_label:
            return self.image_label
        return None


class ImagePredictor:
    def __init__(self, model: XGBClassifier, reference: Predictor):
        self.model = model
        self.reference = reference

    @classmethod
    def load(cls, path: Path = IMAGE_MODEL_PATH) -> "ImagePredictor":
        model = XGBClassifier(n_jobs=1)
        model.load_model(path)
        return cls(model, Predictor.load("xgboost"))

    def predict(self, beat: ImageBeat) -> ImagePrediction:
        waveform = beat.samples[:beat.sample_count]
        features = crop_features(waveform)
        # An isolated image crop does not contain neighboring beat intervals.
        row = np.pad(features, (0, TIMING_FEATURES), constant_values=np.nan)
        scores = self.model.predict_proba(row[None, :])[0]
        reference = self.reference.predict(reference_input(waveform)[None, :])
        return ImagePrediction(scores, CLASS_NAMES[scores.argmax()], str(reference.pred_names[0]))


def crop_features(waveform: np.ndarray) -> np.ndarray:
    """Measure morphology in a fixed window around the strongest local deflection."""
    smooth = gaussian_filter1d(waveform.astype(np.float64), 0.8, mode="nearest")
    excursion = maximum_filter1d(smooth, size=11) - minimum_filter1d(smooth, size=11)
    center = int(np.argmax(gaussian_filter1d(excursion, 1.5)))
    baseline = float(np.median(smooth))
    start, stop = max(0, center - 9), min(len(smooth), center + 10)
    peak = start + int(np.argmax(np.abs(smooth[start:stop] - baseline)))
    scale = max(float(np.ptp(smooth)), 1e-8)
    polarity = -1 if smooth[peak] < baseline else 1
    normalized = polarity * (smooth - baseline) / scale
    # Edge extension allows shorter crops while keeping the ECG's elapsed time scale.
    window = np.interp(np.arange(peak - 23, peak + 45), np.arange(len(smooth)), normalized)
    slope = np.diff(window)
    return np.concatenate([window, slope, np.abs(slope), [excursion.max() / scale]]).astype(np.float32)


def reference_input(waveform: np.ndarray) -> np.ndarray:
    """Place the main deflection near the start for the digital-waveform reference model."""
    smooth = gaussian_filter1d(waveform, 1)
    first = round(0.096 * SAMPLE_RATE)
    stop = min(len(waveform), round(0.4 * SAMPLE_RATE))
    baseline = np.median(waveform[:first])
    peak = first + int(np.argmax(np.abs(smooth[first:stop] - baseline)))
    start = max(0, peak - round(0.04 * SAMPLE_RATE))
    tail = waveform[start:]
    if smooth[peak] < baseline:
        tail = -tail
    normalized = (tail - tail.min()) / max(float(np.ptp(tail)), 1e-8)
    return np.pad(normalized, (0, N_SAMPLES - len(tail)))
