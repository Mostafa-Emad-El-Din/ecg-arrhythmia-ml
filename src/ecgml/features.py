"""Vectorized morphology, spectral, and wavelet features for single beats."""

import numpy as np

from src.preprocessing import FEATURE_NAMES as LEGACY_NAMES
from src.preprocessing import extract_ecg_features as legacy_features

from .constants import N_SAMPLES

ENGINEERED_NAMES = (
    *LEGACY_NAMES, "signal energy", "pre-peak minimum sample", "pre-peak minimum",
    "post-peak minimum sample", "post-peak minimum", "width at 25%", "width at 50%", "width at 75%",
    "pre-peak area", "post-peak area",
    *(f"segment {i + 1} {stat}" for i in range(10) for stat in ("mean", "std")),
    *(f"spectral power band {i + 1}" for i in range(5)), "spectral entropy",
)


def extract_features(beats: np.ndarray) -> np.ndarray:
    chunks = [_feature_block(beats[i:i + 4096]) for i in range(0, len(beats), 4096)]
    return np.concatenate(chunks) if chunks else np.empty((0, len(ENGINEERED_NAMES)), dtype=np.float32)


def _feature_block(x: np.ndarray) -> np.ndarray:
    indices = np.arange(N_SAMPLES)[None, :]
    peak = x.argmax(1)
    peak_height = x[np.arange(len(x)), peak]
    before = indices <= peak[:, None]
    after = indices >= peak[:, None]
    left_min = np.where(before, x, np.inf).argmin(1)
    right_min = np.where(after, x, np.inf).argmin(1)
    rows = np.arange(len(x))
    columns = [(x ** 2).sum(1), left_min, x[rows, left_min], right_min, x[rows, right_min]]
    floor = x.min(1)
    for fraction in (.25, .5, .75):
        below = x <= (floor + (peak_height - floor) * fraction)[:, None]
        left = np.where(before & below, indices, -1).max(1)
        right = np.where(after & below, indices, N_SAMPLES).min(1)
        columns.append(np.maximum(0, right - left - 1))
    columns.extend((np.where(before, x, 0).sum(1), np.where(after, x, 0).sum(1)))
    for segment in np.array_split(x, 10, axis=1):
        columns.extend((segment.mean(1), segment.std(1)))
    spectral_power = np.abs(np.fft.rfft(x - x.mean(1, keepdims=True), axis=1)) ** 2
    fractions = spectral_power / np.maximum(spectral_power.sum(1, keepdims=True), 1e-12)
    columns.extend(band.sum(1) for band in np.array_split(fractions, 5, axis=1))
    columns.append(-(fractions * np.log(fractions + 1e-12)).sum(1))
    return np.column_stack((legacy_features(x), *columns)).astype(np.float32)


def feature_names(mode: str) -> tuple[str, ...]:
    raw = tuple(f"sample {i}" for i in range(0, N_SAMPLES, 2 if mode == "both" else 1))
    if mode == "raw":
        return raw
    return ENGINEERED_NAMES + raw if mode == "both" else ENGINEERED_NAMES
