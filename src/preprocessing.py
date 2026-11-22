import numpy as np
import pywt
from scipy.stats import iqr

from .config import LENGTH, SEED, normalize

BANDS = ("a4", "d4", "d3", "d2", "d1")
FEATURE_NAMES = (
    "mean", "std", "min", "max", "range", "median", "iqr", "skew", "kurtosis",
    "rms", "zero crossings", "peak sample", "area",
    *(f"window {index + 1} {stat}" for index in range(5) for stat in ("mean", "std")),
    *(f"{band} {stat}" for band in BANDS for stat in ("mean", "std", "energy", "max abs", "entropy")),
)


def denoise_ecg_wavelet(beats):
    coeffs = pywt.wavedec(np.asarray(beats, dtype=np.float32), "db4", level=4, axis=1)
    detail = coeffs[-1]
    scale = np.median(np.abs(detail - np.median(detail, axis=1, keepdims=True)), axis=1, keepdims=True) / 0.67448975
    threshold = scale * np.sqrt(2 * np.log(LENGTH))
    shrunk = [np.sign(c) * np.maximum(np.abs(c) - threshold, 0) for c in coeffs[1:]]
    return pywt.waverec([coeffs[0], *shrunk], "db4", axis=1)[:, :LENGTH].astype(np.float32)


def extract_ecg_features(beats):
    x = normalize(beats)
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    standardized = (x - mean[:, None]) / np.maximum(std[:, None], 1e-6)
    columns = [
        mean, std, x.min(1), x.max(1), np.ptp(x, axis=1), np.median(x, axis=1), iqr(x, axis=1),
        (standardized ** 3).mean(1), (standardized ** 4).mean(1) - 3,
        np.sqrt((x * x).mean(1)), (np.diff(np.signbit(standardized), axis=1)).mean(1),
        x.argmax(1) / (LENGTH - 1), np.trapezoid(x, axis=1) / (LENGTH - 1),
    ]
    for chunk in np.array_split(x, 5, axis=1):
        columns.extend([chunk.mean(1), chunk.std(1)])
    for band in pywt.wavedec(x, "db4", axis=1, level=4):
        square = band ** 2
        energy = square.sum(1)
        p = square / np.maximum(energy[:, None], 1e-12)
        columns.extend([band.mean(1), band.std(1), energy, np.abs(band).max(1), -(p * np.log(p + 1e-12)).sum(1)])
    return np.column_stack(columns).astype(np.float32)


def class_weights(labels, count=5):
    frequency = np.bincount(labels, minlength=count)
    return (len(labels) / (count * np.maximum(frequency, 1))).astype(np.float32)


def rebalance(x, y, limit=20_000):
    from imblearn.over_sampling import SMOTE
    from imblearn.under_sampling import RandomUnderSampler

    labels, counts = np.unique(y, return_counts=True)
    target = min(limit, counts.max())
    grow = {label: target for label, count in zip(labels, counts) if 2 <= count < target}
    shrink = {label: target for label, count in zip(labels, counts) if count > target}
    if grow:
        x, y = SMOTE(sampling_strategy=grow, k_neighbors=min(5, min(counts) - 1), random_state=SEED).fit_resample(x, y)
    if shrink:
        x, y = RandomUnderSampler(sampling_strategy=shrink, random_state=SEED).fit_resample(x, y)
    return x, y
