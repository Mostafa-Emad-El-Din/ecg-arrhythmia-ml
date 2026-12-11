"""Training-only label weighting and majority-class capping."""

import numpy as np
from imblearn.under_sampling import RandomUnderSampler

from src.preprocessing import class_weights, rebalance

__all__ = ["cap_normal", "rebalance", "weights"]


def weights(y: np.ndarray, exponent: float = 1) -> np.ndarray:
    values = class_weights(y) ** exponent
    return (values / values[np.unique(y)].mean()).astype(np.float32)


def cap_normal(x: np.ndarray, y: np.ndarray, cap: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if int((y == 0).sum()) <= cap:
        return x, y
    return RandomUnderSampler(sampling_strategy={0: cap}, random_state=seed).fit_resample(x, y)
