"""Shared interface for models consuming untransformed heartbeat arrays."""

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np


class BaseECGModel(ABC):
    name: str
    family: str

    @abstractmethod
    def fit(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, callbacks=None) -> dict:
        """Fit on a training split and monitor validation if provided."""

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return scores in AAMI class order."""

    def adjust_scores(self, scores: np.ndarray) -> np.ndarray:
        factors = self.options.get("decision_factors")
        if factors is None:
            return scores
        adjusted = scores * np.asarray(factors, dtype=scores.dtype)
        return adjusted / adjusted.sum(axis=1, keepdims=True)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)

    @abstractmethod
    def save(self, directory: Path) -> None:
        """Persist fitted state."""

    @classmethod
    @abstractmethod
    def load(cls, directory: Path):
        """Load a trusted bundle."""

    def param_count(self) -> int | None:
        return None
