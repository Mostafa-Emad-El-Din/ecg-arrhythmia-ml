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
