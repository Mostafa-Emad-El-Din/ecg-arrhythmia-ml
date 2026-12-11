"""Predict from trusted bundles and validate incoming heartbeat CSV files."""

import csv
import io
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import BinaryIO, TextIO

import numpy as np

from .constants import CLASS_NAMES, N_SAMPLES
from .preprocessing import validate_beats
from .registry import Registry

MAX_BYTES = 50_000_000
MAX_ROWS = 50_000


class ECGInputError(ValueError):
    pass


@dataclass
class BeatsFrame:
    X: np.ndarray
    y: np.ndarray | None
    warnings: list[str]
    row_numbers: np.ndarray


@dataclass
class PredictionResult:
    labels: np.ndarray
    probs: np.ndarray
    pred_names: np.ndarray
    confidence: np.ndarray
    latency_ms: float


class Predictor:
    def __init__(self, model, meta: dict):
        self.model = model
        self.meta = meta

    @classmethod
    def load(cls, model_id: str, registry: Registry | None = None):
        from .train import load_bundle

        registry = registry or Registry()
        meta = registry.get(model_id)
        return cls(load_bundle(registry.path(model_id), meta["name"]), meta)

    def predict(self, X: np.ndarray) -> PredictionResult:
        x = validate_beats(X)
        start = perf_counter()
        scores = self.model.predict_proba(x)
        latency = (perf_counter() - start) * 1000
        labels = scores.argmax(1)
        return PredictionResult(labels, scores, np.asarray(CLASS_NAMES)[labels], scores.max(1), latency)


def _text(file: bytes | str | Path | BinaryIO | TextIO) -> str:
    if isinstance(file, (Path, str)):
        with Path(file).open("rb") as source:
            return _text(source)
    if not isinstance(file, bytes):
        if hasattr(file, "seek"):
            file.seek(0)
        file = file.read(MAX_BYTES + 1)
    if isinstance(file, str):
        file = file.encode("utf-8")
    if len(file) > MAX_BYTES:
        raise ECGInputError("Use a CSV of 50 MB or less.")
    try:
        return file.decode("utf-8-sig")
    except UnicodeDecodeError as error:
        raise ECGInputError("Save the CSV as UTF-8 and try again.") from error


def _is_header(row: list[str]) -> bool:
    samples = [value.strip() for value in row[:N_SAMPLES]]
    if samples in ([str(i) for i in range(N_SAMPLES)], [str(i + 1) for i in range(N_SAMPLES)]):
        return True
    # Require named columns across the whole row so a malformed first beat isn't silently dropped.
    return all(value and value[0].isalpha() and value.lower() not in {"nan", "inf", "infinity"}
               for value in samples)


def read_beats_csv(file_or_path: bytes | str | Path | BinaryIO | TextIO, *, drop_invalid: bool = False) -> BeatsFrame:
    reader = csv.reader(io.StringIO(_text(file_or_path)), strict=True)
    x = np.empty((MAX_ROWS, N_SAMPLES), dtype=np.float32)
    y = np.empty(MAX_ROWS, dtype=np.int64)
    lines = np.empty(MAX_ROWS, dtype=np.int64)
    width, valid, rows, invalid = None, 0, 0, 0
    try:
        for row in reader:
            line = reader.line_num
            if not row or len(row) == 1 and not row[0].strip():
                continue
            if width is None:
                width = len(row)
                if width not in (N_SAMPLES, N_SAMPLES + 1):
                    raise ECGInputError(f"CSV line {line} has {width} columns. Use 187 samples and an optional label.")
                if _is_header(row):
                    continue
            rows += 1
            if rows > MAX_ROWS:
                raise ECGInputError("Use a CSV with at most 50,000 beats.")
            try:
                if len(row) != width:
                    raise ValueError(f"expected {width} columns and found {len(row)}")
                with np.errstate(over="ignore", invalid="ignore"):
                    values = np.asarray(row[:N_SAMPLES], dtype=np.float32)
                if not np.isfinite(values).all():
                    raise ValueError("samples must be finite")
                if width == N_SAMPLES + 1:
                    label = float(row[N_SAMPLES])
                    if label not in range(5):
                        raise ValueError("label must be an integer from 0 to 4")
                    y[valid] = int(label)
            except (ValueError, OverflowError) as error:
                if not drop_invalid:
                    raise ECGInputError(f"Invalid beat on CSV line {line}: {error}.") from error
                invalid += 1
                continue
            x[valid], lines[valid] = values, line
            valid += 1
    except csv.Error as error:
        raise ECGInputError(f"Invalid CSV syntax near line {reader.line_num}: {error}.") from error
    if not valid:
        raise ECGInputError("No valid heartbeat rows were found.")
    x = x[:valid].copy()
    warnings = [f"Skipped {invalid:,} invalid rows."] if invalid else []
    if x.min() < 0 or x.max() > 1:
        warnings.append("Samples fall outside the training range [0, 1]. You can normalize each beat.")
    return BeatsFrame(x, y[:valid].copy() if width == N_SAMPLES + 1 else None, warnings, lines[:valid].copy())
