"""Read the original files and build deterministic, bounded app fixtures."""

from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from src.data_loader import read_beats

from .config import ARTIFACTS, RAW, SHIPPED, load_config
from .constants import CLASS_NAMES
from .utils import write_json

TRAIN_FILE = "mitbih_train.csv"
TEST_FILE = "mitbih_test.csv"
EXPECTED = {TRAIN_FILE: 87_554, TEST_FILE: 21_892}


def load_mitbih(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    path = Path(path)
    x, y = read_beats(path)
    if path.name in EXPECTED and len(y) != EXPECTED[path.name]:
        raise ValueError(f"{path.name} contains {len(y):,} rows. Expected {EXPECTED[path.name]:,}.")
    return x, y


def load_training(path: str | Path = RAW / TRAIN_FILE) -> tuple[np.ndarray, np.ndarray]:
    if Path(path).resolve().name != TRAIN_FILE:
        raise ValueError(f"Training requires {TRAIN_FILE}.")
    return load_mitbih(path)


def stratified_split(x: np.ndarray, y: np.ndarray, val_size: float = 0.2, seed: int = 42) -> tuple:
    return train_test_split(x, y, test_size=val_size, random_state=seed, stratify=y)


def subset(x: np.ndarray, y: np.ndarray, size: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    if size >= len(y):
        return x, y
    ids, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=seed)
    return x[ids], y[ids]


def counts(y: np.ndarray) -> dict:
    return dict(zip(CLASS_NAMES, np.bincount(y, minlength=5).tolist(), strict=True))


def training_partitions(x: np.ndarray, y: np.ndarray, settings: dict) -> tuple:
    seed = settings["seed"]
    x, demo_x, y, demo_y = stratified_split(x, y, settings["demo_reserve"], seed)
    return stratified_split(x, y, settings["validation_fraction"], seed), (demo_x, demo_y)


def row_keys(x: np.ndarray) -> np.ndarray:
    contiguous = np.ascontiguousarray(x + np.float32(0))
    return contiguous.view(np.dtype((np.void, contiguous.dtype.itemsize * contiguous.shape[1]))).ravel()


def duplicate_summary(train: np.ndarray, test: np.ndarray) -> dict:
    train_keys, test_keys = row_keys(train), row_keys(test)
    return {
        "train_repeated_rows": len(train) - len(np.unique(train_keys)),
        "test_repeated_rows": len(test) - len(np.unique(test_keys)),
        "test_rows_also_in_train": int(np.isin(test_keys, train_keys).sum()),
    }


def build_shipped(settings: dict | None = None) -> dict:
    settings = settings or load_config()
    seed = settings["seed"]
    (train_x, _, train_y, _), (demo_x, demo_y) = training_partitions(*load_training(), settings)
    test_x, test_y = load_mitbih(RAW / TEST_FILE)
    rng = np.random.default_rng(seed)
    caps = [5200, 1800, 1250, 700, 1150]
    replay = np.concatenate([
        rng.choice(ids, size=min(len(ids), cap), replace=False)
        for i, cap in enumerate(caps) if len(ids := np.flatnonzero(train_y == i))
    ])
    demo = rng.permutation(np.concatenate([rng.choice(np.flatnonzero(test_y == i), 20, replace=False)
                                            for i in range(5)]))
    SHIPPED.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SHIPPED / "base_subset.npz", X=train_x[replay], y=train_y[replay])
    quick_x, quick_y = subset(test_x, test_y, 5000, seed)
    np.savez_compressed(SHIPPED / "test_subset.npz", X=quick_x, y=quick_y)
    np.savetxt(SHIPPED / "sample_beats_unlabeled.csv", test_x[demo], fmt="%.9g", delimiter=",")
    np.savetxt(SHIPPED / "sample_beats_labeled.csv", np.column_stack([test_x[demo], test_y[demo]]),
               fmt="%.9g", delimiter=",")
    np.savetxt(SHIPPED / "sample_retrain.csv", np.column_stack([demo_x, demo_y]), fmt="%.9g", delimiter=",")
    manifest = {"replay": counts(train_y[replay]), "quick_test": counts(quick_y), "demo_upload": counts(demo_y)}
    write_json(ARTIFACTS / "eda" / "shipped_data.json", manifest)
    return manifest
