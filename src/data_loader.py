import shutil

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset
import torch

from .config import LENGTH, PUBLIC, RAW, SAMPLES, SEED


def read_numeric_csv(source, *, nrows=None):
    # Keep the label's precision until it has passed integer validation.
    dtypes = dict.fromkeys(range(LENGTH), np.float32)
    dtypes[LENGTH] = np.float64
    return pd.read_csv(source, header=None, dtype=dtypes, nrows=nrows, float_precision="round_trip")


def read_beats(path, n_classes=5):
    if not path.exists():
        raise FileNotFoundError(f"Missing {path.name}. Place the Kaggle ECG CSVs in {RAW}.")
    frame = read_numeric_csv(path)
    samples = frame.iloc[:, :-1].to_numpy(dtype=np.float32)
    if frame.shape[1] != LENGTH + 1 or not np.isfinite(samples).all():
        raise ValueError(f"{path.name} must have {LENGTH} finite samples and one label per row.")
    labels = frame.iloc[:, -1].to_numpy()
    if not np.isin(labels, np.arange(n_classes)).all():
        raise ValueError(f"{path.name} contains an invalid label.")
    return samples, labels.astype(np.int64)


def load_mitbih(raw=RAW):
    return read_beats(raw / "mitbih_train.csv"), read_beats(raw / "mitbih_test.csv")


def split_train(x, y):
    return train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)


def load_ptb(raw=RAW):
    normal, normal_labels = read_beats(raw / "ptbdb_normal.csv", n_classes=2)
    abnormal, abnormal_labels = read_beats(raw / "ptbdb_abnormal.csv", n_classes=2)
    if np.any(normal_labels != 0) or np.any(abnormal_labels != 1):
        raise ValueError("Expected only label 0 in ptbdb_normal.csv and only label 1 in ptbdb_abnormal.csv.")
    x = np.concatenate([normal, abnormal])
    y = np.concatenate([normal_labels, abnormal_labels])
    return split_train(x, y)


def tensor_dataset(x, y):
    return TensorDataset(torch.as_tensor(x[:, None, :].copy()), torch.as_tensor(y))


def export_samples(train, test):
    rng = np.random.default_rng(SEED)
    for label, (x, y), name, per_class in [
        (False, test, "sample_inference_beats.csv", 5),
        (True, train, "sample_new_labeled_beats.csv", 50),
    ]:
        ids = np.concatenate([rng.choice(np.flatnonzero(y == i), per_class, replace=False) for i in range(5)])
        values = np.column_stack([x[ids], y[ids]]) if label else x[ids]
        for target in (SAMPLES, PUBLIC / "samples"):
            target.mkdir(parents=True, exist_ok=True)
        np.savetxt(SAMPLES / name, values, delimiter=",", fmt="%.7g")
        shutil.copy2(SAMPLES / name, PUBLIC / "samples" / name)
