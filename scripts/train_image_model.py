"""Rebuild the image model from a local copy of PhysioNet MIT-BIH v1.0.0.

Install wfdb==6.3.0 in the training environment, then run this script with
the directory containing the .hea, .dat and .atr files. Streamlit only loads
the resulting XGBoost artifact.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import wfdb
from scipy.ndimage import gaussian_filter1d
from scipy.signal import resample_poly
from xgboost import XGBClassifier

from src.ecgml.config import load_config
from src.ecgml.image_prediction import IMAGE_MODEL_PATH, TIMING_FEATURES, crop_features

CLASS_BY_SYMBOL = {symbol: index for index, symbols in enumerate(("NLRej", "AaJS", "VE", "F", "/fQ"))
                   for symbol in symbols}
VALIDATION = set("106 114 119 124 220 223 107".split())
# Records 201 and 202 are from the same subject, so both stay in the test set.
TEST = set("100 103 104 105 111 113 117 121 123 200 201 202 210 212 213 214 219 221 222 228 231 232 233 234".split())


def read_crops(path: Path, rng: np.random.Generator, training: bool):
    header = wfdb.rdheader(str(path))
    if "MLII" in header.sig_name:
        channel = header.sig_name.index("MLII")
    elif header.record_name in {"102", "104"}:
        channel = 0
    else:
        return
    values = wfdb.rdrecord(str(path), channels=[channel]).p_signal[:, 0]
    waveform = resample_poly(values, 25, 72)
    annotation = wfdb.rdann(str(path), "atr")
    symbols = np.array([CLASS_BY_SYMBOL.get(symbol, -1) for symbol in annotation.symbol])
    positions = np.rint(annotation.sample[symbols >= 0] * 125 / 360).astype(int)
    labels = symbols[symbols >= 0]
    intervals = np.diff(positions)
    for label in range(5):
        eligible = np.flatnonzero(labels == label)
        limit = (900 if label == 0 else 1800) if training else 125
        selected = rng.choice(eligible, min(len(eligible), limit), replace=False)
        for index in selected:
            center = positions[index]
            if center < 45 or center + 77 >= len(waveform) or index == 0 or index + 1 == len(positions):
                continue
            previous, following = intervals[index - 1:index + 1].tolist()
            if min(previous, following) < 23:
                continue
            before = min(rng.integers(16, 37), previous - 8)
            after = min(rng.integers(42, 64), following - 8)
            if before + after < 40:
                continue
            crop = waveform[center - before:center + after].copy()
            spread = np.ptp(crop)
            if spread <= 0:
                continue
            if training:
                if rng.random() < 0.25:
                    crop = -crop
                crop += spread * (rng.normal(0, 0.012, len(crop))
                                  + np.linspace(-1, 1, len(crop)) * rng.normal(0, 0.025))
                crop = gaussian_filter1d(crop, rng.uniform(0.3, 1))
                if rng.random() < 0.08:
                    crop = crop[max(0, before - rng.integers(0, 5)):]
            neighboring_intervals = intervals[max(0, index - 6):min(index + 5, len(intervals))]
            timing = np.array([previous, following, np.median(neighboring_intervals)], dtype=np.float32) / 125
            if training:
                timing = timing * rng.normal(1, 0.02, 3)
            yield crop, timing, label


def train(directory: Path, output: Path) -> None:
    seed = load_config()["seed"]
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for header in sorted(directory.glob("*.hea")):
        if header.stem in TEST:
            continue
        is_training = header.stem not in VALIDATION
        split = training if is_training else validation
        split.extend(read_crops(header.with_suffix(""), rng, is_training))
    frequency = np.bincount([label for _, _, label in training], minlength=5)
    if not np.all(frequency):
        raise ValueError("Training requires the complete MIT-BIH v1.0.0 record directory.")
    print(f"Training and validation crops by class: {frequency.tolist()} and "
          f"{np.bincount([label for _, _, label in validation], minlength=5).tolist()}")
    rows = []
    for crop, (previous, following, typical), _ in training:
        ratios = [previous / typical, following / typical, previous / following]
        rows.append(np.concatenate([crop_features(crop), [previous, following, typical], ratios]))
    measured = np.stack(rows).astype(np.float32)
    isolated = measured.copy()
    isolated[:, -TIMING_FEATURES:] = np.nan
    labels = np.array([label for _, _, label in training] * 2)
    weights = (frequency.max() / frequency[labels]) ** 0.62
    model = XGBClassifier(n_estimators=250, max_depth=5, learning_rate=0.085, subsample=0.9,
                          colsample_bytree=0.9, n_jobs=4, random_state=seed)
    model.fit(np.concatenate([measured, isolated]), labels, sample_weight=weights)
    model.save_model(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("--output", type=Path, default=IMAGE_MODEL_PATH)
    arguments = parser.parse_args()
    train(arguments.records, arguments.output)
