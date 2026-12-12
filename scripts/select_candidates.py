"""Freeze each family's validation winner before opening the official test file."""

import sys
from pathlib import Path

import numpy as np
from src.ecgml.config import ARTIFACTS
from src.ecgml.data import load_training, training_partitions
from src.ecgml.metrics import classification_metrics
from src.ecgml.train import configure_runtime, load_bundle
from src.ecgml.utils import read_json, write_json


def decision_search(scores, y):
    # Coordinate ascent on validation Macro-F1. N fixes the common scale.
    best = np.ones(5, dtype=np.float32)
    high = -1.0
    for _ in range(3):
        prior = best.copy()
        for k in (1, 3, 2, 4):
            for factor in (
                1.0,
                0.85,
                1.15,
                0.7,
                1.3,
                0.55,
                1.5,
                0.4,
                1.75,
                0.3,
                2.0,
                0.2,
                2.5,
                0.1,
                3.0,
                0.05,
                4.0,
                0.025,
                0.01,
            ):
                trial = best.copy()
                trial[k] = factor
                pred = (scores * trial).argmax(1)
                cm = np.bincount(5 * y + pred, minlength=25).reshape(5, 5)
                f1 = np.mean(2 * cm.diagonal() / (cm.sum(0) + cm.sum(1)))
                if f1 > high:
                    high, best = f1, trial
        if np.array_equal(prior, best):
            break
    return best.tolist()


def select(name, root):
    base = load_bundle(ARTIFACTS / "models" / name, name)
    configure_runtime(base.settings)
    (_, v, _, y), _ = training_partitions(*load_training(), base.settings)
    orig = base.predict_proba(v)
    baseline = classification_metrics(y, orig)
    trials = {}
    folder = root / name
    files = sorted(folder.glob("*/trial.json"))
    assert len(files) == (3 if name in ("mlp", "xgboost") else 2)
    for path in [None, *files]:
        model = base if path is None else load_bundle(path.parent, name)
        params = {"id": "original"} if path is None else read_json(path)
        scores = orig if path is None else model.predict_proba(v)
        factors = decision_search(scores, y)
        before = classification_metrics(y, scores)["macro_f1"]
        model.options["decision_factors"] = factors
        result = classification_metrics(y, model.adjust_scores(scores))
        print(name, params["id"], before, result["macro_f1"], factors, flush=True)
        trials[params["id"]] = dict(
            params=params,
            decision_factors=factors,
            raw_macro_f1=before,
            validation=result,
        )
    winner = max(trials, key=lambda k: trials[k]["validation"]["macro_f1"])
    write_json(
        folder / "selection.json", dict(original=baseline, trials=trials, winner=winner)
    )


if __name__ == "__main__":
    select(sys.argv[1], Path(sys.argv[2]))
