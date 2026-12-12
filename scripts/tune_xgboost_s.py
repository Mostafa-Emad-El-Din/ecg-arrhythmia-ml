"""Compare validation-selected S-class tuning with the shipped XGBoost model."""

import argparse
from pathlib import Path

import numpy as np
from sklearn.base import clone
from xgboost import __version__ as xgb_version

from src.ecgml.config import ARTIFACTS, RAW
from src.ecgml.constants import CLASS_NAMES
from src.ecgml.data import TEST_FILE, TRAIN_FILE, counts, load_mitbih, load_training, training_partitions
from src.ecgml.imbalance import weights
from src.ecgml.metrics import classification_metrics
from src.ecgml.models.classical import adjust_s_scores
from src.ecgml.train import load_bundle
from src.ecgml.utils import read_json, write_json

S = CLASS_NAMES.index("S")
FIT_S_WEIGHTS = (1.5, 2.0, 3.0)
DECISION_S_WEIGHTS = (1.0, 1.1, 1.2, 1.35, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0)
MAX_VALIDATION_MACRO_F1_DROP = 0.005
MIN_VALIDATION_S_PRECISION = 0.90


def fit_s_weighted(baseline, train, train_y, validation, val_y, factor):
    sample_weights = weights(train_y, .5)[train_y]
    sample_weights[train_y == S] *= factor
    estimator = clone(baseline.estimator).set_params(n_jobs=baseline.settings["runtime"]["threads"])
    estimator.fit(train, train_y, sample_weight=sample_weights, eval_set=[(validation, val_y)], verbose=False)
    return estimator


def paired_intervals(y, baseline, tuned, seed):
    """Resample paired predictions within each true class and report beat-level intervals."""
    size = len(CLASS_NAMES)
    rng = np.random.default_rng(seed)
    joint = np.bincount(size**2 * y + size * baseline + tuned, minlength=size**3).reshape((size,) * 3)
    draws = np.stack([
        rng.multinomial(int(row.sum()), row.ravel() / row.sum(), size=4000).reshape(-1, size, size)
        for row in joint
    ], axis=1)

    def scores(confusion):
        correct = np.diagonal(confusion, axis1=1, axis2=2)
        recall = correct / confusion.sum(axis=2)
        precision = correct[:, S] / np.maximum(confusion.sum(axis=1)[:, S], 1)
        f1 = 2 * correct / (confusion.sum(axis=1) + confusion.sum(axis=2))
        return np.stack((recall[:, S], precision, f1.mean(1), correct.sum(1) / len(y)), axis=1)

    deltas = scores(draws.sum(axis=2)) - scores(draws.sum(axis=3))
    return dict(zip(("s_recall", "s_precision", "macro_f1", "accuracy"),
                    np.percentile(deltas, (2.5, 97.5), axis=0).T.tolist(), strict=True))


def run(data_dir, output):
    bundle = ARTIFACTS / "models" / "xgboost"
    baseline = load_bundle(bundle, "xgboost")
    settings = baseline.settings
    original_x, original_y = load_training(data_dir / TRAIN_FILE)
    (train_x, val_x, train_y, val_y), _ = training_partitions(original_x, original_y, settings)
    train = baseline.preprocessor.transform(train_x)
    validation = baseline.preprocessor.transform(val_x)
    print(f"Feature matrices ready for {len(train_y):,} training and {len(val_y):,} validation beats.", flush=True)
    estimators = {1.0: baseline.estimator}
    for factor in FIT_S_WEIGHTS:
        estimator = fit_s_weighted(baseline, train, train_y, validation, val_y, factor)
        estimators[factor] = estimator
        print(f"Fit S weight {factor:g} with {estimator.best_iteration + 1} boosting rounds.", flush=True)

    candidates = []
    for fit_factor, estimator in estimators.items():
        val_scores = estimator.predict_proba(validation)
        for decision_factor in DECISION_S_WEIGHTS:
            metrics = classification_metrics(val_y, adjust_s_scores(val_scores, decision_factor))
            candidates.append({"fit_s_multiplier": fit_factor, "decision_s_multiplier": decision_factor,
                               "rounds": estimator.best_iteration + 1, "macro_f1": metrics["macro_f1"],
                               "accuracy": metrics["accuracy"], **{
                                   f"s_{key}": metrics["per_class"]["S"][key]
                                   for key in ("precision", "recall", "f1")
                               }})
    untuned = candidates[0]
    eligible = [row for row in candidates if row["s_precision"] >= MIN_VALIDATION_S_PRECISION
                and row["macro_f1"] >= untuned["macro_f1"] - MAX_VALIDATION_MACRO_F1_DROP
                and row["s_recall"] > untuned["s_recall"]]
    selected = {"baseline": untuned}
    if eligible:
        selected["recall_tuned"] = max(eligible, key=lambda x: (x["s_recall"], x["macro_f1"], x["s_precision"]))
        selected["macro_f1_tuned"] = max(eligible, key=lambda x: (x["macro_f1"], x["s_recall"], x["s_precision"]))
    print(f"Validation choices frozen: {selected}", flush=True)

    test_x, test_y = load_mitbih(data_dir / TEST_FILE)
    test = baseline.preprocessor.transform(test_x)
    test_results = {}
    baseline_pred = None
    for name, config in selected.items():
        estimator = estimators[config["fit_s_multiplier"]]
        adjusted = adjust_s_scores(estimator.predict_proba(test), config["decision_s_multiplier"])
        pred = adjusted.argmax(1)
        metrics = classification_metrics(test_y, adjusted)
        if baseline_pred is None:
            baseline_pred = pred
            published = read_json(ARTIFACTS / "reports" / "benchmark.json")["models"]["xgboost"]
            np.testing.assert_array_equal(metrics["confusion"], published["confusion"])
        else:
            metrics["paired_95pct_change_intervals"] = paired_intervals(test_y, baseline_pred, pred, settings["seed"])
        test_results[name] = metrics

    assert len(test_y) == 21_892
    write_json(output, {
        "protocol": "Original stratified beat-level split, no patient identifiers. Official test scored after validation selection.",
        "validation_criteria": {"min_s_precision": MIN_VALIDATION_S_PRECISION,
                                "max_macro_f1_drop": MAX_VALIDATION_MACRO_F1_DROP,
                                "require_s_recall_improvement": True},
        "seed": settings["seed"], "xgboost_version": xgb_version,
        "class_counts": {"original_training": counts(original_y), "fit": counts(train_y), "validation": counts(val_y),
                         "official_test": counts(test_y)},
        "validation_candidates": candidates, "selected_on_validation": selected, "official_test": test_results,
    })
    print(f"Wrote {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    run(args.data_dir, args.output)
