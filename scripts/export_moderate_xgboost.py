"""Rebuild the moderate S-class preset from the frozen validation selection."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from scripts.tune_xgboost_s import fit_s_weighted
from src.ecgml.config import ARTIFACTS, RAW
from src.ecgml.data import TEST_FILE, TRAIN_FILE, counts, load_mitbih, load_training, training_partitions
from src.ecgml.metrics import classification_metrics
from src.ecgml.train import load_bundle
from src.ecgml.utils import digest, read_json, write_json

PRESET_ID = "xgboost-s-moderate"
STUDY = ARTIFACTS / "reports" / "xgboost_s_tuning.json"


def export_preset(data_dir: Path, output: Path) -> None:
    study = read_json(STUDY)
    selection = study["selected_on_validation"]["macro_f1_tuned"]
    fit_weight = selection["fit_s_multiplier"]
    score_weight = selection["decision_s_multiplier"]
    model = load_bundle(ARTIFACTS / "models" / "xgboost", "xgboost")
    (x, val, y, val_y), _ = training_partitions(*load_training(data_dir / TRAIN_FILE), model.settings)
    print(f"Fitting the frozen preset on {len(y):,} training beats.", flush=True)
    model.estimator = fit_s_weighted(
        model, model.preprocessor.transform(x), y, model.preprocessor.transform(val), val_y, fit_weight
    ).set_params(n_jobs=1)
    model.s_score_multiplier = score_weight
    if model.estimator.best_iteration + 1 != selection["rounds"]:
        raise ValueError("The fitted boosting round differs from the frozen study.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / PRESET_ID
        bundle.mkdir()
        model.save(bundle)
        loaded = load_bundle(bundle, "xgboost")
        test_x, test_y = load_mitbih(data_dir / TEST_FILE)
        scores = loaded.predict_proba(test_x)
        np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-6)
        metrics = classification_metrics(test_y, scores)
        expected = study["official_test"]["macro_f1_tuned"]
        np.testing.assert_array_equal(metrics["confusion"], expected["confusion"])
        write_json(bundle / "meta.json", {
            "model_id": PRESET_ID, "name": "xgboost", "family": "classical", "source": "preset",
            "display_name": "XGBoost · S-tuned (moderate)", "parent_id": "xgboost",
            "seed": model.settings["seed"], "train_size": len(y), "class_counts": counts(y),
            "training_data_hash": digest(x, y),
            "hyperparams": {**{key: value for key, value in model.options.items() if key != "search"},
                            "fit_s_multiplier": fit_weight,
                            "decision_s_multiplier": score_weight, "boosting_rounds": selection["rounds"]},
            "val_metrics": {"macro_f1": selection["macro_f1"]},
            "test_metrics": {"macro_f1": metrics["macro_f1"], "accuracy": metrics["accuracy"],
                             "s_recall": metrics["per_class"]["S"]["recall"],
                             "s_precision": metrics["per_class"]["S"]["precision"]},
            "test_size": len(test_y),
        })
        bundle.rename(output)
    print(f"Saved {output}. Reloaded predictions match the frozen study on all {len(test_y):,} test beats.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=RAW)
    parser.add_argument("--output", type=Path, default=ARTIFACTS / "models" / PRESET_ID)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose an output directory that does not already exist.")
    export_preset(args.data_dir, args.output)
