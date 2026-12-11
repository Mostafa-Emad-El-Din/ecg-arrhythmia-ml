"""Run training-only ablations and the separately reported adaptation simulation."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from sklearn.ensemble import RandomForestClassifier

from src.ecgml.config import ARTIFACTS, RAW, load_config
from src.ecgml.data import TEST_FILE, load_mitbih, load_training, subset, training_partitions
from src.ecgml.imbalance import rebalance
from src.ecgml.metrics import classification_metrics
from src.ecgml.preprocessing import BeatPreprocessor
from src.ecgml.registry import Registry
from src.ecgml.retrain import adapt
from src.ecgml.train import configure_runtime
from src.ecgml.utils import write_json

REPORTS = ARTIFACTS / "reports"


def ablations(settings: dict) -> None:
    (x, val, y, val_y), _ = training_partitions(*load_training(), settings)
    x, y = subset(x, y, 20_000, settings["seed"])
    feature_rows, imbalance_rows = [], []

    def trial(title, train, target, validation, weighted):
        model = RandomForestClassifier(n_estimators=70, max_depth=18, min_samples_leaf=2,
                                       class_weight="balanced_subsample" if weighted else None,
                                       n_jobs=settings["runtime"]["threads"], random_state=settings["seed"])
        model.fit(train, target)
        result = classification_metrics(val_y, model.predict_proba(validation))
        return {"Variant": title, "Macro-F1": result["macro_f1"],
                "S recall": result["per_class"]["S"]["recall"], "V recall": result["per_class"]["V"]["recall"]}

    for mode in ("raw", "engineered", "both"):
        processor = BeatPreprocessor(mode, **settings["preprocessing"])
        train, validation = processor.fit_transform(x), processor.transform(val)
        feature_rows.append(trial(mode.title(), train, y, validation, True))
        if mode == settings["features"]["mode"]:
            resampled_x, resampled_y = rebalance(train, y, limit=2400)
            imbalance_rows.extend((trial("Unweighted", train, y, validation, False), feature_rows[-1].copy(),
                                   trial("SMOTE + undersampling", resampled_x, resampled_y, validation, False)))
            imbalance_rows[1]["Variant"] = "Class weighted"
    protocol = "Random Forest · 20,000 stratified training beats · original validation split"
    write_json(REPORTS / "feature_ablation.json", {"protocol": protocol, "results": feature_rows})
    write_json(REPORTS / "imbalance_ablation.json", {"protocol": protocol, "results": imbalance_rows})


def simulation(settings: dict) -> None:
    from sklearn.model_selection import train_test_split

    x, y = load_mitbih(RAW / TEST_FILE)
    seed = settings["seed"]
    new_x, reference_x, new_y, reference_y = train_test_split(x, y, train_size=2000, random_state=seed, stratify=y)
    reference = subset(reference_x, reference_y, 5000, seed)
    with TemporaryDirectory() as directory:
        result = adapt(new_x, new_y, Registry().recommended, Path(directory) / "simulation",
                       {"mode": "fine_tune", "epochs": 5, "replay": 2.0, "seed": seed, "weighted": True},
                       evaluation=reference)
    result["protocol"] = ("Separate simulation using a 2,000-beat pool from the official CSV. The upload holdout and a "
                          "5,000-beat reference subset are isolated from adaptation. The base benchmark is unchanged.")
    write_json(REPORTS / "retrain_demo.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--which", choices=("all", "ablations", "simulation"), default="all")
    options = parser.parse_args()
    settings = load_config()
    configure_runtime(settings)
    if options.which in ("all", "ablations"):
        ablations(settings)
    if options.which in ("all", "simulation"):
        simulation(settings)
