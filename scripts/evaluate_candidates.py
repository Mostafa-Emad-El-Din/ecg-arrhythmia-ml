"""Read frozen choices, compare to the originals, and export only qualifying bundles."""

import csv
import sys
from pathlib import Path

import numpy as np
from scripts.tune_xgboost_s import paired_intervals
from src.ecgml.config import ARTIFACTS, RAW, load_config
from src.ecgml.constants import MODEL_IDS, MODEL_LABELS, CLASS_NAMES
from src.ecgml.data import TEST_FILE, counts, load_mitbih
from src.ecgml.metrics import classification_metrics
from src.ecgml.train import configure_runtime, load_bundle
from src.ecgml.utils import read_json, write_json

RULE = (
    "Higher validation Macro-F1 and positive lower bound of the paired 95% beat-bootstrap "
    "interval for test Macro-F1 gain. No class loses more than 2 percentage points of F1."
)


def qualifies(validation_gain, interval, before, after):
    return (
        validation_gain > 0
        and interval[0] > 0
        and all(after[c]["f1"] >= before[c]["f1"] - 0.02 for c in CLASS_NAMES)
    )


def evaluate(root):
    selections = {name: read_json(root / name / "selection.json") for name in MODEL_IDS}
    cfg = load_config()
    configure_runtime(cfg)
    x, y = load_mitbih(RAW / TEST_FILE)
    published = read_json(ARTIFACTS / "reports/benchmark.json")["models"]
    report = dict(
        rule=RULE,
        seed=cfg["seed"],
        test_counts=counts(y),
        test_size=len(y),
        protocol="Original split. Validation-only model and score factor selection. Reused beat-level test for reporting and release gate. No patient IDs. Paired stratified bootstrap, 4000 draws per comparison, unadjusted intervals.",
        models={},
    )
    index = read_json(ARTIFACTS / "registry.json")
    rows = []
    for name, search in selections.items():
        original_dir = ARTIFACTS / "models" / name
        base = load_bundle(original_dir, name)
        orig_scores = base.predict_proba(x)
        before = classification_metrics(y, orig_scores)
        np.testing.assert_array_equal(before["confusion"], published[name]["confusion"])
        winner = search["winner"]
        choice = search["trials"][winner]
        src = original_dir if winner == "original" else root / name / winner
        model = load_bundle(src, name)
        model.options["decision_factors"] = choice["decision_factors"]
        scores = model.predict_proba(x)
        np.testing.assert_allclose(scores.sum(1), 1.0, atol=1e-5)
        after = classification_metrics(y, scores)
        intervals = paired_intervals(
            y, orig_scores.argmax(1), scores.argmax(1), cfg["seed"]
        )
        gain = choice["validation"]["macro_f1"] - search["original"]["macro_f1"]
        release = qualifies(
            gain, intervals["macro_f1"], before["per_class"], after["per_class"]
        )
        print(
            name,
            winner,
            round(gain, 5),
            before["macro_f1"],
            after["macro_f1"],
            intervals["macro_f1"],
            release,
            flush=True,
        )
        model_id = name + "-optimized"
        index["presets"].pop(model_id, None)
        if release:
            dest = ARTIFACTS / "models" / model_id
            dest.mkdir(exist_ok=True)
            model.save(dest)
            restored = load_bundle(dest, name)
            np.testing.assert_allclose(
                restored.predict_proba(x), scores, atol=1e-6, rtol=0
            )
            meta = read_json(original_dir / "meta.json")
            write_json(
                dest / "meta.json",
                dict(
                    model_id=model_id,
                    name=name,
                    source="preset",
                    parent_id=name,
                    display_name=MODEL_LABELS[name] + " · Optimized",
                    family=model.family,
                    seed=cfg["seed"],
                    train_size=meta["train_size"],
                    class_counts=meta["class_counts"],
                    hyperparams=model.options,
                    val_metrics={"macro_f1": choice["validation"]["macro_f1"]},
                    test_metrics=after,
                    test_size=len(y),
                ),
            )
            index["presets"][model_id] = "models/" + model_id
        report["models"][name] = dict(
            search=search,
            before=before,
            after=after,
            paired_delta_ci95=intervals,
            released=release,
        )
        for c in CLASS_NAMES:
            row = {
                "model": MODEL_LABELS[name],
                "class": c,
                "support": before["per_class"][c]["support"],
                "released": release,
            }
            for metric in ("precision", "recall", "f1"):
                a, b = (m["per_class"][c][metric] for m in (before, after))
                row.update(
                    {
                        metric + "_before_pct": round(100 * a, 4),
                        metric + "_after_pct": round(100 * b, 4),
                        metric + "_delta_pp": round(100 * (b - a), 4),
                    }
                )
            rows.append(row)
    write_json(ARTIFACTS / "reports/multiclass.json", report)
    with (ARTIFACTS / "reports/multiclass.csv").open(
        "w", encoding="utf-8", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(ARTIFACTS / "registry.json", index)


if __name__ == "__main__":
    evaluate(Path(sys.argv[1]))
