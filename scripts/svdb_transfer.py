"""Offline XGBoost transfer experiment. Never registers a production model."""

import argparse
import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from scripts.svdb_signals import VARIANTS, prepare, render_all, split_records, unpack
from src.ecgml.config import ARTIFACTS, RAW, ROOT, load_config
from src.ecgml.constants import CLASS_NAMES
from src.ecgml.data import load_mitbih, load_training, training_partitions
from src.ecgml.imbalance import weights
from src.ecgml.inference import Predictor
from src.ecgml.metrics import classification_metrics
from src.ecgml.registry import Registry
from src.ecgml.utils import read_json, write_json

EXPERIMENTS = ("mixed", "mixed_augmented", "mixed_RR", "continue_replay", "SVDB_only", "SVDB_only_RR")


def score(y, p):
    m = classification_metrics(y, np.eye(5)[p])
    m["nsv"] = float(np.mean([m["per_class"][c]["f1"] for c in "NSV"]))
    return m


def save(out, tag, results):
    write_json(out / (tag + ".json"), results)
    cols = [(c, q) for c in CLASS_NAMES for q in ("precision", "recall", "f1")]
    with (out / (tag + ".csv")).open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(
            ["Model", "Accuracy %", "Macro F1 NSV %", "Macro F1 all %"]
            + [f"{c} {q} %" for c, q in cols]
            + ["S correct", "S false positives"]
        )
        for k, m in results.items():
            nums = [m["accuracy"], m["nsv"], m["macro_f1"]] + [m["per_class"][c][q] for c, q in cols]
            cf = np.array(m["confusion"])
            w.writerow([k] + [round(100 * z, 4) for z in nums] + [cf[1, 1], cf[:, 1].sum() - cf[1, 1]])


def with_rr(x, r):
    # The Kaggle rows have no recording/time keys. Never infer RR from row order.
    return np.column_stack([x, np.full((len(x), 5), np.nan, dtype="f") if r is None else r])


def augment(x, rng):
    n = len(x)
    lengths = np.where(x.any(1), 187 - (x[:, ::-1] != 0).argmax(1), 0)
    j = np.arange(187)[None, :]
    shifted = j - rng.integers(-3, 4, size=(n, 1))
    z = np.take_along_axis(x, shifted.clip(0, 186), axis=1)
    z = z * rng.uniform(0.92, 1.08, (n, 1)) + rng.normal(0, 0.012, z.shape)
    z += 0.025 * np.sin(2 * np.pi * j / 250 + rng.uniform(0, 2 * np.pi, (n, 1)))
    return np.where((shifted >= 0) & (shifted < lengths[:, None]), z.clip(0, 1), 0).astype("f")


def sample_ids(y, n, seed):
    ids, _ = train_test_split(np.arange(len(y)), train_size=n, stratify=y, random_state=seed)
    return ids


def train_models(base, settings, training, validation, workers):
    seed = settings["seed"]
    waves, sy, sr = training
    vf, vy, vr = validation
    (mx, _, my, _), _ = training_partitions(*load_training(), settings)
    transform = base.preprocessor.transform
    mf, sf = map(transform, (mx, waves))
    mix = np.vstack([mf, sf])
    labels = np.r_[my, sy]
    rng = np.random.default_rng(seed)
    aug = rng.choice(len(labels), 15000, replace=False)
    af = transform(augment(np.vstack([mx, waves])[aug], rng))
    replay = sample_ids(my, 60000, seed)

    def fit(k):
        use_rr = k.endswith("_RR")
        valid = with_rr(vf, vr) if use_rr else vf
        warm = None
        if k.startswith("SVDB"):
            tx, ty = sf, sy
            if use_rr:
                tx = with_rr(sf, sr)
        elif k == "mixed_RR":
            tx, ty = np.vstack([with_rr(mf, None), with_rr(sf, sr)]), labels
        elif k == "mixed_augmented":
            tx, ty = np.vstack([mix, af]), np.r_[labels, labels[aug]]
        elif k == "continue_replay":
            tx, ty = np.vstack([mf[replay], sf]), np.r_[my[replay], sy]
            warm = base.estimator.get_booster()[: base.estimator.best_iteration + 1]
        else:
            tx, ty = mix, labels
        clf = XGBClassifier(
            n_estimators=40 if warm is not None else 160,
            max_depth=8,
            learning_rate=0.12,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            n_jobs=3,
            tree_method="hist",
            eval_metric="mlogloss",
            early_stopping_rounds=15,
        )
        clf.fit(
            tx, ty, sample_weight=weights(ty, 0.5)[ty], eval_set=[(valid, vy)], verbose=False, xgb_model=warm
        )
        stats = score(vy, clf.predict(valid))
        stats.update(
            rounds=int(clf.best_iteration) + 1, training_counts=np.bincount(ty, minlength=5).tolist()
        )
        print("Validation", k, stats["nsv"], flush=True)
        return clf, stats

    with ThreadPoolExecutor(workers) as pool:
        return dict(zip(EXPERIMENTS, pool.map(fit, EXPERIMENTS), strict=True))


def select(results):
    return max(results, key=lambda k: results[k]["nsv"])


def row_hashes(x):
    return {hashlib.sha256(row).digest() for row in np.ascontiguousarray(x + np.float32(0))}


def evaluate(out, base, fits, selected, test, original, workers):
    waves, rows, rr = test
    features = base.preprocessor.transform(waves)
    mit, mit_y = load_mitbih(RAW / "mitbih_test.csv")
    mit_f = base.preprocessor.transform(mit)
    internal = {"original": score(mit_y, base.predict(mit))}
    expected = read_json(ARTIFACTS / "reports/per_model/xgboost.json")
    if internal["original"]["confusion"] != expected["confusion"]:
        raise ValueError("Original XGBoost benchmark failed to reproduce.")
    preds = {"original": base.predict(original), "preprocessing": base.predict(waves)}
    for k, (clf, _) in fits.items():
        use_rr = k.endswith("_RR")
        inputs = with_rr(features, rr) if use_rr else features
        preds[k] = clf.predict(inputs)
        if not k.startswith("SVDB_only"):
            internal[k] = score(mit_y, clf.predict(with_rr(mit_f, None) if use_rr else mit_f))
        if k in selected:
            saved = XGBClassifier()
            saved.load_model(out / (k + ".ubj"))
            np.testing.assert_array_equal(saved.predict(inputs), preds[k])
    save(out, "mit_check", internal)

    def compare(name):
        if name == "xgboost":
            return preds["original"], preds["preprocessing"]
        model = Predictor.load(name)
        return model.predict(original).labels, model.predict(waves).labels

    names = [m["model_id"] for m in Registry().list_models()]
    with ThreadPoolExecutor(workers) as pool:
        comparisons = dict(zip(names, pool.map(compare, names), strict=True))
    for i, prefix in enumerate(("before_", "after_")):
        for name, pair in comparisons.items():
            preds[prefix + name] = pair[i]
    save(out, "external_test", {k: score(rows[:, 2], p) for k, p in preds.items()})
    np.savetxt(
        out / "test_predictions.csv",
        np.column_stack([rows, *preds.values()]),
        delimiter=",",
        fmt="%d",
        header="record,sample,truth," + ",".join(preds),
        comments="",
    )


def run(out, workers):
    from scripts.svdb_verify import verify

    settings = load_config()
    seed = settings["seed"]
    torch.set_num_threads(2)
    directory = RAW / "svdb"
    groups = split_records(unpack(directory), seed)
    if out.exists() and any(out.iterdir()):
        raise ValueError("Use an empty output directory for a new run.")
    write_json(out / "split.json", groups)
    base = Predictor.load("xgboost").model
    validation, va, vr = prepare(directory, groups["validation"])

    def validate(k):
        return score(va[:, 2], base.predict(render_all(validation, VARIANTS[k])))

    with ThreadPoolExecutor(workers) as pool:
        scores = dict(zip(VARIANTS, pool.map(validate, VARIANTS), strict=True))
    save(out, "preprocessing_validation", scores)
    best = select(scores)
    params = VARIANTS[best]
    valid = render_all(validation, params)
    validation.clear()
    train, tr, rr = prepare(directory, groups["train"])
    ids = sample_ids(tr[:, 2], 30000, seed)
    waves = render_all(train, params)[ids]
    del train
    fits = train_models(
        base,
        settings,
        (waves, tr[ids, 2], rr[ids]),
        (base.preprocessor.transform(valid), va[:, 2], vr),
        workers,
    )
    results = {k: s for k, (_, s) in fits.items()}
    save(out, "training_validation", results)
    winner = select(results)
    wavewinner = select({k: s for k, s in results.items() if not k.endswith("_RR")})
    selected = {winner, wavewinner}
    for k in selected:
        fits[k][0].save_model(out / (k + ".ubj"))
    write_json(
        out / "selection.json",
        dict(
            preprocessing=best,
            parameters=params,
            selected=winner,
            waveform_only=wavewinner,
            variants=VARIANTS,
        ),
    )
    print("Frozen selections", best, winner, wavewinner, flush=True)

    test, te, ter = prepare(directory, groups["test"])
    final = render_all(test, params)
    counts = np.bincount(np.r_[tr[:, 2], va[:, 2], te[:, 2]], minlength=5)
    np.testing.assert_array_equal(counts, [162255, 12197, 9936, 23, 79])
    if row_hashes(waves) & (row_hashes(final) | row_hashes(valid)):
        raise ValueError("Duplicate SVDB waveform across training and evaluation.")
    evaluate(out, base, fits, selected, (final, te, ter), render_all(test, {}), workers)
    verify(out, seed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / ".local/svdb-transfer")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    run(args.out, args.workers)
