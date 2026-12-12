"""Select timing rules on SVDB validation, then compare ten variants on fixed test sets."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from xgboost import XGBClassifier
from scripts.transfer_data import OUT, prepare_incart, prepare_source
from scripts.transfer_models import data, predict, original, fit_deep, fit_classical, NAMES
from scripts.svdb_precision import decide
from scripts.svdb_transfer import score, save
from src.ecgml.utils import read_json, write_json


def select_rule(probs, y, ratio, floor):
    truth = y == 1
    raw = probs.argmax(1) == 1
    # If the previous study's floor is infeasible, keep recall within 3 pp of this model.
    recall = float((raw & truth).sum() / truth.sum())
    target = floor if recall >= floor else max(0, recall - 0.03)
    best = (-1.0, -1.0)
    for limit in [None, 1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.75]:
        valid = raw if limit is None else raw & (ratio <= limit)
        for t in [0.0] + [i / 100 for i in range(35, 100)]:
            predicted = valid & (probs[:, 1] >= t)
            tp = int((predicted & truth).sum())
            r = tp / truth.sum()
            if r < target:
                break
            quality = (tp / max(1, int(predicted.sum())), float(r))
            if quality > best:
                rule = dict(threshold=t, limit=limit)
                best = quality
    return rule


def select(workers):
    prior = read_json(OUT.parent / "precision/plan.json")
    y = data("validation", "y")
    ratio = data("validation", "rr")[:, 14]

    def tune(name):
        p = predict(name, "validation")
        gate = select_rule(p, y, ratio, prior["recall_floor"])
        return gate, score(y, decide(p, ratio, **gate)), score(y, p.argmax(1))

    with ThreadPoolExecutor(workers) as pool:
        results = dict(zip(NAMES, pool.map(tune, NAMES), strict=True))
    rules = {n: r[0] for n, r in results.items()}
    save(OUT, "validation_scores", {n: r[1] for n, r in results.items()})
    save(OUT, "validation_raw", {n: r[2] for n, r in results.items()})
    winner = max(results, key=lambda k: results[k][1]["nsv"])
    write_json(OUT / "rules.json", dict(winner=winner, rules=rules))
    print("Locked rules, validation NSV winner", winner, flush=True)


def evaluate(name, run_original=True):
    rule = read_json(OUT / "rules.json")["rules"][name]
    for part in ("test", "mit", "incart"):
        p = predict(name, part)
        raw = p.argmax(1)
        labels = raw if part == "mit" else decide(p, data(part, "rr")[:, 14], **rule)
        np.savez(OUT / (name + "-" + part + ".npz"), raw=raw, labels=labels)
    if run_original:
        np.save(OUT / (name + "-before"), original(name))
    print("Evaluated", name, flush=True)


def summarize():
    prev = read_json(OUT.parent / "svdb-transfer/external_test.json")
    for part in ("test", "mit", "incart"):
        y = data(part, "y")
        scores = {}
        predictions = {}
        if part != "mit":
            ids = data(part, "ids")
            if len(np.unique(ids, axis=0)) != len(y):
                raise ValueError("Duplicate test beat")
            predictions.update(record=ids[:, 0], sample=ids[:, 1])
        predictions["truth"] = y
        for n in NAMES:
            if part == "incart":
                predictions["before_" + n] = np.load(OUT / (n + "-before.npy"))
            if part == "test":
                scores["before_" + n] = prev["before_" + n]
            if part == "mit":
                predictions["before_" + n] = original_mit(n)
            with np.load(OUT / (n + "-" + part + ".npz")) as a:
                if part != "mit":
                    predictions["raw_" + n] = a["raw"]
                predictions["after_" + n] = a["labels"]
        if part == "incart":
            rr = data(part, "rr")
            for key, model, features in [
                ("mixed_RR", "mixed_RR", rr[:, :5]),
                ("relative_gate", "relative", rr[:, 5:]),
            ]:
                clf = XGBClassifier(n_jobs=2)
                clf.load_model(OUT.parent / "precision" / (model + ".ubj"))
                prob = clf.predict_proba(np.column_stack([data(part, "features"), features]))
                predictions[key] = (
                    decide(prob, rr[:, 14], 0.58, 0.88) if key == "relative_gate" else prob.argmax(1)
                )
            predictions["always_N"] = np.zeros(len(y), int)
        for k, p in predictions.items():
            if k not in ("record", "sample", "truth"):
                scores[k] = score(y, p)
        if part == "test":
            ref = read_json(OUT.parent / "precision/test.json")
            np.testing.assert_array_equal(
                scores["after_xgboost"]["confusion"], ref["context_gate"]["confusion"]
            )
        save(OUT, part + "_scores", scores)
        np.savetxt(
            OUT / (part + "_predictions.csv"),
            np.column_stack(list(predictions.values())),
            delimiter=",",
            fmt="%d",
            header=",".join(predictions),
            comments="",
        )


def original_mit(name):
    from src.ecgml.inference import Predictor
    from scripts.transfer_models import fast_svm
    from scipy.special import softmax

    model = Predictor.load(name).model
    waves = data("mit", "waves")
    if not name.startswith("svm"):
        return model.predict(waves)
    scores = softmax(
        fast_svm(model.estimator, model.preprocessor.transform(waves)) / model.temperature, axis=1
    )
    return model.adjust_scores(scores).argmax(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, choices=[1, 2, 3], default=1)
    workers = parser.parse_args().workers
    torch.set_num_threads(2)
    prepare_source()
    for name in NAMES:
        if name.startswith(("cnn", "mlp")):
            fit_deep(name)
        elif name != "xgboost":
            fit_classical(name)
    select(workers)
    prepare_incart()
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(evaluate, NAMES))
    summarize()
