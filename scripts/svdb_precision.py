"""Compare S decision rules and record-local timing features offline."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from xgboost import XGBClassifier

from scripts.svdb_signals import prepare, render_all, split_records, unpack
from scripts.svdb_transfer import sample_ids, save, score
from src.ecgml.config import ROOT, RAW, load_config
from src.ecgml.data import load_training, load_mitbih, training_partitions
from src.ecgml.imbalance import weights
from src.ecgml.inference import Predictor
from src.ecgml.utils import write_json, read_json

# (RR feature set, multiplier applied to training examples of class S)
CONFIGS = {
    "mixed_RR": ("base", 1.0),
    "lower_S": ("base", 0.6),
    "context": ("context", 1.0),
    "relative": ("relative", 1.0),
}


def contextual(rr):
    """Call separately per recording, before any row sampling. Requires future beats."""
    pre, post = np.maximum(rr[:, :2].T, 0.01)
    prev = np.r_[pre[0], pre[:-1]]
    features = [pre / post, pre / prev, post / prev]
    for size in (11, 51, 151):
        windows = np.lib.stride_tricks.sliding_window_view(np.pad(pre, size // 2, mode="edge"), size)
        q10, q50, q90 = np.percentile(windows, [10, 50, 90], axis=1)
        features.extend(
            [
                pre / q50,
                post / q50,
                (pre + post) / (2 * q50),
                (q90 - q10) / q50,
                (pre - q50) / np.maximum(q90 - q10, 0.02),
                np.mean(windows < pre[:, None], axis=1),
            ]
        )
    return np.column_stack(features).astype("f")


def partition(ids, transform, params, seed, sample=False):
    records, rows, rr = prepare(RAW / "svdb", ids)
    context = np.vstack([contextual(r.intervals) for r in records])
    idx = sample_ids(rows[:, 2], 30000, seed) if sample else slice(None)
    waves = render_all(records, params)[idx]
    return rows[idx], transform(waves), rr[idx], context[idx]


def inputs(part, kind):
    _, wave, rr, ctx = part
    if kind == "base":
        return np.column_stack([wave, rr])
    if kind == "relative":
        return np.column_stack([wave, ctx])
    if kind == "context":
        return np.column_stack([wave, rr, ctx])
    raise ValueError(kind)


def missing(wave, n):
    return np.column_stack([wave, np.full((len(wave), n - wave.shape[1]), np.nan, dtype="f")])


def fit_models(out, prior, transform, settings, groups, params, workers):
    seed = settings["seed"]
    val = partition(groups["validation"], transform, params, seed)
    train = partition(groups["train"], transform, params, seed, True)
    (mx, _, my, _), _ = training_partitions(*load_training(), settings)
    mf = transform(mx)
    y = np.r_[my, train[0][:, 2]]

    def fit(name):
        kind, factor = CONFIGS[name]
        valid = inputs(val, kind)
        clf = XGBClassifier(
            n_estimators=160,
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
        if name == "mixed_RR":
            clf.load_model(prior / "mixed_RR.ubj")
        else:
            x = np.vstack([missing(mf, valid.shape[1]), inputs(train, kind)])
            w = weights(y, 0.5)[y]
            w[y == 1] *= factor
            clf.fit(x, y, sample_weight=w, eval_set=[(valid, val[0][:, 2])], verbose=False)
        probs = clf.predict_proba(valid)
        clf.save_model(out / (name + ".ubj"))
        restored = XGBClassifier(n_jobs=2)
        restored.load_model(out / (name + ".ubj"))
        np.testing.assert_array_equal(probs, restored.predict_proba(valid))
        print(name, clf.best_iteration + 1, flush=True)
        return probs

    with ThreadPoolExecutor(workers) as pool:
        predictions = dict(zip(CONFIGS, pool.map(fit, CONFIGS), strict=True))
    np.savez(out / "validation.npz", rows=val[0], rr=val[2], ctx=val[3], **predictions)


def setup(prior):
    settings = load_config()
    groups = split_records(unpack(RAW / "svdb"), settings["seed"])
    if groups != read_json(prior / "split.json"):
        raise ValueError("Unexpected split")
    selection = read_json(prior / "selection.json")
    if selection["selected"] != "mixed_RR":
        raise ValueError("Expected mixed_RR study")
    return Predictor.load("xgboost").model.preprocessor.transform, settings, groups, selection["parameters"]


def decide(probs, ratio, threshold=0.0, limit=None):
    """Only demote S winners. The next most probable class wins on rejection."""
    labels = probs.argmax(1)
    reject = probs[:, 1] < threshold
    if limit is not None:
        reject |= ratio > limit
    ix = (labels == 1) & reject
    others = probs[ix].copy()
    others[:, 1] = -np.inf
    labels[ix] = others.argmax(1)
    return labels


def choose(v):
    y = v["rows"][:, 2]
    ratio = v["ctx"][:, 9]  # previous interval / centered 51-beat median
    truth = y == 1
    base = v["mixed_RR"].argmax(1) == 1
    floor = (base & truth).sum() / truth.sum() - 0.03
    rules = {"baseline": dict(model="mixed_RR", threshold=0.0, limit=None)}
    scores = {}
    for name in CONFIGS:
        prob = v[name]
        raw = prob.argmax(1) == 1
        if name != "mixed_RR":
            rules[name + "_raw"] = dict(model=name, threshold=0.0, limit=None)
        for gate in (False, True):
            key = name + ("_gate" if gate else "_threshold")
            grid = []
            for limit in (
                [1.0, 0.98, 0.96, 0.94, 0.92, 0.90, 0.88, 0.86, 0.84, 0.82, 0.80, 0.75] if gate else [None]
            ):
                allowed = raw if limit is None else raw & (ratio <= limit)
                for t in [0.0] + [i / 100 for i in range(35, 100)]:
                    pred = allowed & (prob[:, 1] >= t)
                    tp = int((pred & truth).sum())
                    recall = tp / truth.sum()
                    if recall < floor:
                        break
                    grid.append((tp / int(pred.sum()), float(recall), t, limit))
            if grid:
                precision, recall, t, limit = max(grid, key=lambda z: z[:2])
                rules[key] = dict(model=name, threshold=t, limit=limit)
                scores[key] = (precision, recall)
    winner = max(scores, key=scores.get)
    return dict(recall_floor=float(floor), selected=winner, rules=rules)


def evaluate_rules(data, plan):
    y = data["rows"][:, 2]
    preds = {}
    for name, rule in plan["rules"].items():
        preds[name] = decide(data[rule["model"]], data["ctx"][:, 9], rule["threshold"], rule["limit"])
    return preds, {k: score(y, p) for k, p in preds.items()}


def select_rules(out, prior):
    with np.load(out / "validation.npz") as v:
        plan = choose(v)
        _, results = evaluate_rules(v, plan)
    expected = read_json(prior / "training_validation.json")["mixed_RR"]
    np.testing.assert_array_equal(results["baseline"]["confusion"], expected["confusion"])
    save(out, "validation", results)
    write_json(out / "plan.json", plan)
    print("Frozen", plan["selected"], flush=True)


def report(out, prior, transform, settings, groups, params):
    plan = read_json(out / "plan.json")
    test = partition(groups["test"], transform, params, settings["seed"])
    rows = test[0]
    test_data = {"rows": rows, "ctx": test[3]}
    mit, y = load_mitbih(RAW / "mitbih_test.csv")
    mf = transform(mit)
    internal = {}
    for name, (kind, _) in CONFIGS.items():
        clf = XGBClassifier(n_jobs=3)
        clf.load_model(out / (name + ".ubj"))
        features = inputs(test, kind)
        test_data[name] = clf.predict_proba(features)
        # Timing-specific decisions are disabled for unordered Kaggle rows.
        internal[name] = score(y, clf.predict(missing(mf, features.shape[1])))
    preds, results = evaluate_rules(test_data, plan)
    old = np.genfromtxt(prior / "test_predictions.csv", delimiter=",", names=True, dtype=int)
    for key, values in zip(
        ["record", "sample", "truth", "mixed_RR"], [*rows.T, preds["baseline"]], strict=True
    ):
        np.testing.assert_array_equal(old[key], values)
    save(out, "test", results)
    save(out, "mit", internal)
    np.savetxt(
        out / "predictions.csv",
        np.column_stack([rows, *preds.values()]),
        delimiter=",",
        fmt="%d",
        header="record,sample,truth," + ",".join(preds),
        comments="",
    )
    ids, rev = np.unique(rows[:, 0], return_inverse=True)
    samples = np.random.default_rng(settings["seed"]).integers(0, len(ids), (4000, len(ids)))
    summary = []
    paired = []
    for name in ("baseline", plan["selected"]):
        actual = rows[:, 2] == 1
        calls = preds[name] == 1
        counts = np.column_stack(
            [np.bincount(rev[mask], minlength=len(ids)) for mask in (actual, actual & calls, ~actual & calls)]
        )
        summary.append(counts)
        support, tp, fp = counts[samples].sum(1).T
        paired.append(
            np.column_stack([fp, tp / np.maximum(tp + fp, 1) * 100, tp / np.maximum(support, 1) * 100])
        )
    np.savetxt(
        out / "record_errors.csv",
        np.column_stack([ids, summary[0], summary[1][:, 1:]]),
        delimiter=",",
        fmt="%d",
        header="record,S total,baseline TP,baseline FP,selected TP,selected FP",
        comments="",
    )
    bounds = np.percentile(paired[1] - paired[0], [2.5, 97.5], axis=0)
    write_json(
        out / "intervals.json",
        dict(zip(["FP count", "precision pp", "recall pp"], bounds.T.tolist(), strict=True)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, default=ROOT / ".local/svdb-transfer")
    parser.add_argument("--out", type=Path, default=ROOT / ".local/precision")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    config = setup(args.prior)
    fit_models(args.out, args.prior, *config, args.workers)
    select_rules(args.out, args.prior)
    report(args.out, args.prior, *config)
