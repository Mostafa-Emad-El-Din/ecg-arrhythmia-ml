"""Mixed-domain variants using shipped hyperparameters and 26 timing features."""

import joblib
import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from scipy.special import softmax
from scripts.transfer_data import OUT
from src.ecgml.config import load_config
from src.ecgml.imbalance import cap_normal, weights
from src.ecgml.inference import Predictor
from src.ecgml.registry import Registry

SEED = load_config()["seed"]
NAMES = [m["model_id"] for m in Registry().list_models()]


def data(part, key):
    return np.load(OUT / part / (key + ".npy"), mmap_mode="c")


def timing(part):
    # Estimate the scale on continuous training records only.
    rr = data("train", "rr")
    scaler = StandardScaler().fit(rr[np.isfinite(rr[:, 0])])
    raw = data(part, "rr")
    return np.column_stack(
        [np.nan_to_num(scaler.transform(raw)).clip(-6, 6), np.isfinite(raw[:, 0]).astype("f")]
    )


def classical_x(part, name):
    if name.startswith("xgboost"):
        return np.column_stack([data(part, "features"), data(part, "rr")])
    return np.column_stack([data(part, "features"), timing(part)])


def fit_classical(name):
    hp = Registry().get(name)["hyperparams"]
    y = data("train", "y")
    x = classical_x("train", name)
    scaler = None
    if name.startswith("svm"):
        scaler = StandardScaler().fit(x)
        x, y = cap_normal(scaler.transform(x).clip(-8, 8), y, hp["normal_cap"], SEED)
        w = weights(y, hp.get("alpha", 1))
        model = SVC(
            C=hp["C"],
            gamma=hp["gamma"],
            class_weight=dict(enumerate(w.tolist())),
            cache_size=640,
            random_state=SEED,
        )
        model.fit(x, y)
    elif name.startswith("random"):
        w = weights(y, hp.get("alpha", 1))
        w[1] *= hp.get("s", 1)
        w[3] *= hp.get("f", 1)
        model = RandomForestClassifier(
            **{k: hp[k] for k in ("n_estimators", "max_depth", "min_samples_leaf")},
            random_state=SEED,
            n_jobs=3,
            class_weight=dict(enumerate(w.tolist())) if "alpha" in hp else "balanced_subsample",
        )
        model.fit(x, y)
    else:
        model = XGBClassifier(
            n_estimators=160,
            max_depth=8,
            learning_rate=0.12,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=SEED,
            n_jobs=3,
            tree_method="hist",
            eval_metric="mlogloss",
            early_stopping_rounds=15,
        )
        w = weights(y, 0.5)
        w[1] *= hp.get("fit_s_multiplier", 1)
        model.fit(
            x,
            y,
            sample_weight=w[y],
            eval_set=[(classical_x("validation", name), data("validation", "y"))],
            verbose=False,
        )
    path = OUT / (name + ".joblib")
    joblib.dump((model, scaler), path, compress=2)
    probe = x[:100]
    np.testing.assert_array_equal(model.predict(probe), joblib.load(path)[0].predict(probe))
    print(name, "trained", flush=True)


def embed(name, part):
    model = Predictor.load(name).model
    encoder = model.network.network[:-1].eval()
    waves = data(part, "waves")
    with torch.inference_mode():
        embeddings = np.vstack(
            [
                encoder(
                    torch.from_numpy(model.preprocessor.transform(np.array(waves[i : i + 512])))[:, None, :]
                ).numpy()
                for i in range(0, len(waves), 512)
            ]
        )
    return np.column_stack([embeddings, timing(part)])


def head(dim):
    return nn.Sequential(nn.Linear(dim, 96), nn.ReLU(), nn.Dropout(0.15), nn.Linear(96, 5))


def deep_scores(bundle, features):
    net = head(features.shape[1])
    net.load_state_dict(bundle["state"])
    net.eval()
    with torch.no_grad():
        return (
            net(torch.from_numpy(((features - bundle["mean"]) / bundle["scale"]).clip(-8, 8)))
            .softmax(1)
            .numpy()
        )


def fit_deep(name):
    from sklearn.metrics import f1_score

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    hp = Registry().get(name)["hyperparams"]
    train = embed(name, "train")
    valid = embed(name, "validation")
    mean = train.mean(0)
    scale = np.maximum(train.std(0), 1e-5)
    x = torch.from_numpy(((train - mean) / scale).clip(-8, 8))
    v = torch.from_numpy(((valid - mean) / scale).clip(-8, 8))
    y = torch.tensor(data("train", "y"), dtype=torch.long)
    vy = data("validation", "y")
    net = head(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=hp["learning_rate"], weight_decay=hp["weight_decay"])
    loss = nn.CrossEntropyLoss(weight=torch.tensor(weights(y.numpy(), hp.get("weight_exponent", 0.5))))
    best = -1
    path = OUT / (name + ".pt")
    for epoch in range(hp["epochs"]):
        net.train()
        for idx in torch.randperm(len(x)).split(hp["batch_size"]):
            opt.zero_grad()
            loss(net(x[idx]), y[idx]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            probs = net(v).softmax(1).numpy()
        f = f1_score(vy, probs.argmax(1), labels=[0, 1, 2], average="macro", zero_division=0)
        if f > best:
            best = f
            best_probs = probs
            torch.save(
                dict(
                    state=net.state_dict(),
                    mean=torch.tensor(mean),
                    scale=torch.tensor(scale),
                    epoch=epoch + 1,
                ),
                path,
            )
    np.testing.assert_allclose(best_probs, deep_scores(load_deep(path), valid), atol=1e-6)
    print(name, best, flush=True)


def load_deep(path):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    for k in ["mean", "scale"]:
        bundle[k] = bundle[k].numpy()
    return bundle


def fast_svm(model, x):
    """Evaluate libsvm one-vs-one RBF margins in blocks, with sklearn OVR tie adjustment."""
    from sklearn.metrics.pairwise import rbf_kernel
    from itertools import combinations

    sv = model.support_vectors_
    offset = np.r_[0, np.cumsum(model.n_support_)]
    pairs = list(combinations(range(5), 2))
    coef = np.zeros((len(sv), len(pairs)))
    for k, (i, j) in enumerate(pairs):
        for c, d in [(i, j - 1), (j, i)]:
            sl = slice(offset[c], offset[c + 1])
            coef[sl, k] = model.dual_coef_[d, sl]
    result = []
    for start in range(0, len(x), 512):
        chunk = x[start : start + 512].astype(float)
        margins = rbf_kernel(chunk, sv, gamma=model._gamma) @ coef + model.intercept_
        votes = np.zeros((len(chunk), 5))
        total = np.zeros_like(votes)
        for k, (i, j) in enumerate(pairs):
            m = margins[:, k]
            votes[:, i] += m >= 0
            votes[:, j] += m < 0
            total[:, i] += m
            total[:, j] -= m
        result.append(votes + total / (3 * (np.abs(total) + 1)))
    out = np.vstack(result)
    np.testing.assert_allclose(out[:64], model.decision_function(x[:64]), atol=1e-6)
    return out


def predict(name, part):
    hp = Registry().get(name)["hyperparams"]
    if name.startswith(("mlp", "cnn")):
        p = deep_scores(load_deep(OUT / (name + ".pt")), embed(name, part))
    else:
        x = classical_x(part, name)
        if name == "xgboost":
            model = XGBClassifier(n_jobs=2)
            model.load_model(OUT.parent / "precision/context.ubj")
            p = model.predict_proba(x)
        else:
            model, scaler = joblib.load(OUT / (name + ".joblib"))
            if scaler is not None:
                margins = fast_svm(model, scaler.transform(x).clip(-8, 8))
                p = softmax(margins / Predictor.load(name).model.temperature, axis=1)
            else:
                p = model.predict_proba(x)
    factors = hp.get("decision_factors", [1, hp.get("decision_s_multiplier", 1), 1, 1, 1])
    p = p * np.array(factors)
    return p / p.sum(1, keepdims=True)


def original(name):
    model = Predictor.load(name).model
    waves = data("incart", "original")
    if not name.startswith("svm"):
        return model.predict(waves)
    x = model.preprocessor.transform(waves)
    scores = softmax(fast_svm(model.estimator, x) / model.temperature, axis=1)
    pred = model.adjust_scores(scores).argmax(1)
    np.testing.assert_array_equal(pred[:64], model.predict(waves[:64]))
    return pred
