"""Bounded training-only search. Use a fresh working directory outside shipped artifacts."""

import sys
from pathlib import Path
from copy import deepcopy

from sklearn.base import clone
from src.ecgml.config import ARTIFACTS
from src.ecgml.train import build_model, load_bundle, configure_runtime
from src.ecgml.data import load_training, training_partitions
from src.ecgml.imbalance import weights, cap_normal
from src.ecgml.utils import write_json


def fit(name, root):
    base = load_bundle(ARTIFACTS / "models" / name, name)
    settings = deepcopy(base.settings)
    configure_runtime(settings)
    (x, val, y, vy), _ = training_partitions(*load_training(), settings)
    directory = root / name
    directory.mkdir(parents=True, exist_ok=True)

    def save(model, params):
        dest = directory / params["id"]
        dest.mkdir()
        model.save(dest)
        write_json(dest / "trial.json", params)
        print(name, params, flush=True)

    if name in ("cnn1d", "mlp"):
        trials = {
            "cnn1d": [
                (0.25, 0, 0.002, 12, dict(channels=16, kernel=9, bins=6)),
                (0.5, 1, 0.001, 5, {}),
            ],
            "mlp": [
                (0, 0, 0.002, 25, dict(width=384, dropout=0.12)),
                (0.35, 0, 0.0015, 27, dict(width=512, dropout=0.15)),
                (0.5, 1, 0.001, 22, dict(width=256, dropout=0.2)),
            ],
        }
        for i, (alpha, gamma, lr, epochs, arch) in enumerate(trials[name]):
            configure_runtime(settings)
            options = dict(
                architecture=arch,
                weight_exponent=alpha,
                focal_gamma=gamma,
                epochs=epochs,
                patience=5,
                learning_rate=lr,
                batch_size=256 if i else 512,
                weight_decay=1e-5 if i else 5e-5,
            )
            cfg = deepcopy(settings)
            cfg["deep"].update(options)
            model = build_model(name, cfg)
            if name == "cnn1d" and i == 1:
                model.network.load_state_dict(base.network.state_dict())
                options["initialized_from_base"] = True
            history = model.fit(
                x,
                y,
                val,
                vy,
                callbacks=lambda e, t, loss, f: print(name, i, e, round(f, 5), flush=True),
            )
            save(model, dict(id=str(i), **options, history=history))
        return

    tx = base.preprocessor.transform(x)
    tv = base.preprocessor.transform(val)
    if name == "svm_rbf":
        tx, y = cap_normal(tx, y, settings[name]["normal_cap"], settings["seed"])
        configs = [
            dict(C=10, gamma="scale", alpha=0.45),
            dict(C=30, gamma="auto", alpha=0.25),
        ]
    elif name == "random_forest":
        configs = [
            dict(
                n_estimators=220,
                max_depth=30,
                min_samples_leaf=1,
                alpha=0.45,
                s=1.5,
                f=1.25,
            ),
            dict(
                n_estimators=200,
                max_depth=None,
                min_samples_leaf=1,
                alpha=0,
                s=2.0,
                f=1.5,
            ),
        ]
    else:
        configs = [
            dict(max_depth=d, learning_rate=lr, s=s, f=f, alpha=0.5)
            for d, lr, s, f in [
                (8, 0.1, 1.5, 1.5),
                (6, 0.08, 2, 1.25),
                (8, 0.075, 1.25, 2),
            ]
        ]
    for i, params in enumerate(configs):
        model = deepcopy(base)
        args = {k: v for k, v in params.items() if k not in ("alpha", "s", "f")}
        w = weights(y, params["alpha"])
        w[1] *= params.get("s", 1)
        w[3] *= params.get("f", 1)
        if name != "svm_rbf":
            args["n_jobs"] = settings["runtime"]["threads"]
        if name != "xgboost":
            args["class_weight"] = None
        est = clone(base.estimator).set_params(**args)
        kwargs = dict(eval_set=[(tv, vy)], verbose=False) if name == "xgboost" else {}
        est.fit(tx, y, sample_weight=w[y], **kwargs)
        if name != "svm_rbf":
            est.set_params(n_jobs=1)
        model.estimator = est
        model.options.update(params)
        save(model, dict(id=str(i), **params, weights=w.tolist()))


if __name__ == "__main__":
    fit(sys.argv[1], Path(sys.argv[2]))
