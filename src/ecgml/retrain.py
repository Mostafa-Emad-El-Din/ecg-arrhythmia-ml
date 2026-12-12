"""Adapt a trusted base bundle, using disjoint uploaded holdout and replay."""

import contextlib
import io
import os
import shutil
import subprocess
import sys
from copy import deepcopy
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np

from .config import DEFAULT, ROOT, SHIPPED, load_config
from .data import counts, row_keys, subset
from .inference import BeatsFrame, ECGInputError
from .metrics import classification_metrics
from .registry import Registry
from .train import build_model, load_bundle, train_model
from .utils import digest, read_json, write_json


def validate_upload(frame: BeatsFrame) -> dict:
    if frame.y is None:
        raise ECGInputError("Retraining needs a label in the 188th column.")
    if len(frame.y) < 200:
        raise ECGInputError("Provide at least 200 labeled beats.")
    if np.unique(frame.y).size < 2:
        raise ECGInputError("Provide labeled beats from at least two classes.")
    return counts(frame.y)


def load_subset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return data["X"], data["y"]


def split_upload(x: np.ndarray, y: np.ndarray, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    groups = []
    _, keys = np.unique(row_keys(x), return_inverse=True)
    for label in np.unique(y):
        ids = np.flatnonzero(y == label)
        group_ids = rng.permutation(np.unique(keys[ids]))
        if len(group_ids) < 3:
            groups.append((ids, np.empty(0, dtype=int), np.empty(0, dtype=int)))
            continue
        holdout_count = min(len(group_ids) - 2, max(1, round(.20 * len(group_ids))))
        val_count = min(len(group_ids) - holdout_count - 1, max(1, round(.15 * (len(group_ids) - holdout_count))))
        holdout_ids = group_ids[:holdout_count]
        val_ids = group_ids[holdout_count:holdout_count + val_count]
        on_holdout, on_val = np.isin(keys[ids], holdout_ids), np.isin(keys[ids], val_ids)
        groups.append((ids[~(on_holdout | on_val)], ids[on_val], ids[on_holdout]))
    train, val, holdout = (np.concatenate(parts) for parts in zip(*groups, strict=True))
    # Duplicate waveforms with opposing labels can otherwise cross the partitions.
    val = val[~np.isin(keys[val], keys[train])]
    holdout = holdout[~np.isin(keys[holdout], keys[np.r_[train, val]])]
    if not len(holdout) or not len(val):
        raise ECGInputError("Provide more distinct beats per class for validation and held-out evaluation.")
    return (x[train], y[train]), (x[val], y[val]), (x[holdout], y[holdout])


def adapt(x: np.ndarray, y: np.ndarray, parent_id: str, output: Path, options: dict, *,
          registry: Registry | None = None, replay: tuple | None = None, evaluation: tuple | None = None,
          checkpoint=None) -> dict:
    registry = registry or Registry()
    meta = registry.get(parent_id)
    parent_dir, name = registry.path(parent_id), meta["name"]
    settings = deepcopy(load_config(DEFAULT))
    seed = options["seed"]
    settings["seed"] = seed
    settings["runtime"]["threads"] = 2
    base = load_bundle(parent_dir, name)
    settings["features"]["mode"] = base.settings["features"]["mode"]
    settings["preprocessing"] = base.settings["preprocessing"].copy()
    (train_x, train_y), (val_x, val_y), (holdout_x, holdout_y) = split_upload(x, y, seed)
    replay_x, replay_y = replay if replay is not None else load_subset(SHIPPED / "base_subset.npz")
    eligible = ~np.isin(row_keys(replay_x), row_keys(np.concatenate((holdout_x, val_x))))
    replay_x, replay_y = replay_x[eligible], replay_y[eligible]
    size = min(len(replay_y), max(100, round(len(train_y) * options["replay"])))
    replay_x, replay_y = subset(replay_x, replay_y, size, seed)
    fit = (np.concatenate((train_x, replay_x)), val_x, np.concatenate((train_y, replay_y)), val_y)
    quick_x, quick_y = evaluation if evaluation is not None else load_subset(SHIPPED / "test_subset.npz")
    unique_test = ~np.isin(row_keys(quick_x), row_keys(x))
    quick_x, quick_y = quick_x[unique_test], quick_y[unique_test]
    if not len(quick_y):
        raise ECGInputError("The upload overlaps the entire reference set. Choose different beats.")
    before = {"uploaded": classification_metrics(holdout_y, base.predict_proba(holdout_x)),
              "reference": classification_metrics(quick_y, base.predict_proba(quick_x))}
    model = None
    if base.family == "deep":
        settings["deep"] = {**base.options, "epochs": options["epochs"]}
        if options["mode"] == "fine_tune":
            model = base
            model.settings = settings
            model.options = {**settings["deep"], "learning_rate": settings["retrain"]["fine_tune_lr"]}
            model.warm_start = True
    else:
        settings[name] = {key: value for key, value in base.options.items() if key != "search"}
        if name == "svm_rbf":
            settings[name]["candidates"] = [settings[name]["C"]]
        if name == "xgboost" and options["mode"] == "scratch":
            model = build_model(name, settings)
            model.s_score_multiplier = base.s_score_multiplier
        if name == "xgboost" and options["mode"] == "fine_tune":
            model = base
            model.settings = settings
            booster = base.estimator.get_booster()
            model.warm_start = booster[:base.estimator.best_iteration + 1] if hasattr(
                base.estimator, "best_iteration"
            ) else booster
            model.options = settings[name].copy()
    new_meta = train_model(
        name, settings, fit, output, model=model, source="user", parent_id=parent_id, data_hash=digest(x, y),
        weighted=options["weighted"], callback=checkpoint,
    )
    fitted = load_bundle(output, name)
    after = {"uploaded": classification_metrics(holdout_y, fitted.predict_proba(holdout_x)),
             "reference": classification_metrics(quick_y, fitted.predict_proba(quick_x))}
    return {"model_id": output.name, "before": before, "after": after, "options": options,
            "mode_effective": ("refit" if name in {"svm_rbf", "random_forest"} else options["mode"]),
            "training_history": new_meta["training_history"],
            "rows": {"upload_fit": len(train_y), "replay": len(replay_y), "validation": len(val_y),
                     "upload_holdout": len(holdout_y), "reference": len(quick_y)}}


class TrainingJob:
    """Supervise a killable worker without blocking the Streamlit session."""

    def __init__(self, user_root: Path, frame: BeatsFrame, parent_id: str, options: dict, timeout: int = 600):
        validate_upload(frame)
        self.model_id = f"user-{uuid4().hex}"
        self.user_root = user_root
        self.root = user_root / ".pending" / self.model_id
        self.root.mkdir(parents=True)
        self.started = monotonic()
        self.timeout = timeout
        try:
            np.savez_compressed(self.root / "input.npz", X=frame.X, y=frame.y)
            write_json(self.root / "request.json", {"options": options, "parent": parent_id, "timeout": timeout})
            self.process = subprocess.Popen(
                [sys.executable, "-m", "scripts.retrain_worker", str(self.root)],
                cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                env={**os.environ, "PYTHONHASHSEED": str(options.get("seed", 42))},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, ValueError):
            shutil.rmtree(self.root, ignore_errors=True)
            raise

    def status(self) -> dict:
        if self.process.poll() is None and monotonic() - self.started >= self.timeout:
            return self.stop("timeout")
        path = self.root / "status.json"
        current = read_json(path) if path.is_file() else {"state": "running", "curve": []}
        if current["state"] == "running" and self.process.poll() is not None:
            return self.stop("error")
        return current

    def stop(self, reason: str = "cancelled") -> dict:
        if self.process.poll() is None:
            with contextlib.suppress(ProcessLookupError):
                self.process.kill()
            self.process.wait()
        shutil.rmtree(self.user_root / self.model_id, ignore_errors=True)
        with contextlib.suppress(FileNotFoundError):
            (self.root / "input.npz").unlink()
        status = {"state": reason, "curve": []}
        write_json(self.root / "status.json", status)
        return status

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.wait(timeout=10)
        shutil.rmtree(self.root, ignore_errors=True)


def bundle_zip(directory: Path) -> bytes:
    from .transfer import pack_bundle

    buffer = io.BytesIO()
    pack_bundle(directory, buffer)
    return buffer.getvalue()


def worker_exit(status: Path) -> None:
    write_json(status, {"state": "timeout", "curve": []})
    os._exit(124)
