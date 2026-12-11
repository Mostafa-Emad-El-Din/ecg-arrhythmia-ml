"""Fit and persist isolated ECG bundles using only training CSV inputs."""

import hashlib
import json
import logging
import random
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
import xgboost
from sklearn.metrics import f1_score
from threadpoolctl import threadpool_limits

from .config import ARTIFACTS
from .constants import CLASS_IDS, DEEP_IDS, MODEL_IDS
from .data import counts, load_training, training_partitions
from .models.base import BaseECGModel
from .models.classical import ClassicalModel
from .models.deep import DeepModel
from .utils import timestamp, write_json

LOG = logging.getLogger(__name__)


def configure_runtime(settings: dict) -> None:
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(settings["runtime"]["threads"])


def build_model(name: str, settings: dict) -> BaseECGModel:
    if name not in MODEL_IDS:
        raise ValueError(f"Unknown model {name}.")
    return DeepModel(name, settings) if name in DEEP_IDS else ClassicalModel(name, settings)


def load_bundle(directory: Path, name: str) -> BaseECGModel:
    if name not in MODEL_IDS:
        raise ValueError(f"Unknown model {name}.")
    return DeepModel.load(directory) if name in DEEP_IDS else ClassicalModel.load(directory)


def train_model(name: str, settings: dict, split: tuple, output: Path, *, model=None, source="base",
                parent_id=None, data_hash=None, weighted=True, callback=None) -> dict:
    configure_runtime(settings)
    x, val, y, val_y = split
    model = model or build_model(name, settings)
    started = perf_counter()
    with threadpool_limits(limits=settings["runtime"]["threads"]):
        fitted = model.fit(x, y, val, val_y, class_weight=weighted, callbacks=callback)
    seconds = perf_counter() - started
    val_score = f1_score(val_y, model.predict(val), labels=CLASS_IDS, average="macro", zero_division=0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        model.save(bundle)
        sizes = [p.stat().st_size for p in bundle.iterdir()]
        if max(sizes) >= 50_000_000:
            raise ValueError(f"{name} exceeds the 50 MB per-file bundle limit.")
        meta = {
            "model_id": output.name, "name": name, "family": model.family,
            "created_at": timestamp(), "source": source, "parent_id": parent_id, "seed": settings["seed"],
            "config_hash": hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest(),
            "training_data_hash": data_hash, "train_size": len(y), "class_counts": counts(y),
            "hyperparams": model.options, "train_time_s": seconds, "val_metrics": {"macro_f1": float(val_score)},
            "training_history": fitted,
            "lib_versions": {**{package: version(package) for package in ("numpy", "scikit-learn", "torch")}, "xgboost": xgboost.__version__},
            "n_params": model.param_count(), "file_size_mb": sum(sizes) / 1_000_000,
        }
        write_json(bundle / "meta.json", meta)
        if output.exists():
            for file in bundle.iterdir():
                file.replace(output / file.name)
        else:
            bundle.rename(output)
    LOG.info("%s validation Macro-F1 %.4f in %.1f s", name, val_score, seconds)
    return meta


def train_all(names: tuple[str, ...], settings: dict) -> None:
    configure_runtime(settings)
    split, _ = training_partitions(*load_training(), settings)
    LOG.info("Training split has %s", counts(split[2]))
    for name in names:
        LOG.info("Fitting %s", name)

        def update(epoch, train_loss, val_loss, score):
            LOG.info("%s round %d, validation Macro-F1 %.4f", name, epoch, score)

        train_model(name, settings, split, ARTIFACTS / "models" / name, callback=update)
