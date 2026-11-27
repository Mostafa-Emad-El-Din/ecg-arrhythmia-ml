from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd
import torch

from .config import LENGTH, MODELS, normalize
from .evaluate import measure, probabilities
from .models_deep import load_deep
from .train import fit_deep, stratified_subset, training_splits


def validate_labeled_csv(frame):
    if not 10 <= len(frame) <= 2000 or frame.shape[1] != LENGTH + 1:
        raise ValueError("Expected 10–2,000 rows with 187 finite samples and one label each.")
    try:
        samples = frame.iloc[:, :-1].to_numpy(dtype=np.float32, copy=True)
        labels = frame.iloc[:, -1].to_numpy(dtype=np.float64)
    except (ValueError, TypeError) as error:
        raise ValueError("Every ECG sample and label must be numeric.") from error
    if not np.isfinite(samples).all():
        raise ValueError("Expected 10–2,000 rows with 187 finite samples and one label each.")
    if not np.isin(labels, range(5)).all():
        raise ValueError("Class labels must be integers from 0 to 4.")
    return samples, labels.astype(np.int64)


def retrain_hybrid_model(frame: pd.DataFrame, base: Path, epochs=3, lr=0.0003, freeze_cnn=True):
    new_x, new_y = validate_labeled_csv(frame)
    (train_x, val_x, train_y, val_y), _ = training_splits()
    replay_x, replay_y = stratified_subset(train_x, train_y, 1000)
    val_x, val_y = stratified_subset(val_x, val_y, 3000)
    model = load_deep("hybrid", base)
    before = measure(val_y, probabilities(model, val_x))
    if freeze_cnn:
        model.cnn.requires_grad_(False)
    train_x = normalize(np.concatenate([replay_x, new_x]))
    train_y = np.concatenate([replay_y, new_y])
    # Evaluate on validation. The benchmark test split stays reserved for offline evaluation.
    started = perf_counter()
    trained = fit_deep(model, train_x, train_y, normalize(val_x), val_y, epochs, lr=lr, frozen_cnn=freeze_cnn)
    after = measure(val_y, probabilities(trained, val_x))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    checkpoint = f"hybrid_retrained_{timestamp}_{uuid4().hex[:8]}"
    temp = MODELS / f"{checkpoint}.tmp"
    torch.save(trained.state_dict(), temp)
    temp.replace(MODELS / f"{checkpoint}.pt")
    return {"before": before, "after": after, "seconds": perf_counter() - started,
            "checkpointId": checkpoint, "validationRows": len(val_y)}
