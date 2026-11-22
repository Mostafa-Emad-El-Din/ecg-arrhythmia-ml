import argparse
import copy
import hashlib
import json
import random
import shutil
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from .config import LENGTH, MODELS, PROCESSED, PUBLIC, RAW, SEED, normalize
from .data_loader import read_beats, split_train, tensor_dataset
from .models_classical import build_model
from .models_deep import DEEP_MODELS, load_deep
from .preprocessing import class_weights, extract_ecg_features


def configure_runtime():
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def training_splits():
    x, y = read_beats(RAW / "mitbih_train.csv")
    x, reserved_x, y, reserved_y = train_test_split(x, y, test_size=0.15, stratify=y, random_state=SEED)
    return split_train(x, y), (reserved_x, reserved_y)


def stratified_subset(x, y, size):
    if size >= len(y):
        return x, y
    selected, _, labels, _ = train_test_split(x, y, train_size=size, stratify=y, random_state=SEED)
    return selected, labels


def fit_deep(model, train_x, train_y, val_x, val_y, epochs, *, lr=0.001, device="cpu", frozen_cnn=False):
    model.to(device)
    training = DataLoader(tensor_dataset(train_x, train_y), batch_size=128, shuffle=True, drop_last=len(train_y) % 128 == 1)
    validation = DataLoader(tensor_dataset(val_x, val_y), batch_size=256)
    class_count = next(layer.out_features for layer in reversed(list(model.modules())) if isinstance(layer, nn.Linear))
    weights = torch.tensor(np.sqrt(class_weights(train_y, class_count)), device=device)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
    best_score = -1.0
    best_weights = None
    stalled = 0
    for epoch in range(epochs):
        model.train()
        if frozen_cnn:
            model.cnn.eval()
        for signals, labels in training:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(signals.to(device)), labels.to(device))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            predictions = torch.cat([model(signals.to(device)).argmax(dim=1).cpu() for signals, _ in validation])
        score = f1_score(val_y, predictions.numpy(), labels=list(range(class_count)), average="macro", zero_division=0)
        scheduler.step(score)
        print(f"  Epoch {epoch + 1:02d}: validation macro-F1 {score:.4f}", flush=True)
        if score > best_score:
            best_score, stalled = score, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            stalled += 1
            if stalled >= 5:
                break
    model.load_state_dict(best_weights)
    return model.cpu().eval()


def export_onnx(model):
    class Probabilities(nn.Module):
        def __init__(self, classifier):
            super().__init__()
            self.classifier = classifier

        def forward(self, samples):
            context, attention = self.classifier.encode(samples)
            probabilities = torch.softmax(self.classifier.head(context), dim=-1)
            return probabilities, attention.squeeze(-1)

    target = MODELS / "hybrid_cnn_bilstm.onnx"
    # Export a fixed one-beat graph for predictable CPU and WASM execution.
    torch.onnx.export(
        Probabilities(model.eval()), torch.zeros(1, 1, LENGTH), target,
        input_names=["signal"], output_names=["probabilities", "attention"], opset_version=17, dynamo=False,
    )
    public = PUBLIC / "models"
    public.mkdir(parents=True, exist_ok=True)
    shutil.copy2(target, public / target.name)


def feature_splits(x, val_x, suffix):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"mitbih_features_{suffix}.npz"
    digest = hashlib.sha256()
    for beats in (x, val_x):
        digest.update(np.ascontiguousarray(beats))
    signature = digest.hexdigest()
    if path.exists():
        with np.load(path, allow_pickle=False) as cache:
            if str(cache["signature"]) == signature:
                return cache["train"], cache["validation"]
    features, validation = extract_ecg_features(x), extract_ecg_features(val_x)
    np.savez_compressed(path, signature=signature, train=features, validation=validation)
    return features, validation


def main():
    parser = argparse.ArgumentParser(description="Train six ECG models.")
    run = parser.add_mutually_exclusive_group(required=True)
    run.add_argument("--fast-dev-run", action="store_true")
    run.add_argument("--full", action="store_true")
    parser.add_argument("--epochs", type=int, help="Override the deep-model epoch limit.")
    parser.add_argument("--svm-exact", action="store_true")
    args = parser.parse_args()
    epochs = args.epochs if args.epochs is not None else (2 if args.fast_dev_run else 12)
    if epochs < 1:
        parser.error("--epochs must be positive")
    configure_runtime()
    MODELS.mkdir(parents=True, exist_ok=True)
    (x, val_x, y, val_y), _ = training_splits()
    if args.fast_dev_run:
        x, y = stratified_subset(x, y, 5000)
        val_x, val_y = stratified_subset(val_x, val_y, 2500)

    tag = "fast development" if args.fast_dev_run else "full"
    timings = {}
    feat_x, feat_val = feature_splits(x, val_x, "quick" if args.fast_dev_run else "full")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in ("svm", "rf", "xgb"):
        print(f"Training {name} ({len(y):,} beats)", flush=True)
        model = build_model(name, args.fast_dev_run, args.svm_exact)
        model_x, model_y = (feat_x, y)
        if name == "svm" and args.svm_exact:
            model_x, model_y = stratified_subset(feat_x, y, 25_000)
        started = perf_counter()
        if name == "xgb":
            model.fit(model_x, model_y, sample_weight=class_weights(model_y)[model_y], eval_set=[(feat_val, val_y)], verbose=False)
        else:
            model.fit(model_x, model_y)
        timings[name] = perf_counter() - started
        joblib.dump(model, MODELS / f"{name}.joblib", compress=3)

    x, val_x = normalize(x), normalize(val_x)
    for name, constructor in DEEP_MODELS.items():
        print(f"Training {name} on {device} ({len(y):,} beats)", flush=True)
        started = perf_counter()
        model = fit_deep(constructor(), x, y, val_x, val_y, epochs, device=device)
        timings[name] = perf_counter() - started
        torch.save(model.state_dict(), MODELS / f"{name}.pt")
    export_onnx(load_deep("hybrid", MODELS / "hybrid.pt"))
    (MODELS / "training.json").write_text(json.dumps({
        "mode": tag, "train_rows": len(y), "validation_rows": len(val_y), "epoch_limit": epochs,
        "device": device, "seconds": timings,
        "svm": "exact RBF" if args.fast_dev_run or args.svm_exact else "Nyström RBF approximation",
    }, indent=2), encoding="utf-8")
    print("Exported hybrid ONNX and six checkpoints.", flush=True)


if __name__ == "__main__":
    main()
