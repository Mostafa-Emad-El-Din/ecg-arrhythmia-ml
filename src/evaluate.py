import argparse
import csv
import json
from time import perf_counter

import joblib
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support, roc_auc_score,
)
from torch import nn

from .config import CLASSES, MODEL_NAMES, MODELS, REPORTS, SEED, normalize
from .data_loader import load_mitbih, load_ptb, split_train
from .eda import COLORS, chart, save, save_json
from .models_classical import build_model
from .models_deep import ECGHybridCNNBiLSTM, load_deep
from .preprocessing import FEATURE_NAMES, extract_ecg_features, rebalance
from .train import configure_runtime, fit_deep, stratified_subset, training_splits


def model_path(name):
    return MODELS / (f"{name}.pt" if name in ("mlp", "cnn", "hybrid") else f"{name}.joblib")


def load_classifier(name):
    path = model_path(name)
    return load_deep(name, path) if path.suffix == ".pt" else joblib.load(path)


def probabilities(model, beats):
    if isinstance(model, nn.Module):
        normalized = normalize(beats)
        with torch.inference_mode():
            groups = torch.split(torch.from_numpy(normalized[:, None, :]), 256)
            return torch.cat([model(group).softmax(-1) for group in groups]).numpy()
    return model.predict_proba(extract_ecg_features(beats))


def measure(y, probs):
    pred = probs.argmax(axis=1)
    precision, recall, per_f1, support = precision_recall_fscore_support(y, pred, labels=np.arange(5), zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)), "balancedAccuracy": float(balanced_accuracy_score(y, pred)),
        "macroF1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weightedF1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "prAuc": float(average_precision_score(np.eye(5)[y], probs, average="macro")),
        "recall": recall.tolist(), "precision": precision.tolist(), "f1": per_f1.tolist(), "support": support.tolist(),
        "confusion": confusion_matrix(y, pred, labels=np.arange(5)).tolist(),
    }


def noise_levels(x):
    rng = np.random.default_rng(SEED)
    power = (x ** 2).mean(1, keepdims=True)
    return {
        str(snr): (x + rng.normal(size=x.shape) * np.sqrt(power / (10 ** (snr / 10)))).astype(np.float32)
        for snr in (20, 15, 10)
    }


def benchmark_model(name, x, y, noisy, training, iterations):
    model = load_classifier(name)
    result = measure(y, probabilities(model, x))
    for _ in range(10):
        probabilities(model, x[:1])
    previous_jobs = getattr(model, "n_jobs", None)
    if previous_jobs is not None:
        model.set_params(n_jobs=1)
    elapsed = np.zeros(iterations)
    for index in range(iterations):
        started = perf_counter()
        probabilities(model, x[index:index + 1])
        elapsed[index] = (perf_counter() - started) * 1000
    if previous_jobs is not None:
        model.set_params(n_jobs=previous_jobs)
    started = perf_counter()
    probabilities(model, x[:1000])
    throughput = 1000 / (perf_counter() - started)
    result.update({
        "id": name, "latencyMs": float(elapsed.mean()), "latencyP95Ms": float(np.percentile(elapsed, 95)),
        "beatsPerSecond": throughput, "trainingSeconds": training["seconds"][name],
        "sizeMb": model_path(name).stat().st_size / (1024 ** 2),
        "noise": {snr: float(f1_score(y, probabilities(model, signal).argmax(1), average="macro", zero_division=0))
                  for snr, signal in noisy.items()},
    })
    if name in ("rf", "xgb"):
        importance = model.feature_importances_
        selected = np.argsort(importance)[-20:]
        fig, axes = chart(size=(8, 5.6))
        axes[0, 0].barh([FEATURE_NAMES[i] for i in selected], importance[selected], color=COLORS[0])
        axes[0, 0].set_xlabel("Model feature importance")
        save(fig, "06_rf_feature_importance" if name == "rf" else "07_xgb_feature_importance")
    print(f"  {name}: macro-F1 {result['macroF1']:.4f}, CPU {result['latencyMs']:.2f} ms/beat", flush=True)
    return result


def ptb_transfer(quick):
    try:
        x, test_x, y, test_y = load_ptb()
    except FileNotFoundError:
        return None
    x, val_x, y, val_y = split_train(x, y)
    if quick:
        x, y = stratified_subset(x, y, 1200)
    base = load_classifier("hybrid")
    model = ECGHybridCNNBiLSTM(n_classes=2)
    for name in ("cnn", "encoder", "attention"):
        block = getattr(model, name)
        block.load_state_dict(getattr(base, name).state_dict())
        block.requires_grad_(False)
    model = fit_deep(model, normalize(x), y, normalize(val_x), val_y, 2 if quick else 5, frozen_cnn=True)
    prob = probabilities(model, test_x)
    return {"rocAuc": float(roc_auc_score(test_y, prob[:, 1])),
            "f1": float(f1_score(test_y, prob.argmax(1), zero_division=0)),
            "trainRows": len(y), "testRows": len(test_y)}


def imbalance_ablation(quick):
    (x, val_x, y, val_y), _ = training_splits()
    if quick:
        x, y = stratified_subset(x, y, 5000)
    x, val_x = extract_ecg_features(x), extract_ecg_features(val_x)
    resampled_x, resampled_y = rebalance(x, y, limit=1600 if quick else 10_000)
    variants = [("Unweighted", x, y, False), ("Class weighted", x, y, True), ("SMOTE + undersampling", resampled_x, resampled_y, False)]
    results = []
    for name, inputs, labels, weighted in variants:
        forest = build_model("rf", quick=True, weighted=weighted)
        forest.fit(inputs, labels)
        result = measure(val_y, forest.predict_proba(val_x))
        results.append({"method": name, "macroF1": result["macroF1"], "sRecall": result["recall"][1], "fRecall": result["recall"][3]})
    return results


def generate_charts(results):
    fig, axes = chart(size=(8, 4))
    axis = axes[0, 0]
    for row in results:
        axis.scatter(row["latencyMs"], row["macroF1"], color=COLORS[0])
        axis.annotate(row["id"].upper(), (row["latencyMs"], row["macroF1"]), xytext=(5, 4), textcoords="offset points")
    axis.set_xscale("log")
    axis.set_xlabel("Single-beat CPU latency (ms)")
    axis.set_ylabel("Macro-F1")
    save(fig, "08_model_comparison_f1_vs_latency")

    fig, axes = chart(2, 3, (10, 6))
    for axis, row in zip(axes.ravel(), results):
        counts = np.array(row["confusion"])
        rates = counts / np.maximum(counts.sum(1, keepdims=True), 1)
        axis.imshow(rates, vmin=0, vmax=1, cmap="viridis")
        axis.set_xticks(range(5), CLASSES)
        axis.set_yticks(range(5), CLASSES)
        axis.set_title(row["id"].upper())
    save(fig, "09_confusion_matrices_grid")

    fig, axes = chart(size=(8, 4))
    axis = axes[0, 0]
    for index, row in enumerate(results):
        axis.plot([10, 15, 20], [row["noise"][str(snr)] for snr in (10, 15, 20)],
                  "o-", color=(*COLORS, "#f285ad")[index], label=row["id"].upper())
    axis.set_xlabel("Signal-to-noise ratio (dB)")
    axis.set_ylabel("Macro-F1")
    axis.legend(facecolor="#1b2331", edgecolor="#344055")
    save(fig, "10_noise_robustness_curve")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the six ECG models against the held-out Kaggle test split.")
    parser.add_argument("--quick", action="store_true", help="Use a 5,000-beat test subset and shorter auxiliary experiments.")
    args = parser.parse_args()
    configure_runtime()
    training = json.loads((MODELS / "training.json").read_text(encoding="utf-8"))
    _, (x, y) = load_mitbih()
    if args.quick:
        x, y = stratified_subset(x, y, 5000)
    noisy = noise_levels(x)
    results = [benchmark_model(name, x, y, noisy, training, 60 if args.quick else 500) for name in MODEL_NAMES]
    transfer = ptb_transfer(args.quick)
    ablation = imbalance_ablation(args.quick)
    save_json("benchmark_results", {"models": results, "training": training, "testRows": len(y),
                                    "ptbTransfer": transfer, "imbalance": ablation})
    with (REPORTS / "benchmark_table.csv").open("w", encoding="utf-8", newline="") as output:
        fields = ["id", "macroF1", "balancedAccuracy", "prAuc", "sRecall", "vRecall", "latencyMs",
                  "latencyP95Ms", "trainingSeconds", "sizeMb", "beatsPerSecond"]
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows({**row, "sRecall": row["recall"][1], "vRecall": row["recall"][2]} for row in results)
    generate_charts(results)


if __name__ == "__main__":
    main()
