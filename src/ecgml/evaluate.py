"""Evaluate frozen base models and independently stress their inputs."""

import logging
from time import perf_counter

import numpy as np
from sklearn.metrics import f1_score

from .benchmark import aggregate
from .config import ARTIFACTS, RAW
from .constants import CLASS_COLORS, CLASS_IDS, CLASS_NAMES, DEEP_IDS, MODEL_IDS, MODEL_LABELS
from .data import TEST_FILE, load_mitbih, load_training, row_keys, subset
from .features import feature_names
from .metrics import bootstrap, classification_metrics, precision_recall
from .train import configure_runtime, load_bundle
from .utils import read_json, write_json

LOG = logging.getLogger(__name__)


def distortions(x: np.ndarray, seed: int):
    rng = np.random.default_rng(seed)
    t = np.arange(x.shape[1]) / 125
    noise = rng.standard_normal(x.shape, dtype=np.float32)
    power = (x ** 2).mean(1, keepdims=True)
    for snr in (30, 20, 10, 5):
        yield "Noise", snr, x + noise * np.sqrt(power / (10 ** (snr / 10)))
    for amplitude in (.05, .1, .2):
        phase = rng.uniform(0, 2 * np.pi, (len(x), 1))
        yield "Baseline wander", amplitude, x + amplitude * np.sin(2 * np.pi * .5 * t + phase)
    for amplitude in (.8, 1.2):
        yield "Amplitude scale", amplitude, np.clip(x * amplitude, 0, 1)
    yield "Time shift", -5, np.pad(x[:, 5:], ((0, 0), (0, 5)))
    yield "Time shift", 5, np.pad(x[:, :-5], ((0, 0), (5, 0)))


def evaluate_model(name: str, x: np.ndarray, y: np.ndarray, settings: dict, overlap: np.ndarray) -> dict:
    directory = ARTIFACTS / "models" / name
    meta = read_json(directory / "meta.json")
    model = load_bundle(directory, name)
    scores = model.predict_proba(x)
    result = classification_metrics(y, scores)
    if overlap.any():
        result["macro_f1_without_exact_overlap"] = classification_metrics(y[~overlap], scores[~overlap])["macro_f1"]
    result["pr_auc"], result["pr_curves"] = precision_recall(y, scores)
    config = settings["evaluate"]
    seed = settings["seed"]
    result["ci95"] = bootstrap(y, scores.argmax(1), config["bootstrap_trials"], seed)
    for _ in range(12):
        model.predict_proba(x[:1])
    timings = []
    for i in range(config["latency_trials"]):
        start = perf_counter()
        model.predict_proba(x[i:i + 1])
        timings.append(1000 * (perf_counter() - start))
    size = min(512, len(x))
    start = perf_counter()
    for _ in range(4):
        model.predict_proba(x[:size])
    result.update(
        latency_ms_median=float(np.median(timings)), latency_ms_p95=float(np.percentile(timings, 95)),
        throughput_bps=size * 4 / (perf_counter() - start), train_time_s=meta["train_time_s"],
        size_mb=meta["file_size_mb"], params=meta["n_params"], training_history=meta["training_history"],
    )
    x_sample, y_sample = subset(x, y, config["robustness_size"], seed)
    clean = float(f1_score(y_sample, model.predict(x_sample), labels=CLASS_IDS, average="macro", zero_division=0))
    result["robustness"] = {"clean_macro_f1": clean, "conditions": []}
    for family, condition, signals in distortions(x_sample, seed):
        noisy = float(f1_score(y_sample, model.predict(signals.astype(np.float32)), labels=CLASS_IDS,
                               average="macro", zero_division=0))
        result["robustness"]["conditions"].append(
            {"family": family, "condition": condition, "macro_f1": noisy, "drop": clean - noisy}
        )
    if name in {"random_forest", "xgboost"}:
        features = feature_names(model.preprocessor.mode)
        importance = dict(sorted(zip(features, model.estimator.feature_importances_.astype(float), strict=True),
                                 key=lambda item: item[1], reverse=True))
        write_json(ARTIFACTS / "eda" / f"importance_{name}.json", importance)
    meta["test_metrics"] = {key: result[key] for key in ("macro_f1", "accuracy", "balanced_accuracy", "pr_auc")}
    write_json(directory / "meta.json", meta)
    write_json(ARTIFACTS / "reports" / "per_model" / f"{name}.json", result)
    LOG.info("%s test Macro-F1 %.4f", name, result["macro_f1"])
    return result


def evaluate_all(settings: dict, names: tuple = MODEL_IDS) -> None:
    settings = {**settings, "runtime": {"threads": 2}}
    configure_runtime(settings)
    x, y = load_mitbih(RAW / TEST_FILE)
    train_x, _ = load_training()
    overlap = np.isin(row_keys(x), row_keys(train_x))
    for name in names:
        LOG.info("Evaluating %s", name)
        evaluate_model(name, x, y, settings, overlap)
    if all((ARTIFACTS / "reports" / "per_model" / f"{name}.json").exists() for name in MODEL_IDS):
        report = aggregate(len(x), {"source": TEST_FILE, "exact_train_overlap_rows": int(overlap.sum()),
                                    "patient_ids_available": False, "cpu_threads": 2})
        make_figures(report)


def make_figures(report: dict) -> None:
    import matplotlib.pyplot as plt

    folder = ARTIFACTS / "reports" / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    models = report["models"]
    fig, axes = plt.subplots(2, 3, figsize=(11, 7), layout="constrained")
    panels = axes.ravel()
    for axis, (name, row) in zip(panels[:len(models)], models.items(), strict=True):
        image = axis.imshow(row["confusion_normalized"], vmin=0, vmax=1, cmap="viridis")
        axis.set(xticks=CLASS_IDS, yticks=CLASS_IDS, xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
                 xlabel="Predicted", ylabel="True", title=MODEL_LABELS[name])
    for axis in panels[len(models):]:
        axis.set_visible(False)
    fig.colorbar(image, ax=list(panels[:len(models)]), shrink=.65)
    fig.savefig(folder / "confusion_matrices.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    for i, (name, row) in enumerate(models.items()):
        axis.scatter(row["latency_ms_median"], row["macro_f1"], label=MODEL_LABELS[name], marker="os^DPX"[i])
    axis.set(xlabel="CPU median milliseconds per beat", ylabel="Macro-F1", xscale="log")
    axis.legend(loc="lower right")
    fig.savefig(folder / "f1_vs_latency.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 4), layout="constrained")
    image = axis.imshow([[row["per_class"][c]["recall"] for c in CLASS_NAMES] for row in models.values()],
                        vmin=0, vmax=1, cmap="viridis")
    axis.set(xticks=CLASS_IDS, xticklabels=CLASS_NAMES, yticks=range(len(models)),
             yticklabels=[MODEL_LABELS[name] for name in models], title="Per-class recall")
    fig.colorbar(image, ax=axis)
    fig.savefig(folder / "recall_heatmap.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    for axis, family in zip(axes.ravel(), ("Noise", "Baseline wander", "Amplitude scale", "Time shift"), strict=True):
        for name, row in models.items():
            points = [p for p in row["robustness"]["conditions"] if p["family"] == family]
            axis.plot([p["condition"] for p in points], [p["macro_f1"] for p in points], "o-", label=MODEL_LABELS[name])
        axis.set(title=family, ylabel="Macro-F1")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(folder / "robustness.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(DEEP_IDS), figsize=(8, 4), layout="constrained", squeeze=False)
    for axis, name in zip(axes.ravel(), DEEP_IDS, strict=True):
        curve = models[name]["training_history"]["curve"]
        axis.plot([p["epoch"] for p in curve], [p["val_macro_f1"] for p in curve], "o-", color=CLASS_COLORS["N"])
        axis.set(title=MODEL_LABELS[name], xlabel="Epoch", ylabel="Validation Macro-F1")
    fig.savefig(folder / "learning_curves.png", dpi=140)
    plt.close(fig)

    eda = ARTIFACTS / "eda"
    for name in ("random_forest", "xgboost"):
        importance = read_json(eda / f"importance_{name}.json")
        top = list(importance.items())[:15][::-1]
        fig, axis = plt.subplots(figsize=(8, 5), layout="constrained")
        axis.barh([label for label, _ in top], [value for _, value in top], color=CLASS_COLORS["N"])
        axis.set(xlabel="Model feature importance", title=MODEL_LABELS[name])
        fig.savefig(eda / "figures" / f"importance_{name}.png", dpi=140)
        plt.close(fig)
