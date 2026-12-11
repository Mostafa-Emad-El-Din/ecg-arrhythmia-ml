"""Precompute interactive and static exploratory views."""

from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from .features import ENGINEERED_NAMES, extract_features

from .config import ARTIFACTS, RAW, load_config
from .constants import CLASS_COLORS, CLASS_NAMES
from .data import TEST_FILE, counts, duplicate_summary, load_mitbih, load_training, subset
from .utils import write_json


def generate_eda() -> None:
    from scipy.signal import savgol_filter

    config = load_config()
    seed = config["seed"]
    rng = np.random.default_rng(seed)
    train, y = load_training()
    test, test_y = load_mitbih(RAW / TEST_FILE)
    target = ARTIFACTS / "eda"
    by_class = {}
    features = extract_features(train)
    selected_features = [0, 1, 4, 10, 11, 12, 25, 30, 35, 40, 45]
    for i, label in enumerate(CLASS_NAMES):
        x = train[y == i]
        length = np.max(np.where(x != 0, np.arange(1, x.shape[1] + 1), 0), axis=1)
        sample = rng.choice(len(x), size=8, replace=False)
        by_class[label] = {
            "mean": x.mean(axis=0).tolist(),
            "std": x.std(axis=0).tolist(),
            "examples": x[sample].tolist(),
            "peak_hist": np.bincount(x.argmax(axis=1), minlength=x.shape[1]).tolist(),
            "length_hist": np.bincount(length, minlength=x.shape[1] + 1).tolist(),
            "flat_fraction": float((np.ptp(x, axis=1) == 0).mean()),
            "feature_quantiles": {
                ENGINEERED_NAMES[j]: np.percentile(features[y == i, j], [5, 25, 50, 75, 95]).tolist()
                for j in selected_features
            },
        }
    with np.errstate(divide="ignore", invalid="ignore"):
        correlation = np.nan_to_num(np.corrcoef(features[:, selected_features].T))
        full_correlation = np.nan_to_num(np.corrcoef(features.T))
    inputs, labels = subset(train, y, 5000, seed)
    with threadpool_limits(limits=config["runtime"]["threads"]):
        standardized = StandardScaler().fit_transform(inputs)
        pca = PCA(n_components=32, random_state=seed).fit_transform(standardized)
        tsne = TSNE(n_components=2, init="pca", perplexity=30, max_iter=500,
                    n_jobs=config["runtime"]["threads"], random_state=seed).fit_transform(pca)
    example = by_class["N"]["examples"][0]
    distribution = {"train": counts(y), "test": counts(test_y)}
    write_json(target / "class_counts.json", distribution)
    write_json(target / "signals.json", {
        "classes": by_class, "distribution": distribution,
        "quality": {**duplicate_summary(train, test), "train_min": float(train.min()), "train_max": float(train.max()),
                    "test_min": float(test.min()), "test_max": float(test.max())},
        "features": {"names": [ENGINEERED_NAMES[j] for j in selected_features], "correlation": correlation.tolist(),
                     "full_names": list(ENGINEERED_NAMES), "full_correlation": full_correlation.tolist()},
        "preprocess": {"before": example, "after": savgol_filter(example, 7, 3).tolist()},
    })
    write_json(target / "embedding.json", {"PCA": pca[:, :2].round(5).tolist(), "t-SNE": tsne.round(5).tolist(),
                                          "labels": labels.tolist()})
    save_figures(target / "figures", distribution, by_class, correlation, pca, tsne, labels)


def save_figures(target: Path, distribution: dict, data: dict, correlation: np.ndarray,
                 pca: np.ndarray, tsne: np.ndarray, labels: np.ndarray) -> None:
    import matplotlib.pyplot as plt

    target.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(layout="constrained")
    positions = np.arange(5)
    for offset, (split, values) in zip((-.18, .18), distribution.items(), strict=True):
        axis.bar(positions + offset, list(values.values()), .35, label=split)
    axis.set_xticks(positions, CLASS_NAMES)
    axis.set(yscale="log", ylabel="Beats", xlabel="AAMI class", title="Class distribution")
    axis.legend()
    fig.savefig(target / "class_distribution.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(layout="constrained")
    for label, row in data.items():
        mean, std = np.asarray(row["mean"]), np.asarray(row["std"])
        axis.plot(mean, label=label, color=CLASS_COLORS[label])
        axis.fill_between(np.arange(len(mean)), mean - std, mean + std, color=CLASS_COLORS[label], alpha=.11)
    axis.set(xlabel="Sample at 125 Hz", ylabel="Scaled amplitude", title="Mean waveform ± standard deviation")
    axis.legend()
    fig.savefig(target / "mean_waveforms.png", dpi=140)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(8, 7), layout="constrained")
    image = axis.imshow(correlation, vmin=-1, vmax=1, cmap="coolwarm")
    names = list(data["N"]["feature_quantiles"])
    axis.set_xticks(range(len(names)), names, rotation=45, ha="right")
    axis.set_yticks(range(len(names)), names)
    fig.colorbar(image, ax=axis)
    fig.savefig(target / "feature_correlation.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for axis, coordinates, title in zip(axes, (pca, tsne), ("PCA", "t-SNE"), strict=True):
        for i, label in enumerate(CLASS_NAMES):
            pts = coordinates[labels == i]
            axis.scatter(pts[:, 0], pts[:, 1], s=4, alpha=.42, label=label, color=CLASS_COLORS[label])
        axis.set_title(title)
    axes[1].legend()
    fig.savefig(target / "embeddings.png", dpi=140)
    plt.close(fig)
