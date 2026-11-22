import json
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

from .config import CLASSES, LENGTH, PUBLIC, REPORTS, SAMPLE_RATE, SEED
from .data_loader import load_mitbih, export_samples
from .preprocessing import FEATURE_NAMES, denoise_ecg_wavelet, extract_ecg_features
from .train import stratified_subset, training_splits

COLORS = ("#53dcb9", "#a7a1ff", "#fd9d76", "#f5ce76", "#72b5ff")


def chart(rows=1, columns=1, size=(8, 4)):
    plt.rcParams.update({
        "figure.facecolor": "#111621", "axes.facecolor": "#111621", "axes.edgecolor": "#344055",
        "axes.labelcolor": "#d0dbeb", "axes.titlecolor": "#eff4fb", "text.color": "#eff4fb",
        "xtick.color": "#a5b3c7", "ytick.color": "#a5b3c7", "grid.color": "#283143",
    })
    return plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False)


def save(fig, name):
    local = REPORTS / "figures"
    public = PUBLIC / "reports" / "figures"
    for folder in (local, public):
        folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(local / f"{name}.png", dpi=300)
    plt.close(fig)
    shutil.copy2(local / f"{name}.png", public / f"{name}.png")


def save_json(name, value):
    for folder in (REPORTS, PUBLIC / "reports"):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def generate():
    train, test = load_mitbih()
    x, y = train
    _, reserved = training_splits()
    export_samples(reserved, test)
    train_counts, test_counts = (np.bincount(labels, minlength=5) for _, labels in (train, test))
    summary = {"train": train_counts.tolist(), "test": test_counts.tolist(), "sampleRate": SAMPLE_RATE, "samplesPerBeat": LENGTH}
    save_json("dataset", summary)

    fig, axes = chart(1, 2, (10, 3.6))
    positions = np.arange(5)
    for axis, log in zip(axes[0], (False, True)):
        axis.bar(positions - 0.18, train_counts, 0.36, color=COLORS[0], label="Train")
        axis.bar(positions + 0.18, test_counts, 0.36, color=COLORS[1], label="Test")
        axis.set_xticks(positions, CLASSES)
        axis.set_title("Log scale" if log else "Beat count")
        if log:
            axis.set_yscale("log")
        axis.legend(facecolor="#1b2331", edgecolor="#344055")
    save(fig, "01_class_distribution")

    time = np.arange(LENGTH) * 1000 / SAMPLE_RATE
    fig, axes = chart(1, 5, (12, 3))
    for index, axis in enumerate(axes[0]):
        beats = x[y == index]
        mean, std = beats.mean(0), beats.std(0)
        axis.fill_between(time, mean - std, mean + std, color=COLORS[index], alpha=0.25)
        axis.plot(time, mean, color=COLORS[index], lw=1.4)
        axis.set_title(CLASSES[index])
        axis.set_xlabel("Time (ms)")
    axes[0, 0].set_ylabel("Normalized amplitude")
    save(fig, "02_mean_waveforms_by_class")

    selected, labels = stratified_subset(x, y, 5000)
    features = extract_ecg_features(selected)
    ranking = [i for i in np.argsort(features.std(0))[::-1] if features[:, i].std() > 1e-7][:15]
    fig, axes = chart(size=(8, 6))
    axis = axes[0, 0]
    ticks = [FEATURE_NAMES[i] for i in ranking]
    heatmap = axis.imshow(np.corrcoef(features[:, ranking], rowvar=False), vmin=-1, vmax=1, cmap="coolwarm")
    axis.set_xticks(range(len(ticks)), ticks, rotation=55, ha="right")
    axis.set_yticks(range(len(ticks)), ticks)
    fig.colorbar(heatmap, ax=axis, shrink=0.8)
    save(fig, "03_feature_correlation_heatmap")

    standard = StandardScaler().fit_transform(features)
    pca = PCA(n_components=2, random_state=SEED).fit_transform(standard)
    tsne = TSNE(n_components=2, random_state=SEED, perplexity=35, n_jobs=4).fit_transform(standard)
    fig, axes = chart(1, 2, (10, 4))
    for axis, coords, name in zip(axes[0], (pca, tsne), ("PCA", "t-SNE")):
        for i, color in enumerate(COLORS):
            axis.scatter(*coords[labels == i].T, s=6, alpha=0.52, color=color, label=CLASSES[i])
        axis.set_title(name)
    axes[0, -1].legend(facecolor="#1b2331", edgecolor="#344055", markerscale=2)
    save(fig, "04_pca_tsne_embeddings")

    noise = np.random.default_rng(SEED).normal(0, 0.04, (1, LENGTH)).astype(np.float32)
    fig, axes = chart(size=(10, 3.6))
    axes[0, 0].plot(time, selected[0] + noise[0], color="#9eabc0", label="Noisy beat", lw=1)
    axes[0, 0].plot(time, denoise_ecg_wavelet(selected[:1] + noise)[0], color=COLORS[0], label="db4 denoised", lw=1.6)
    axes[0, 0].legend(facecolor="#1b2331", edgecolor="#344055")
    axes[0, 0].set_xlabel("Time (ms)")
    save(fig, "05_denoising_comparison")
    print("Exported dataset summary, five plots, and sample CSVs.", flush=True)


if __name__ == "__main__":
    generate()
