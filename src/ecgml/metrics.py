"""Five-class scores shared by reports, upload analysis, and adaptation."""

import numpy as np
from sklearn.metrics import (
    accuracy_score, average_precision_score, cohen_kappa_score, confusion_matrix, matthews_corrcoef,
    precision_recall_curve, precision_recall_fscore_support,
)

from .constants import CLASS_IDS, CLASS_NAMES


def classification_metrics(y: np.ndarray, scores: np.ndarray) -> dict:
    pred = scores.argmax(1)
    c = confusion_matrix(y, pred, labels=CLASS_IDS)
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=CLASS_IDS, zero_division=0)
    fp = c.sum(0) - c.diagonal()
    negatives = len(y) - support
    specificity = np.divide(negatives - fp, negatives, out=np.zeros(5), where=negatives != 0)
    per_class = {
        name: {"precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
               "specificity": float(specificity[i]), "support": int(support[i])}
        for i, name in enumerate(CLASS_NAMES)
    }
    balanced = recall[support > 0].mean()
    kappa = cohen_kappa_score(y, pred, labels=CLASS_IDS) if len(np.union1d(y, pred)) > 1 else 0.0
    return {
        "accuracy": float(accuracy_score(y, pred)), "balanced_accuracy": float(balanced),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
        "kappa": float(kappa), "mcc": float(matthews_corrcoef(y, pred)),
        "per_class": per_class, "confusion": c.tolist(),
        "confusion_normalized": (c / np.maximum(c.sum(1, keepdims=True), 1)).tolist(),
    }


def precision_recall(y: np.ndarray, scores: np.ndarray) -> tuple[dict, dict]:
    ap, curves = {}, {}
    for i, name in enumerate(CLASS_NAMES):
        positive = y == i
        if not positive.any():
            ap[name], curves[name] = 0.0, {"recall": [], "precision": []}
            continue
        ap[name] = float(average_precision_score(positive, scores[:, i]))
        precision, recall, _ = precision_recall_curve(positive, scores[:, i])
        indices = np.linspace(0, len(precision) - 1, min(len(precision), 200), dtype=int)
        curves[name] = {"recall": recall[indices].tolist(), "precision": precision[indices].tolist()}
    ap["macro"] = float(np.mean(list(ap.values())))
    return ap, curves


def bootstrap(y: np.ndarray, pred: np.ndarray, trials: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    codes = 5 * y + pred
    samples = np.empty((trials, 3))
    for i in range(trials):
        c = np.bincount(codes[rng.integers(len(y), size=len(y))], minlength=25).reshape(5, 5)
        correct = c.diagonal()
        f1 = 2 * correct / np.maximum(c.sum(0) + c.sum(1), 1)
        recall = correct / np.maximum(c.sum(1), 1)
        samples[i] = (f1.mean(), recall[1], recall[2])
    return dict(zip(("macro_f1", "s_recall", "v_recall"),
                    np.percentile(samples, (2.5, 97.5), axis=0).T.tolist(), strict=True))
