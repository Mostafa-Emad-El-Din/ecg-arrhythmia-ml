"""Check that a clean checkout can serve the app without the source CSVs."""

from src.ecgml.config import ARTIFACTS, SHIPPED
from src.ecgml.constants import MODEL_IDS, WEB_IDS
from src.ecgml.image import EXAMPLE_DURATION, EXAMPLE_IMAGE, read_image_beat
from src.ecgml.inference import Predictor, read_beats_csv
from src.ecgml.registry import Registry
from src.ecgml.retrain import load_subset

import numpy as np
import torch


def main() -> None:
    torch.set_num_threads(2)
    registry = Registry()
    models = registry.list_models()
    if {row["model_id"] for row in models if row["source"] == "base"} != set(MODEL_IDS):
        raise SystemExit("The base registry must contain all configured model bundles.")
    if not set(WEB_IDS).issubset({row["model_id"] for row in models if row["source"] == "preset"}):
        raise SystemExit("Missing a web preset.")
    samples = read_beats_csv(SHIPPED / "sample_beats_labeled.csv")
    read_beats_csv(SHIPPED / "sample_beats_unlabeled.csv")
    read_beats_csv(SHIPPED / "sample_retrain.csv")
    example = read_image_beat(EXAMPLE_IMAGE.read_bytes(), EXAMPLE_DURATION)
    probe = np.vstack((samples.X[:5], example.samples))
    for split in ("base", "test"):
        load_subset(SHIPPED / f"{split}_subset.npz")
    for row in models:
        predictor = Predictor.load(row["model_id"], registry)
        scores = predictor.predict(probe).probs
        np.testing.assert_allclose(scores.sum(axis=1), 1.0, atol=1e-5)
    for filename in ("reports/web.json", "eda/signals.json", "eda/embedding.json", "reports/benchmark.json",
                     "reports/feature_ablation.json", "reports/imbalance_ablation.json", "reports/retrain_demo.json"):
        if not (ARTIFACTS / filename).is_file():
            raise SystemExit(f"Missing {filename}.")
    files = [file for file in (ARTIFACTS / "models").rglob("*") if file.is_file()]
    if max(file.stat().st_size for file in files) >= 50_000_000:
        raise SystemExit("A model file exceeds 50 MB.")
    total = sum(file.stat().st_size for file in files)
    if total >= 150_000_000:
        raise SystemExit("Model bundles exceed 150 MB.")
    print(f"All {len(models)} shipped bundles are valid ({total / 1_000_000:.1f} MB total).")


if __name__ == "__main__":
    main()
