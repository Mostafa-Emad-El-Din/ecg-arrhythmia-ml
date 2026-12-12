"""Score the five frozen Streamlit presets on the official MIT-BIH test CSV."""

import numpy as np
import torch

from src.ecgml.config import ARTIFACTS, RAW, load_config
from src.ecgml.constants import WEB_IDS
from src.ecgml.data import TEST_FILE, load_mitbih
from src.ecgml.inference import Predictor
from src.ecgml.metrics import classification_metrics
from src.ecgml.utils import write_json


def main():
    torch.set_num_threads(load_config()["runtime"]["threads"])
    x, y = load_mitbih(RAW / TEST_FILE)
    models = {}
    for model_id in WEB_IDS:
        prediction = Predictor.load(model_id).predict(x)
        metrics = classification_metrics(y, prediction.probs)
        matrix = np.asarray(metrics["confusion"])
        metrics["s_fp"] = int(matrix[:, 1].sum() - matrix[1, 1])
        models[model_id] = metrics
        print(model_id, f"Macro-F1 {metrics['macro_f1']:.2%}", flush=True)
    write_json(ARTIFACTS / "reports/web.json", {
        "dataset": "MIT-BIH", "test_size": len(y), "models": models,
    })


if __name__ == "__main__":
    main()
