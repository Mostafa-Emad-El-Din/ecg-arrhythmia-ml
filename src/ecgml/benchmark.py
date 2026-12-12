"""Build the stable dashboard report and identify the recommended model."""

from .config import ARTIFACTS
from .constants import CLASS_NAMES, MODEL_IDS
from .utils import read_json, timestamp, write_json


def aggregate(test_size: int, subset_protocol: dict) -> dict:
    reports = ARTIFACTS / "reports"
    models = {name: read_json(reports / "per_model" / f"{name}.json") for name in MODEL_IDS}
    best = max(models, key=lambda name: (models[name]["macro_f1"], sum(
        models[name]["per_class"][label]["recall"] for label in ("S", "V")
    )))
    benchmark = {
        "generated_at": timestamp(), "test_size": test_size, "class_names": list(CLASS_NAMES),
        "recommended_model": best, "models": models, "protocol": subset_protocol,
    }
    write_json(reports / "benchmark.json", benchmark)
    registry = ARTIFACTS / "registry.json"
    index = read_json(registry) if registry.is_file() else {}
    index.update(recommended=best, models={name: f"models/{name}" for name in MODEL_IDS})
    write_json(registry, index)
    return benchmark
