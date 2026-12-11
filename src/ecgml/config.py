"""Load project settings and resolve paths independently of the launch directory."""

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS = ROOT / "artifacts"
SHIPPED = ROOT / "data" / "shipped"
RAW = ROOT / "data" / "raw"
DEFAULT = ROOT / "configs" / "default.yaml"


def load_config(path: str | Path = DEFAULT) -> dict:
    settings = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if settings["features"]["mode"] not in {"raw", "engineered", "both"}:
        raise ValueError("features.mode must be raw, engineered or both.")
    if not 0 < settings["validation_fraction"] < 0.5:
        raise ValueError("validation_fraction must be between 0 and 0.5.")
    if min(settings["deep"]["epochs"], settings["deep"]["batch_size"], settings["runtime"]["threads"]) < 1:
        raise ValueError("Epoch, batch and thread counts must be positive.")
    return settings
