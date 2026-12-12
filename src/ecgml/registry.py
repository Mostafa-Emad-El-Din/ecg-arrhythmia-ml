"""Read the base registry and isolate user models by Streamlit session."""

import re
from pathlib import Path

from .config import ARTIFACTS
from .constants import MODEL_IDS
from .utils import read_json

USER_ID = re.compile(r"user-[0-9a-f]{32}")


class Registry:
    def __init__(self, artifacts: Path = ARTIFACTS, user_root: Path | None = None):
        self.artifacts = artifacts
        self.user_root = user_root
        self.active = None

    def _index(self) -> dict:
        file = self.artifacts / "registry.json"
        return read_json(file) if file.is_file() else {"models": {}, "recommended": None}

    @property
    def recommended(self) -> str | None:
        return self._index()["recommended"]

    def path(self, model_id: str) -> Path:
        index = self._index()
        shipped = {**index["models"], **index.get("presets", {})}
        if model_id in shipped:
            return self.artifacts / shipped[model_id]
        if self.user_root is not None and USER_ID.fullmatch(model_id):
            result = self.user_root / model_id
            if (result / "meta.json").is_file():
                return result
        raise KeyError(f"Unknown model ID {model_id}.")

    def list_models(self) -> list[dict]:
        index = self._index()
        rows = [self.get(model_id) for model_id in (*index["models"], *index.get("presets", {}))]
        if self.user_root is not None and self.user_root.is_dir():
            rows.extend(self.get(p.name) for p in sorted(self.user_root.iterdir())
                        if USER_ID.fullmatch(p.name) and (p / "meta.json").is_file())
        return [row for row in rows if row["name"] in MODEL_IDS]

    def get(self, model_id: str) -> dict:
        return read_json(self.path(model_id) / "meta.json")

    def load_predictor(self, model_id: str):
        from .inference import Predictor

        return Predictor.load(model_id, self)

    def register(self, bundle_dir: Path) -> dict:
        row = read_json(bundle_dir / "meta.json")
        model_id = row["model_id"]
        if (self.user_root is None or bundle_dir.resolve().parent != self.user_root.resolve()
                or not USER_ID.fullmatch(model_id) or model_id != bundle_dir.name
                or row["name"] not in MODEL_IDS or row["source"] != "user"):
            raise ValueError("Invalid session model bundle.")
        return row

    def set_active(self, model_id: str) -> None:
        self.path(model_id)
        self.active = model_id


def list_models() -> list[dict]:
    return Registry().list_models()


def get(model_id: str) -> dict:
    return Registry().get(model_id)


def load_predictor(model_id: str):
    return Registry().load_predictor(model_id)
