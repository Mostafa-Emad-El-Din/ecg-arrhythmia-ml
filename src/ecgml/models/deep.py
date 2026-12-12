"""CPU-portable MLP and 1D-CNN training for the Streamlit bundles."""

from copy import deepcopy
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from src.models_deep import DEEP_MODELS

from ..constants import CLASS_IDS, DEEP_IDS
from ..imbalance import weights
from ..preprocessing import BeatPreprocessor
from ..utils import read_json, write_json
from .base import BaseECGModel


class DeepModel(BaseECGModel):
    family = "deep"

    def __init__(self, name: str, settings: dict):
        self.name = name
        self.settings = settings
        self.options = settings["deep"].copy()
        self.preprocessor = BeatPreprocessor("raw", scale=name == "mlp", **settings["preprocessing"])
        self.network = DEEP_MODELS[DEEP_IDS[name]](**self.options.get("architecture", {}))
        self.warm_start = False

    def fit(self, X_train, y_train, X_val=None, y_val=None, class_weight=None, callbacks=None) -> dict:
        seed = self.settings["seed"]
        generator = torch.Generator().manual_seed(seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        network = self.network.to(device)
        preprocess = self.preprocessor.transform if self.warm_start else self.preprocessor.fit_transform
        training = TensorDataset(torch.from_numpy(preprocess(X_train)[:, None, :]), torch.from_numpy(y_train))
        if X_val is None:
            X_val, y_val = X_train, y_train
        validation = TensorDataset(torch.from_numpy(self.preprocessor.transform(X_val)[:, None, :]),
                                   torch.from_numpy(y_val))
        options = self.options
        batch = min(max(2, options["batch_size"]), len(training))
        weighted = weights(y_train, options.get("weight_exponent", 1))
        sampler = None
        if options["weighted_sampler"] and class_weight is not False:
            sampler = WeightedRandomSampler(weighted[y_train], len(y_train), replacement=True, generator=generator)
        batches = DataLoader(training, batch_size=batch, shuffle=sampler is None, sampler=sampler,
                             generator=generator, drop_last=len(training) % batch == 1)
        val_batches = DataLoader(validation, batch_size=512)
        coefficients = torch.as_tensor(weighted, device=device) if class_weight is not False else None
        optimizer = torch.optim.Adam(network.parameters(), lr=options["learning_rate"],
                                     weight_decay=options["weight_decay"])
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=2)
        best, stalled, checkpoint = -1.0, 0, None
        curve = []
        for epoch in range(1, options["epochs"] + 1):
            network.train()
            total = 0.0
            for signals, labels in batches:
                signals, labels = signals.to(device), labels.to(device)
                if options["augment"]:
                    signals = signals * (1 + .025 * torch.randn_like(signals[:, :, :1]))
                    signals = signals + .012 * torch.randn_like(signals)
                    shift = int(torch.randint(-3, 4, (1,), generator=generator))
                    signals = shift_signals(signals, shift)
                optimizer.zero_grad(set_to_none=True)
                logits = network(signals)
                losses = nn.functional.cross_entropy(logits, labels, reduction="none")
                if options["focal_gamma"]:
                    losses = losses * (1 - torch.exp(-losses)) ** options["focal_gamma"]
                if coefficients is not None:
                    losses = losses * coefficients[labels]
                loss = losses.mean()
                loss.backward()
                nn.utils.clip_grad_norm_(network.parameters(), 1.0)
                optimizer.step()
                total += loss.item() * len(labels)
            network.eval()
            val_total, labels_out = 0.0, []
            with torch.inference_mode():
                for signals, labels in val_batches:
                    logits = network(signals.to(device))
                    val_total += nn.functional.cross_entropy(logits, labels.to(device), reduction="sum").item()
                    labels_out.append(logits.argmax(1).cpu())
            score = float(f1_score(y_val, torch.cat(labels_out).numpy(), labels=CLASS_IDS,
                                   average="macro", zero_division=0))
            train_loss, val_loss = total / len(training), val_total / len(validation)
            curve.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss, "val_macro_f1": score})
            scheduler.step(score)
            if callbacks:
                callbacks(epoch, train_loss, val_loss, score)
            if score > best:
                best, stalled = score, 0
                checkpoint = deepcopy(network.state_dict())
            else:
                stalled += 1
                if stalled >= options["patience"]:
                    break
        network.load_state_dict(checkpoint)
        self.network = network.cpu().eval()
        return {"curve": curve, "validation_macro_f1": best, "device": str(device)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        result = np.empty((len(X), 5), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(X), 256):
                stop = min(start + 256, len(X))
                tensor = torch.from_numpy(self.preprocessor.transform(X[start:stop])[:, None, :])
                result[start:stop] = self.network(tensor).softmax(-1).numpy()
        return self.adjust_scores(result)

    def param_count(self) -> int:
        return sum(p.numel() for p in self.network.parameters())

    def save(self, directory: Path) -> None:
        torch.save(self.network.state_dict(), directory / "model.pt")
        joblib.dump(self.preprocessor, directory / "preprocessor.joblib", compress=3)
        write_json(directory / "arch.json", {"name": self.name, "settings": self.settings, "options": self.options})

    @classmethod
    def load(cls, directory: Path):
        state = read_json(directory / "arch.json")
        result = cls(state["name"], state["settings"])
        result.options = state["options"]
        result.network.load_state_dict(torch.load(directory / "model.pt", map_location="cpu", weights_only=True))
        result.network.eval()
        result.preprocessor = joblib.load(directory / "preprocessor.joblib")
        return result


def shift_signals(signals: torch.Tensor, shift: int) -> torch.Tensor:
    if shift > 0:
        return nn.functional.pad(signals[..., :-shift], (shift, 0))
    if shift < 0:
        return nn.functional.pad(signals[..., -shift:], (0, -shift))
    return signals
