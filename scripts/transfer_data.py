"""Prepare fixed, recording-disjoint transfer partitions and independent INCART lead II."""

from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
from scripts.svdb_signals import SYMBOLS, Record, windows, render, split_records, unpack
from scripts.svdb_precision import partition, contextual
from src.ecgml.config import RAW, ROOT, load_config
from src.ecgml.data import load_training, training_partitions, load_mitbih
from src.ecgml.inference import Predictor

OUT = ROOT / ".local/all"


def store(name, waves, rr, labels, ids, original=None):
    folder = OUT / name
    folder.mkdir(parents=True, exist_ok=True)
    pp = Predictor.load("xgboost").model.preprocessor
    for k, x in dict(waves=waves, rr=rr, y=labels, ids=ids, original=original).items():
        if x is not None:
            np.save(folder / k, x)
    np.save(folder / "features", pp.transform(waves))
    print(name, waves.shape, flush=True)


def prepare_source():
    config = load_config()
    seed = config["seed"]
    groups = split_records(unpack(RAW / "svdb"), seed)
    for split in ("train", "validation", "test"):
        rows, w, rr, c = partition(groups[split], lambda x: x, {"length": 1.4}, seed, split == "train")
        t = np.column_stack([rr, c])
        y = rows[:, 2]
        ids = rows[:, :2]
        if split == "train":
            (x, _, labels, _), _ = training_partitions(*load_training(), config)
            w = np.vstack([x, w])
            y = np.r_[labels, y]
            ids = np.vstack([np.full((len(labels), 2), -1), ids])
            t = np.vstack([np.full((len(labels), 26), np.nan, dtype="f"), t])
        store(split, w, t, y, ids)
    x, y = load_mitbih(RAW / "mitbih_test.csv")
    store("mit", x, np.full((len(y), 26), np.nan, dtype="f"), y, None)


def prepare_incart():
    import hashlib
    import zipfile
    from urllib.request import urlretrieve
    import wfdb

    path = RAW / "incart.zip"
    if not path.exists():
        urlretrieve(
            "https://physionet.org/static/published-projects/incartdb/st-petersburg-incart-12-lead-arrhythmia-database-1.0.0.zip",
            path,
        )
    with path.open("rb") as f:
        if (
            hashlib.file_digest(f, "sha256").hexdigest()
            != "7be630362db0d593d26cb2b18a1c765078ba5281b956758ae6d78cb8c8c89a05"
        ):
            raise ValueError("Unexpected INCART archive")
    directory = RAW / "incart"
    directory.mkdir(exist_ok=True)
    with zipfile.ZipFile(path) as z:
        for item in z.namelist():
            f = Path(item)
            if f.suffix in (".hea", ".atr", ".dat") and f.stem.startswith("I") and f.stem[1:].isdigit():
                (directory / f.name).write_bytes(z.read(item))
    waves, original, labels, ids, times = [], [], [], [], []
    for num in range(1, 76):
        stem = str(directory / f"I{num:02d}")
        sig = wfdb.rdrecord(stem, channel_names=["II"])
        ann = wfdb.rdann(stem, "atr")
        if sig.fs != 257 or sig.sig_name != ["II"] or not np.isfinite(sig.p_signal).all():
            raise ValueError(stem)
        pos = ann.sample[[s in SYMBOLS for s in ann.symbol]]
        y = np.array([SYMBOLS[s] for s in ann.symbol if s in SYMBOLS])
        x = resample_poly(sig.p_signal, 125, 257, axis=0)
        t = np.rint(pos * 125 / 257).astype(int)
        p, n = windows(x[:, 0], t, 1.2)
        ix = np.flatnonzero(p + n <= len(x))
        # Preserve the original RR implementation's seconds convention.
        from scripts.svdb_signals import timing

        rr = timing(pos.astype(float) * (128 / 257))[ix]
        rec = Record(x, t, ix, None, rr)
        waves.append(render(rec, length=1.4))
        original.append(render(rec, length=1.2))
        times.append(np.column_stack([rr, contextual(rr)]))
        labels.append(y[ix])
        ids.append(np.column_stack([np.full(len(ix), num), pos[ix]]))
    store(
        "incart",
        np.vstack(waves),
        np.vstack(times),
        np.concatenate(labels),
        np.vstack(ids),
        np.vstack(original),
    )


if __name__ == "__main__":
    prepare_source()
    prepare_incart()
