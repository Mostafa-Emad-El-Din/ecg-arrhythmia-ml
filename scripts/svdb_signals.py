"""Offline SVDB 1.0.0 beat preparation for the transfer experiment."""

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

from src.ecgml.constants import N_SAMPLES

URL = (
    "https://physionet.org/static/published-projects/svdb/"
    "mit-bih-supraventricular-arrhythmia-database-1.0.0.zip"
)
SHA256 = "ef0cf2aae45234107f5239f31662b64afba2067d707bf52f3a3adbf2de9fd25b"
SYMBOLS = {s: i for i, g in enumerate(("NLRej", "AaJS", "VE", "F", "/fQ")) for s in g}
VARIANTS = {
    "original": {},
    "channel2": dict(ch=1),
    "window": dict(scale="window"),
    "annotation": dict(align="mark"),
    "early": dict(align="early"),
    "polarity": dict(pol=True),
    "short": dict(length=1.0),
    "long": dict(length=1.4),
    "bandpass": dict(filt=True),
    "combined": dict(pol=True, scale="window", filt=True),
    "channel2_combined": dict(ch=1, pol=True, scale="window", filt=True),
}


@dataclass
class Record:
    signal: np.ndarray
    marks: np.ndarray
    keep: np.ndarray
    rows: np.ndarray  # record, sample at 128 Hz, class ID
    intervals: np.ndarray


def unpack(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    archive = directory / "svdb.zip"
    if not archive.exists():
        part = archive.with_suffix(".part")
        urlretrieve(URL, part)
        if hashlib.sha256(part.read_bytes()).hexdigest() != SHA256:
            raise ValueError("Unexpected SVDB download. Check the archive version.")
        part.replace(archive)
    with archive.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected SVDB archive. Expected PhysioNet 1.0.0.")
    stems = {ext: set() for ext in (".hea", ".atr", ".dat")}
    with ZipFile(archive) as z:
        for item in z.namelist():
            p = Path(item)
            if p.suffix in stems and p.stem.isdigit():
                (directory / p.name).write_bytes(z.read(item))
                stems[p.suffix].add(int(p.stem))
    if len(stems[".hea"]) != 78 or not all(ids == stems[".hea"] for ids in stems.values()):
        raise ValueError("Expected 78 complete SVDB recordings.")
    return stems[".hea"]


def split_records(records, seed):
    ids = sorted(set(records))
    if len(ids) != 78:
        raise ValueError("Expected 78 unique recording IDs.")
    random.Random(seed).shuffle(ids)
    return {"train": ids[:46], "validation": ids[46:62], "test": ids[62:]}


def timing(pos):
    """Compute within a single recording before dropping truncated beats."""
    rr = np.diff(pos) / 128.0
    pre = np.r_[np.median(rr), rr]
    post = np.r_[rr, np.median(rr)]
    local = np.lib.stride_tricks.sliding_window_view(np.pad(pre, (9, 0), mode="edge"), 10)
    mean = local.mean(1)
    return np.column_stack([pre, post, mean, pre / np.maximum(mean, 0.01), local.std(1)]).astype("f")


def windows(x, t, length):
    offsets = np.arange(-5, 6)
    p = t + offsets[x[np.clip(t[:, None] + offsets, 0, len(x) - 1)].argmax(1)]
    block = t // 1250
    edges = np.r_[0, np.flatnonzero(np.diff(block)) + 1, len(t)]
    n = np.empty(len(t), int)
    base = np.median(np.diff(p))
    for start, end in zip(edges[:-1], edges[1:]):
        rr = np.median(np.diff(p[start:end])) if end - start >= 3 else base
        n[start:end] = np.clip(round(length * rr), 2, N_SAMPLES)
    return p, n


def record(directory, number):
    import wfdb

    stem = str(directory / str(number))
    sig = wfdb.rdrecord(stem)
    ann = wfdb.rdann(stem, "atr")
    if sig.fs != 128 or sig.n_sig != 2 or not np.isfinite(sig.p_signal).all():
        raise ValueError(f"Unexpected SVDB input in {number}")
    pos = ann.sample[[s in SYMBOLS for s in ann.symbol]]
    y = np.array([SYMBOLS[s] for s in ann.symbol if s in SYMBOLS])
    t = np.rint(pos * 125 / 128).astype(int)
    x = resample_poly(sig.p_signal, 125, 128, axis=0)
    # Freeze eligibility at the original first-channel window across all variants.
    peaks, n = windows(x[:, 0], t, 1.2)
    ix = np.flatnonzero(peaks + n <= len(x))
    rows = np.column_stack([np.full(len(ix), number), pos[ix], y[ix]])
    return Record(x, t, ix, rows, timing(pos)[ix])


def render(obj, ch=0, align="peak", scale="beat", pol=False, length=1.2, filt=False):
    t, ix = obj.marks, obj.keep
    x = obj.signal[:, ch]
    if filt:
        x = sosfiltfilt(butter(3, [0.5, 40], fs=125, btype="band", output="sos"), x)
    if pol:
        around = x[np.clip(t[:, None] + np.arange(-6, 7), 0, len(x) - 1)]
        if np.median(around.max(1) + around.min(1) - 2 * np.median(x)) < 0:
            x = -x
    p, n = windows(x, t, length)
    starts = {"peak": p, "mark": t, "early": p - 3}[align]
    j = np.arange(N_SAMPLES)[None, :]
    raw = starts[ix, None] + j
    mask = (j < n[ix, None]) & (raw >= 0) & (raw < len(x))
    wave = x[raw.clip(0, len(x) - 1)]
    if scale == "beat":
        lo = np.where(mask, wave, np.inf).min(1)
        hi = np.where(mask, wave, -np.inf).max(1)
    else:
        wins = np.pad(x, (0, (-len(x)) % 1250), mode="edge").reshape(-1, 1250)
        lo = wins.min(1)[t[ix] // 1250]
        hi = wins.max(1)[t[ix] // 1250]
    return np.where(mask, ((wave - lo[:, None]) / np.maximum(1e-9, hi - lo)[:, None]).clip(0, 1), 0).astype(
        "f"
    )


def prepare(directory, ids):
    objs = [record(directory, r) for r in sorted(ids)]
    return objs, np.vstack([v.rows for v in objs]), np.vstack([v.intervals for v in objs])


def render_all(objs, params):
    return np.vstack([render(o, **params) for o in objs])
