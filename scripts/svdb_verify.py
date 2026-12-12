"""Verify prediction rows and estimate paired uncertainty by recording."""

import argparse
import csv
from pathlib import Path

import numpy as np

from scripts.svdb_signals import split_records
from src.ecgml.config import load_config
from src.ecgml.utils import read_json


def nsv_percent(confusion):
    tp = confusion.diagonal(axis1=1, axis2=2)
    den = confusion.sum(2) + confusion.sum(1)
    return (2 * tp[:, :3] / np.maximum(den[:, :3], 1)).mean(1) * 100


def verify(out, seed):
    f = out / "test_predictions.csv"
    a = np.loadtxt(f, dtype=int, delimiter=",", skiprows=1)
    with f.open() as handle:
        keys = next(csv.reader(handle))[3:]
    results = read_json(out / "external_test.json")
    recs, rev = np.unique(a[:, 0], return_inverse=True)
    splits = read_json(out / "split.json")
    if a.shape != (38820, 31) or len(keys) != 28 or set(keys) != set(results):
        raise ValueError("Incomplete predictions")
    expected = split_records(set().union(*splits.values()), seed)
    if splits != expected or set(recs) != set(expected["test"]):
        raise ValueError("Unexpected recording split")
    if len(np.unique(a[:, :2], axis=0)) != len(a) or np.any((a[:, 2:] < 0) | (a[:, 2:] > 4)):
        raise ValueError("Duplicate beat or invalid label")
    sample = np.random.default_rng(seed).integers(0, len(recs), (4000, len(recs)))
    bs = {}
    with (out / "per_record.csv").open("w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(
            ["model", "record", "test beats", "S total", "S found", "S false positives", "V total", "V found"]
        )
        for i, k in enumerate(keys, 3):
            c = np.bincount(rev * 25 + a[:, 2] * 5 + a[:, i], minlength=len(recs) * 25).reshape(-1, 5, 5)
            np.testing.assert_array_equal(c.sum(0), results[k]["confusion"])
            np.testing.assert_allclose(nsv_percent(c.sum(0, keepdims=True))[0], results[k]["nsv"] * 100)
            for rec, r in zip(recs, c, strict=True):
                w.writerow(
                    [k, rec, r.sum(), r[1].sum(), r[1, 1], r[:, 1].sum() - r[1, 1], r[2].sum(), r[2, 2]]
                )
            bs[k] = nsv_percent(c[sample].sum(1))
    pairs = [("original", k) for k in keys if k != "original" and not k.startswith(("before_", "after_"))]
    pairs.extend([("mixed", "mixed_augmented"), ("mixed", "mixed_RR"), ("SVDB_only", "SVDB_only_RR")])
    with (out / "paired_intervals.csv").open("w", newline="") as handle:
        w = csv.writer(handle, lineterminator="\n")
        w.writerow(["reference", "candidate", "NSV F1 difference pp", "lower 95% pp", "upper 95% pp"])
        for b, k in pairs:
            delta = 100 * (results[k]["nsv"] - results[b]["nsv"])
            w.writerow([b, k] + [round(v, 3) for v in (delta, *np.percentile(bs[k] - bs[b], [2.5, 97.5]))])
    print(f"Verified {len(keys)} predictions per beat on {len(recs)} recordings ({len(a):,} beats).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    verify(parser.parse_args().output, load_config()["seed"])
