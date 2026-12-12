"""Synthetic checks that do not download recordings or need the optional WFDB package."""

import numpy as np
import pytest

from scripts.svdb_signals import Record, VARIANTS, render, split_records, timing, unpack
from scripts.svdb_transfer import augment, score, select, with_rr
from scripts.svdb_verify import nsv_percent


def test_record_split_is_reproducible_and_disjoint():
    ids = list(range(78))
    split = split_records(ids, 42)
    assert split == split_records(reversed(ids), 42)
    assert [len(v) for v in split.values()] == [46, 16, 16]
    assert sorted(sum(split.values(), [])) == ids
    with pytest.raises(ValueError):
        split_records(ids[:-1] + [1], 42)


def test_invalid_cached_archive_rejected(tmp_path):
    (tmp_path / "svdb.zip").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="archive"):
        unpack(tmp_path)


def test_intervals_in_seconds_and_missing_kaggle_history():
    t = timing(np.array([0, 128, 192, 320]))
    np.testing.assert_allclose(t[:, 0], [1, 1, 0.5, 1])
    np.testing.assert_allclose(t[:, 1], [1, 0.5, 1, 1])
    assert t[2, 2] == pytest.approx(0.95)
    assert t[2, 3] == pytest.approx(0.5 / 0.95)
    features = np.ones((4, 2))
    assert np.isnan(with_rr(features, None)[:, 2:]).all()
    np.testing.assert_array_equal(with_rr(features, t)[:, 2:], t)


def test_same_beats_and_padding_for_all_variants():
    marks = np.array([10, 110, 210, 310])
    signal = np.zeros((435, 2))
    signal[marks] = [1, -1]
    signal[marks + 5] = [0.5, -0.5]
    obj = Record(signal, marks, np.array([0, 3]), np.zeros((2, 3)), timing(marks)[[0, 3]])
    for variant in VARIANTS.values():
        waves = render(obj, **variant)
        assert waves.shape == (2, 187)
        assert (waves >= 0).all() and (waves <= 1).all()
        assert (waves[:, 150:] == 0).all()
    assert render(obj)[0, 0] == 1
    assert render(obj, length=1.4)[1, 125:].sum() == 0


def test_augmentation_is_seeded_and_keeps_zero_padding():
    waves = np.zeros((2, 187), dtype=np.float32)
    waves[0, :50] = 0.6
    a = augment(waves, np.random.default_rng(42))
    np.testing.assert_array_equal(a, augment(waves, np.random.default_rng(42)))
    assert (a[0, 53:] == 0).all() and (a[1] == 0).all()


def test_bootstrap_uses_pooled_nsv_and_keeps_rare_class_errors():
    truth = np.array([0, 0, 1, 2, 3, 4])
    preds = np.array([0, 1, 1, 2, 0, 2])
    stats = score(truth, preds)
    assert nsv_percent(np.array([stats["confusion"]]))[0] == pytest.approx(stats["nsv"] * 100)
    assert stats["macro_f1"] == pytest.approx(stats["nsv"] * 0.6)
    assert select({"bad": stats, "good": score(truth, truth)}) == "good"
