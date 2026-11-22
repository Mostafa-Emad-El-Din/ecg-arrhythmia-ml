import numpy as np
import pytest

from src.config import LENGTH, RAW, normalize
from src.preprocessing import FEATURE_NAMES, denoise_ecg_wavelet, extract_ecg_features
from src.train import training_splits


def test_features_and_denoising_have_stable_shapes():
    x = np.random.default_rng(42).normal(size=(10, LENGTH)).astype(np.float32)
    x[0] = 1
    denoised = denoise_ecg_wavelet(x)
    features = extract_ecg_features(x)
    assert denoised.shape == x.shape
    assert features.shape == (10, len(FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert np.isfinite(denoised).all()
    np.testing.assert_allclose(denoised[0], x[0], atol=1e-5)


def test_normalize_rejects_invalid_shapes_and_values():
    with pytest.raises(ValueError):
        normalize(np.zeros((2, 7)))
    with pytest.raises(ValueError):
        normalize(np.full((2, LENGTH), np.nan))


@pytest.mark.skipif(not (RAW / "mitbih_train.csv").exists(), reason="Kaggle CSVs are optional in CI")
def test_reserved_subset_and_validation_are_disjoint_by_assignment():
    (train, validation, y, vy), (reserved, ry) = training_splits()
    assert len(train) + len(validation) + len(reserved) == 87554
    assert all(np.unique(split).tolist() == list(range(5)) for split in (y, vy, ry))
    assert all(values.shape[1] == LENGTH for values in (train, validation, reserved))
