import numpy as np
import onnxruntime
import pytest
import torch

from src.config import LENGTH, MODELS
from src.evaluate import load_classifier, model_path, probabilities
from src.models_deep import DEEP_MODELS

torch.set_num_threads(min(torch.get_num_threads(), 4))


@pytest.mark.parametrize("name", list(DEEP_MODELS))
def test_deep_output_shape(name):
    model = DEEP_MODELS[name]().eval()
    with torch.inference_mode():
        assert model(torch.zeros(3, 1, LENGTH)).shape == (3, 5)


@pytest.mark.parametrize("name", ["svm", "rf", "xgb", "mlp", "cnn", "hybrid"])
def test_saved_models_output_valid_probabilities(name):
    if not model_path(name).is_file():
        pytest.skip("Train models before testing saved weights.")
    samples = np.random.default_rng(42).uniform(size=(3, LENGTH)).astype(np.float32)
    scores = probabilities(load_classifier(name), samples)
    assert scores.shape == (3, 5)
    np.testing.assert_allclose(scores.sum(axis=1), [1, 1, 1], atol=1e-5)


def test_onnx_parity():
    path = MODELS / "hybrid_cnn_bilstm.onnx"
    if not path.is_file():
        pytest.skip("Train the hybrid before testing export parity.")
    session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    x = np.linspace(0, 1, LENGTH, dtype=np.float32).reshape(1, LENGTH)
    scores, attention = session.run(None, {"signal": x[:, None, :]})
    np.testing.assert_allclose(scores, probabilities(load_classifier("hybrid"), x), rtol=1e-4, atol=1e-5)
    np.testing.assert_allclose(attention.sum(axis=1), [1], atol=1e-5)
