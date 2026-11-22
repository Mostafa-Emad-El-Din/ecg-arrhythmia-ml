import gzip

import numpy as np
import onnxruntime
import pytest
import torch

from src.config import LENGTH, MODEL_NAMES, PUBLIC, normalize
from src.evaluate import load_classifier, model_path, probabilities
from src.models_deep import DEEP_MODELS
from src.preprocessing import extract_ecg_features

torch.set_num_threads(min(torch.get_num_threads(), 4))


@pytest.mark.parametrize("name", list(DEEP_MODELS))
def test_deep_output_shape(name):
    model = DEEP_MODELS[name]().eval()
    with torch.inference_mode():
        assert model(torch.zeros(3, 1, LENGTH)).shape == (3, 5)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_saved_models_output_valid_probabilities(name):
    if not model_path(name).is_file():
        pytest.skip("Train models before testing saved weights.")
    samples = np.random.default_rng(42).uniform(size=(3, LENGTH)).astype(np.float32)
    scores = probabilities(load_classifier(name), samples)
    assert scores.shape == (3, 5)
    np.testing.assert_allclose(scores.sum(axis=1), [1, 1, 1], atol=1e-5)


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_browser_onnx_parity(name):
    if not model_path(name).is_file():
        pytest.skip("Train the models before comparing predictions.")
    deep = name in DEEP_MODELS
    filename = "hybrid_cnn_bilstm.onnx" if name == "hybrid" else f"{name}.onnx"
    path = PUBLIC / "models" / (filename if deep else f"{filename}.gz")
    data = path.read_bytes() if deep else gzip.decompress(path.read_bytes())
    settings = onnxruntime.SessionOptions()
    settings.intra_op_num_threads = 1
    session = onnxruntime.InferenceSession(data, sess_options=settings, providers=["CPUExecutionProvider"])
    examples = np.loadtxt(PUBLIC / "samples" / "sample_inference_beats.csv", delimiter=",", dtype=np.float32)
    beats = examples[::5]
    if deep:
        inputs = normalize(beats)
        outputs = [session.run(None, {"signal": beat.reshape(1, 1, LENGTH)}) for beat in inputs]
        scores = np.concatenate([output[0] for output in outputs])
        if name == "hybrid":
            np.testing.assert_allclose([output[1].sum() for output in outputs], 1, atol=1e-5)
    else:
        scores, = session.run(["probabilities"], {"features": extract_ecg_features(beats)})
    np.testing.assert_allclose(scores, probabilities(load_classifier(name), beats), rtol=2e-3, atol=2e-4)
