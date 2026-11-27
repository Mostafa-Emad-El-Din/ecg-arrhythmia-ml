import io

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.main import app
from src.config import LENGTH, RAW, REPORTS, SAMPLES
from src.evaluate import model_path


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as http:
        yield http


def test_health_and_invalid_prediction(client):
    assert client.get("/api/health").json()["device"] == "cpu"
    assert client.post("/api/predict", json={"signal": [0]}).status_code == 422


@pytest.mark.skipif(not model_path("hybrid").exists(), reason="Hybrid checkpoint was not trained")
def test_prediction_and_batch(client):
    signal = np.linspace(0, 1, LENGTH).tolist()
    response = client.post("/api/predict", json={"signal": signal, "denoise": True})
    assert response.status_code == 200
    result = response.json()
    assert result["attribution"] == "Grad-CAM"
    assert len(result["saliency"]) == LENGTH
    assert sum(result["probabilities"]) == pytest.approx(1)
    csv = ",".join(map(str, signal)).encode()
    response = client.post("/api/predict-batch", files={"file": ("beats.csv", csv, "text/csv")})
    assert response.status_code == 200
    assert sum(response.json()["counts"].values()) == 1


def test_benchmark_endpoint(client):
    response = client.get("/api/benchmarks")
    if (REPORTS / "benchmark_results.json").is_file():
        assert len(response.json()["models"]) == 6
    else:
        assert response.status_code == 404


def test_retrain_requires_key(client, monkeypatch):
    monkeypatch.setenv("RETRAIN_API_KEY", "fixture-key")
    response = client.post("/api/retrain", files={"file": ("beats.csv", b"0", "text/csv")})
    assert response.status_code == 401


def test_retrain_rejects_fractional_csv_label_before_loading_model(client, monkeypatch):
    monkeypatch.setenv("RETRAIN_API_KEY", "fixture-key")
    row = ",".join(["0"] * LENGTH + ["1.00000001"])
    response = client.post("/api/retrain", headers={"X-Retrain-Key": "fixture-key"},
                           files={"file": ("beats.csv", "\n".join([row] * 10), "text/csv")})
    assert response.status_code == 422
    assert "integers" in response.json()["detail"]


@pytest.mark.skipif(not model_path("hybrid").exists() or not (RAW / "mitbih_train.csv").is_file()
                    or not (SAMPLES / "sample_new_labeled_beats.csv").is_file(), reason="Training assets are required")
def test_retrain_and_activate(client, monkeypatch):
    monkeypatch.setenv("RETRAIN_API_KEY", "fixture-key")
    headers = {"X-Retrain-Key": "fixture-key"}
    file = (SAMPLES / "sample_new_labeled_beats.csv").read_bytes()
    with io.BytesIO(file) as upload:
        r = client.post("/api/retrain", files={"file": ("sample.csv", upload, "text/csv")},
                        data={"epochs": 1}, headers=headers)
    assert r.status_code == 200, r.text
    summary = r.json()
    assert "macroF1" in summary["before"] and "macroF1" in summary["after"]
    checkpoint = summary["checkpointId"]
    try:
        response = client.post("/api/activate-checkpoint", json={"checkpoint_id": checkpoint}, headers=headers)
        assert response.status_code == 200
        assert client.get("/api/health").json()["checkpoint"] == checkpoint
    finally:
        model_path("hybrid").with_name(checkpoint + ".pt").unlink(missing_ok=True)
