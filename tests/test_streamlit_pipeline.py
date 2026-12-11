"""Exercise trained-model contracts, upload adaptation, and the artifact schema."""

import hashlib
from copy import deepcopy

import numpy as np
import pytest

from src.ecgml.config import ARTIFACTS, load_config
from src.ecgml.constants import MODEL_IDS
from src.ecgml.data import stratified_split
from src.ecgml.features import ENGINEERED_NAMES, extract_features
from src.ecgml.inference import BeatsFrame, Predictor, read_beats_csv
from src.ecgml.metrics import bootstrap, classification_metrics
from src.ecgml.preprocessing import BeatPreprocessor
from src.ecgml.registry import Registry
from src.ecgml.retrain import TrainingJob, adapt
from src.ecgml.train import build_model, configure_runtime, load_bundle, train_model
from src.ecgml.transfer import restore_bundle
from src.ecgml.utils import read_json, write_json
from tests.test_streamlit_data import beats, csv_bytes  # noqa: F401


@pytest.fixture
def tiny_settings():
    settings = deepcopy(load_config())
    settings["runtime"]["threads"] = 2
    settings["deep"].update(epochs=1, batch_size=64)
    settings["random_forest"].update(n_estimators=8, max_depth=6)
    settings["random_forest"].pop("search", None)
    settings["xgboost"].update(n_estimators=8, max_depth=3)
    settings["xgboost"].pop("search", None)
    settings["svm_rbf"]["candidates"] = [10]
    configure_runtime(settings)
    return settings


def test_features_and_fit_boundary(beats, tiny_settings, monkeypatch):  # noqa: F811
    x, y = beats
    train, val, ty, vy = stratified_split(x, y)
    columns = extract_features(x[:15])
    assert columns.shape == (15, len(ENGINEERED_NAMES))
    assert np.isfinite(columns).all()
    np.testing.assert_array_equal(extract_features(x[:15]), columns)
    fitted = []
    original = BeatPreprocessor.fit_transform

    def fit_spy(self, values, *args, **kwargs):
        fitted.append(values.copy())
        return original(self, values, *args, **kwargs)

    monkeypatch.setattr(BeatPreprocessor, "fit_transform", fit_spy)
    build_model("svm_rbf", tiny_settings).fit(train, ty, val, vy)
    assert len(fitted) == 1
    np.testing.assert_array_equal(fitted[0], train)


@pytest.mark.parametrize("name", MODEL_IDS)
def test_fit_save_load(name, beats, tiny_settings, tmp_path):  # noqa: F811
    x, y = beats
    train, val, ty, vy = stratified_split(x, y)
    model = build_model(name, tiny_settings)
    model.fit(train, ty, val, vy)
    scores = model.predict_proba(val)
    assert scores.shape == (len(val), 5)
    np.testing.assert_allclose(scores.sum(1), 1, atol=1e-6)
    model.save(tmp_path)
    restored = load_bundle(tmp_path, name)
    np.testing.assert_allclose(scores, restored.predict_proba(val), atol=1e-5)
    np.testing.assert_array_equal(model.predict(val), Predictor(restored, {}).predict(val).labels)


def checksum(directory):
    return {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in directory.iterdir()}


@pytest.mark.parametrize("name", ["xgboost", "mlp"])
def test_adaptation_paths(name, beats, tiny_settings, tmp_path, monkeypatch):  # noqa: F811
    x, y = beats
    x2 = np.clip(x + np.random.default_rng(10).uniform(0, .01, x.shape), 0, 1).astype(np.float32)
    parent = tmp_path / "models" / name
    train_model(name, tiny_settings, stratified_split(x, y), parent)
    write_json(tmp_path / "registry.json", {"models": {name: f"models/{name}"}, "recommended": name})
    user_root = tmp_path / "users"
    registry = Registry(tmp_path, user_root)
    original = checksum(parent)
    for i, mode in enumerate(("fine_tune", "scratch")):
        model_id = "user-" + str(i) * 32
        options = {"seed": 42, "epochs": 1, "mode": mode, "weighted": True, "replay": 1.5}
        result = adapt(x2, y, name, user_root / model_id, options, registry=registry,
                       replay=(x, y), evaluation=(x + .02, y))
        registry.register(registry.path(model_id))
        assert result["rows"]["upload_holdout"] == 60
        assert result["rows"]["reference"] == len(x)
        assert result["before"]["uploaded"]["macro_f1"] >= 0
        assert result["after"]["uploaded"]["macro_f1"] >= 0
        assert checksum(parent) == original

    from src.ecgml.retrain import bundle_zip

    monkeypatch.setenv("CARDIOTRACE_BUNDLE_KEY", "test-only-signing-key")
    export = bundle_zip(registry.path(model_id))
    restored = restore_bundle(export, user_root)
    registry.register(registry.path(restored))
    registry.set_active(restored)
    np.testing.assert_allclose(registry.load_predictor(restored).predict(x[:5]).probs,
                               registry.load_predictor(model_id).predict(x[:5]).probs)
    monkeypatch.setenv("CARDIOTRACE_BUNDLE_KEY", "replacement-key")
    with pytest.raises(ValueError, match="signed"):
        restore_bundle(export, user_root)


@pytest.mark.parametrize("reason", ["cancelled", "timeout"])
def test_worker_stop(reason, beats, tmp_path):  # noqa: F811
    x, y = beats
    frame = BeatsFrame(x, y, [], np.arange(len(x)))
    job = TrainingJob(tmp_path, frame, "mlp", {}, timeout=600)
    if reason == "timeout":
        job.started -= 601
        assert job.status()["state"] == "timeout"
    else:
        assert job.stop()["state"] == "cancelled"
    assert not (job.root / "input.npz").exists()
    assert job.process.poll() is not None
    job.close()
    assert not job.root.exists()


def test_metrics_known_answer():
    labels = np.repeat(np.arange(5), 2)
    predictions = labels.copy()
    predictions[0] = 1
    result = classification_metrics(labels, np.eye(5)[predictions])
    assert result["accuracy"] == .9
    assert result["per_class"]["N"]["recall"] == .5
    assert result["per_class"]["S"]["specificity"] == .875
    assert result["macro_f1"] == pytest.approx((2 / 3 + .8 + 3) / 5)
    assert set(bootstrap(labels, predictions, 200, 42)) == {"macro_f1", "s_recall", "v_recall"}


def test_shipped_benchmark_schema():
    benchmark = read_json(ARTIFACTS / "reports" / "benchmark.json")
    assert benchmark["test_size"] == 21_892
    assert set(benchmark["models"]) == set(MODEL_IDS)
    for name, report in benchmark["models"].items():
        assert len(report["per_class"]) == 5
        assert len(report["confusion"]) == 5
        assert len(report["robustness"]["conditions"]) == 11
        assert set(report["ci95"]) == {"macro_f1", "s_recall", "v_recall"}
        assert len(report["pr_curves"]) == 5
        registry = Registry()
        assert registry.get(name)["source"] == "base"
    assert read_beats_csv(csv_bytes(np.zeros((1, 187)))).X.shape == (1, 187)
