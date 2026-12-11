"""Load every page with shipped assets and exercise real prediction controls."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ecgml.config import ROOT, SHIPPED


@pytest.mark.parametrize(("page", "title"), [
    ("app/Home.py", "ECG heartbeat classification"),
    ("app/pages/1_EDA.py", "Explore data"),
    ("app/pages/2_Predict.py", "Predict beats"),
    ("app/pages/3_Benchmarks.py", "Model benchmarks"),
    ("app/pages/4_Retrain.py", "Adapt a model"),
])
def test_each_page(page, title):
    app = AppTest.from_file(str(ROOT / page), default_timeout=30).run()
    assert not app.exception
    assert not app.error
    assert app.title[0].value == title


def test_labeled_prediction_and_comparison():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    app.checkbox[2].check()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "100"
    assert any(c.label == "Macro-F1" for c in app.metric)
    assert len(app.get("download_button")) == 2
    assert "All six agree" in app.dataframe[0].value.columns


def test_file_upload_and_bad_input():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    app.radio[0].set_value("Upload CSV").run()
    file = Path(SHIPPED / "sample_beats_unlabeled.csv")
    app.file_uploader[0].set_value((file.name, file.read_bytes(), "text/csv")).run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "100"
    app.file_uploader[0].set_value(("bad.csv", b"1,2,3\n", "text/csv")).run()
    app.button[0].click().run()
    assert not app.exception
    assert "187 samples" in app.error[0].value
