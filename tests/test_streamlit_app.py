"""Load every page with shipped assets and exercise real prediction controls."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from src.ecgml.config import ROOT, SHIPPED
from src.ecgml.image import EXAMPLE_DURATION, EXAMPLE_IMAGE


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
    assert len(app.sidebar.selectbox[0].options) == 5
    assert all("BiLSTM" not in option for field in app.selectbox for option in field.options)
    if title == "Model benchmarks":
        assert len(app.dataframe[0].value) == 5
        assert all("BiLSTM" not in name for name in app.dataframe[0].value["Model"])


def test_labeled_prediction_and_comparison():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    app.checkbox[2].check()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "100"
    assert any(c.label == "Macro-F1" for c in app.metric)
    assert len(app.get("download_button")) == 2
    headers = app.dataframe[0].value.columns
    assert "All models agree" in headers
    assert "1D-CNN" in headers
    assert all("BiLSTM" not in name for name in headers)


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


def test_image_upload_preview_and_prediction():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    app.radio[0].set_value("Upload image").run()
    app.file_uploader[0].set_value((EXAMPLE_IMAGE.name, EXAMPLE_IMAGE.read_bytes(), "image/png")).run()
    assert app.button[0].disabled
    app.number_input[0].set_value(EXAMPLE_DURATION).run()
    app.button[0].click().run()
    assert not app.exception
    assert any(heading.value == "Review the recovered waveform" for heading in app.subheader)
    assert not app.button[1].disabled
    app.checkbox[0].check()
    app.button[1].click().run()
    assert not app.exception
    assert not app.error
    assert app.metric[0].value == "1"
    headers = app.dataframe[0].value.columns
    assert "Beat" in headers
    assert "CSV line" not in headers
    assert "All models agree" in headers
    assert "Digital 1D-CNN" in headers
    assert all("BiLSTM" not in name for name in headers)
    app.number_input[0].set_value(0.42).run()
    assert app.button[1].disabled
    assert not app.metric


def test_image_example_and_bad_upload():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    app.radio[0].set_value("Upload image").run()
    app.number_input[0].set_value(EXAMPLE_DURATION).run()
    app.file_uploader[0].set_value(("broken.png", b"invalid", "image/png")).run()
    app.button[0].click().run()
    assert not app.exception
    assert "intact PNG or JPEG" in app.error[0].value
    assert app.button[1].disabled
    app.radio[1].set_value("Use the example image").run()
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert not app.button[1].disabled
