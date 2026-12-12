"""Regression coverage for the release gate, report and Streamlit variants."""
import csv

import pytest
from streamlit.testing.v1 import AppTest

from scripts.evaluate_candidates import qualifies
from src.ecgml.config import ARTIFACTS, ROOT
from src.ecgml.constants import MODEL_IDS, CLASS_NAMES
from src.ecgml.registry import Registry
from src.ecgml.utils import read_json


def test_gate():
    good = {c: {"f1": .8} for c in CLASS_NAMES}
    assert qualifies(.01, [.001, .02], good, good)
    assert not qualifies(0, [.001, .02], good, good)
    assert not qualifies(.01, [-.001, .02], good, good)
    assert not qualifies(.01, [.001, .02], good, {**good, "F": {"f1": .77}})


def test_report_matches_registry():
    report = read_json(ARTIFACTS / "reports/multiclass.json")
    assert set(report["models"]) == set(MODEL_IDS)
    registry = Registry()
    assert registry.recommended == "xgboost"
    assert registry.get("xgboost-s-moderate")["name"] == "xgboost"
    with (ARTIFACTS / "reports/multiclass.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 25
    for name, row in report["models"].items():
        search = row["search"]
        winner = search["trials"][search["winner"]]
        gain = winner["validation"]["macro_f1"] - search["original"]["macro_f1"]
        passed = qualifies(gain, row["paired_delta_ci95"]["macro_f1"],
                           row["before"]["per_class"], row["after"]["per_class"])
        assert row["released"] == passed
        assert registry.get(name)["source"] == "base"
        if passed:
            assert registry.get(name + "-optimized")["test_metrics"] == row["after"]
        else:
            with pytest.raises(KeyError):
                registry.get(name + "-optimized")


def test_all_optimized_predictions():
    app = AppTest.from_file(str(ROOT / "app/pages/2_Predict.py"), default_timeout=45).run()
    for row in Registry().list_models():
        if row["model_id"].endswith("-optimized"):
            app.sidebar.selectbox[0].set_value(row["model_id"]).run()
            assert not app.get("download_button")
            app.button[0].click().run()
            assert not app.error and not app.exception
            assert app.metric[0].value == "100"
            assert "Results · " + row["display_name"] in [s.value for s in app.subheader]
            assert len(app.get("download_button")) == 2


def test_web_metrics_match_frozen_presets():
    from src.ecgml.constants import WEB_IDS

    web = read_json(ARTIFACTS / "reports/web.json")
    assert web["dataset"] == "MIT-BIH"
    assert web["test_size"] == 21892
    assert tuple(web["models"]) == WEB_IDS
    for model_id, metrics in web["models"].items():
        expected = Registry().get(model_id)["test_metrics"]
        matrix = metrics["confusion"]
        assert sum(map(sum, matrix)) == web["test_size"]
        assert metrics["s_fp"] == sum(row[1] for row in matrix) - matrix[1][1]
        for key in ("accuracy", "macro_f1"):
            assert metrics[key] == pytest.approx(expected[key])
        if "confusion" in expected:
            assert matrix == expected["confusion"]
        else:
            assert metrics["per_class"]["S"]["recall"] == pytest.approx(expected["s_recall"])
            assert metrics["per_class"]["S"]["precision"] == pytest.approx(expected["s_precision"])
