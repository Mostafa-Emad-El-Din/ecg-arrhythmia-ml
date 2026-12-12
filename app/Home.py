"""CardioTrace landing page."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st

from app.components import artifact_json, init_page, legend, model_label, plot, signal_figure
from src.ecgml.constants import WEB_IDS

init_page("ECG heartbeat classification", "Compare models across five AAMI beat categories and explore their results "
          "on the MIT-BIH-derived dataset.")
try:
    models = artifact_json("reports/web.json")["models"]
    signals = artifact_json("eda/signals.json")
except (OSError, ValueError):
    st.error("The app artifacts are missing. Run the data, training and evaluation commands in the README.")
    st.stop()

st.caption("MIT-BIH · Five tuned models · Official beat-level test split. Open Benchmarks for class scores and errors.")
for column, (label, score) in zip(st.columns(3), [
    ("Best test Macro-F1", lambda m: m["macro_f1"]),
    ("Best accuracy", lambda m: m["accuracy"]),
    ("Best S recall", lambda m: m["per_class"]["S"]["recall"]),
], strict=True):
    winner = max(WEB_IDS, key=lambda name: score(models[name]))
    column.metric(label, f"{score(models[winner]):.2%}", model_label(winner), delta_color="off")

left, right = st.columns([2.4, 1])
with left:
    st.subheader("A normal beat from the dataset")
    plot(signal_figure({"N": np.asarray(signals["classes"]["N"]["examples"][0])}), height=280)
    st.page_link("pages/2_Predict.py", label="Open the beat analyzer", icon=":material/monitor_heart:")
with right:
    st.subheader("AAMI beat classes")
    legend()
    st.page_link("pages/1_EDA.py", label="Explore the dataset", icon=":material/query_stats:")
    st.page_link("pages/3_Benchmarks.py", label="Compare models", icon=":material/bar_chart:")

st.divider()
n = sum(c["support"] for c in models[WEB_IDS[0]]["per_class"].values())
st.caption(f"The benchmark covers {n:,} beats from Kaggle’s test split. "
           "Patient identifiers are unavailable, so scores may be optimistic relative to an inter-patient evaluation. "
           "Macro-F1 gives each class equal weight.")
