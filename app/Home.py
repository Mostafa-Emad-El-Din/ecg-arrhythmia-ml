"""CardioTrace landing page."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import streamlit as st

from app.components import artifact_json, init_page, legend, plot, signal_figure
from src.ecgml.constants import MODEL_LABELS

init_page("ECG heartbeat classification", "Compare models across five AAMI beat categories and explore their results "
          "on the MIT-BIH-derived dataset.")
try:
    benchmark = artifact_json("reports/benchmark.json")
    signals = artifact_json("eda/signals.json")
except (OSError, ValueError):
    st.error("The app artifacts are missing. Run the data, training and evaluation commands in the README.")
    st.stop()

st.caption("The highlights below compare the five original models. Open Benchmarks → Before and after "
           "to see the optimized candidates and which ones are available for prediction.")
models = benchmark["models"]
best = benchmark["recommended_model"]
fastest = min(models, key=lambda name: models[name]["latency_ms_median"])
best_sv = max(models, key=lambda name: sum(models[name]["per_class"][c]["recall"] for c in ("S", "V")))
sv = models[best_sv]["per_class"]
metric_left, metric_center, metric_right = st.columns(3)
metric_left.metric("Best test Macro-F1", f"{models[best]['macro_f1']:.3f}", MODEL_LABELS[best], delta_color="off")
metric_center.metric("Fastest median CPU beat", f"{models[fastest]['latency_ms_median']:.2f} ms", MODEL_LABELS[fastest],
                     delta_color="off")
metric_right.metric("Best mean S/V recall", f"{(sv['S']['recall'] + sv['V']['recall']) / 2:.1%}",
                    MODEL_LABELS[best_sv], delta_color="off")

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
st.caption(f"The benchmark covers {benchmark['test_size']:,} beats from Kaggle’s test split. "
           "Patient identifiers are unavailable, so scores may be optimistic relative to an inter-patient evaluation. "
           "Macro-F1 gives each class equal weight.")
