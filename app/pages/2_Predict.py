"""Upload, classify, inspect, compare, and export heartbeat predictions."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import confusion, get_predictor, init_page, model_label, plot, sample, signal_figure
from src.ecgml.constants import CLASS_COLORS, CLASS_NAMES, WEB_IDS
from src.ecgml.inference import read_beats_csv
from src.ecgml.metrics import classification_metrics
from src.ecgml.preprocessing import beat_minmax


registry = init_page("Predict beats", "Classify ECG beats from a sample dataset or an uploaded CSV.")
source = st.radio("Data source", ["Sample labeled beats", "Sample unlabeled beats", "Upload CSV"], horizontal=True)
uploaded = st.file_uploader("Heartbeat CSV", type=["csv"]) if source == "Upload CSV" else None
st.caption("Prediction only. Uploads do not train or modify the models. Use one beat per row with 187 amplitude samples at 125 Hz. A labeled CSV adds a final class from 0 to 4.")
left, right = st.columns(2)
normalize = left.checkbox("Normalize each beat to [0, 1]")
drop_invalid = right.checkbox("Skip invalid rows")
compare = st.checkbox("Compare all five presets")
input_key = (getattr(uploaded, "file_id", None), normalize, drop_invalid, compare)
ready = source != "Upload CSV" or uploaded is not None

prediction_source = (source, input_key, registry.active)
if st.session_state.get("prediction_source") != prediction_source or not ready:
    st.session_state.pop("prediction", None)
if registry.active is None:
    st.error("Train and evaluate the base model bundles before running predictions.")
    st.stop()

active_model = registry.get(registry.active)
if registry.active.endswith("-optimized"):
    test = active_model["test_metrics"]
    st.caption(f"Optimized · {test['macro_f1']:.2%} Macro-F1 on the held-out beat-level benchmark. "
               "See Benchmarks for class-specific changes.")
    if active_model["name"] in {"mlp", "cnn1d"}:
        f = test["per_class"]["F"]
        st.caption(f"This version produces fewer false F predictions but misses more true F beats than the original. "
                   f"F precision {f['precision']:.1%} · F recall {f['recall']:.1%}.")
elif active_model["source"] == "preset":
    test = active_model["test_metrics"]
    st.caption(f"Moderate S tuning · {test['s_recall']:.1%} S recall and {test['s_precision']:.1%} S precision "
               "on the held-out beat-level benchmark.")

if st.button("Run predictions", type="primary", disabled=not ready):
    st.session_state.pop("prediction", None)
    try:
        if uploaded is not None:
            data = uploaded.getvalue()
        else:
            name = ("sample_beats_labeled.csv" if source.startswith("Sample labeled")
                    else "sample_beats_unlabeled.csv")
            data = sample(name)
        frame = read_beats_csv(data, drop_invalid=drop_invalid)
        x = beat_minmax(frame.X) if normalize else frame.X
        selected = registry.active
        with st.spinner("Classifying heartbeat rows…"):
            value = get_predictor(registry, selected).predict(x)
            comparison = {}
            if compare:
                for name in WEB_IDS:
                    output = value if name == selected else get_predictor(registry, name).predict(x)
                    comparison[model_label(name)] = output.pred_names
        st.session_state.prediction = (x, frame, selected, value, comparison)
        st.session_state.prediction_source = prediction_source
    except ValueError as error:
        st.error(str(error))
    except (OSError, KeyError, RuntimeError) as error:
        st.error(f"Could not run predictions. Check that the application bundles are installed. {error}")

if "prediction" not in st.session_state:
    st.stop()
x, frame, selected, result, comparison = st.session_state.prediction
st.divider()
st.subheader(f"Results · {model_label(selected)}")
for notice in frame.warnings:
    st.warning(notice)
columns = st.columns(4)
columns[0].metric("Beats", f"{len(x):,}")
columns[1].metric("Predicted non-N", f"{int((result.labels != 0).sum()):,}")
columns[2].metric("Mean model score", f"{result.confidence.mean():.1%}")
columns[3].metric("Inference time", f"{result.latency_ms:.1f} ms")
if registry.get(selected)["name"] == "svm_rbf":
    st.caption("RBF SVM uses pseudo-confidence from temperature-scaled decision scores.")
elif selected.endswith("-optimized"):
    st.caption("Class scores use validation-selected multipliers. They are not calibrated probabilities.")
elif active_model["source"] == "preset":
    st.caption("The S-tuned model increases the S decision score before normalizing all five scores.")
else:
    st.caption("Model scores are classifier outputs. Interpret them as scores for the five beat categories.")

predicted_counts = np.bincount(result.labels, minlength=5)
distribution = go.Figure(go.Bar(x=CLASS_NAMES, y=predicted_counts,
                                marker_color=list(CLASS_COLORS.values())))
distribution.update_layout(yaxis_title="Predicted beats")
plot(distribution, key="pred_counts", height=260)

names = list(CLASS_NAMES)
row_label = "CSV line"
table = pd.DataFrame({row_label: frame.row_numbers, "Predicted": result.pred_names, "Score": result.confidence})
table["Model"] = model_label(selected)
if frame.y is not None:
    table["True class"] = np.asarray(CLASS_NAMES)[frame.y]
for i, name in enumerate(names):
    table[f"P({name})"] = result.probs[:, i]
if comparison:
    for label, predictions in comparison.items():
        table[label] = predictions
    predicted_models = np.column_stack(list(comparison.values()))
    table["All models agree"] = (predicted_models == predicted_models[:, :1]).all(axis=1)
    st.caption(f"All five presets agree on {table['All models agree'].mean():.1%} of these rows.")
filter_classes = st.multiselect("Filter results by predicted class", names, default=names)
visible = table[table["Predicted"].isin(filter_classes)].head(2500)
styled = visible.style.map(lambda name: f"color:{CLASS_COLORS[name]};font-weight:700", subset=["Predicted"])
score_columns = {key: st.column_config.NumberColumn(format="percent") for key in
                 ["Score", *(f"P({name})" for name in names)]}
st.dataframe(styled, width="stretch", hide_index=True, column_config=score_columns)
if len(table) > 2500:
    st.caption("The table displays up to 2,500 filtered rows. The CSV download includes every valid beat.")

st.subheader("Beat viewer")
i = int(st.number_input("Beat number", min_value=1, max_value=len(x), step=1)) - 1
prediction = result.pred_names[i]
actual = f" · True class {names[frame.y[i]]}" if frame.y is not None else ""
st.caption(f"{row_label} {frame.row_numbers[i]} · Predicted {prediction}{actual}")
left, right = st.columns([2, 1])
with left:
    plot(signal_figure({prediction: x[i]}), key="view_beat")
with right:
    chart = go.Figure(go.Bar(x=names, y=result.probs[i], marker_color=list(CLASS_COLORS.values())))
    chart.update_yaxes(range=[0, 1], tickformat=".0%", title="Model score")
    plot(chart, key="view_scores")
summary = {
    "model_id": selected, "model": model_label(selected),
    "compared": list(comparison), "beats": len(x), "class_counts": dict(zip(names, predicted_counts.tolist(), strict=True)),
    "mean_score": float(result.confidence.mean()), "latency_ms": result.latency_ms,
    "all_model_agreement": float(table["All models agree"].mean()) if comparison else None,
}
if frame.y is not None:
    metrics = classification_metrics(frame.y, result.probs)
    summary["labeled_metrics"] = metrics
    st.subheader("Uploaded labels")
    left, right = st.columns(2)
    with left:
        st.metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
        st.metric("Accuracy", f"{metrics['accuracy']:.1%}")
        st.dataframe(pd.DataFrame(metrics["per_class"]).T, width="stretch")
    with right:
        plot(confusion(metrics["confusion"]), key="uploaded_confusion")

left, right = st.columns(2)
left.download_button("Download predictions CSV", table.to_csv(index=False), "cardiotrace-predictions.csv", "text/csv")
right.download_button("Download summary JSON", json.dumps(summary, indent=2), "cardiotrace-summary.json",
                      "application/json")
