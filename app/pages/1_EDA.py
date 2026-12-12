"""Interactive exploration of precomputed training and test statistics."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import artifact_json, init_page, plot, signal_figure
from src.ecgml.constants import CLASS_COLORS, CLASS_NAMES

init_page("Explore data", "Inspect class imbalance, waveform shape, and engineered features.")
try:
    signals = artifact_json("eda/signals.json")
    embeddings = artifact_json("eda/embedding.json")
except (OSError, ValueError):
    st.error("The EDA artifacts are missing. Run the EDA command in the README.")
    st.stop()

tabs = st.tabs(["Class balance", "Mean waveforms", "Sample beats", "Features", "Embedding", "Preprocessing"])

with tabs[0]:
    log = st.toggle("Log scale", value=True)
    chart = go.Figure()
    table = {}
    for split, values in signals["distribution"].items():
        chart.add_bar(x=list(values), y=list(values.values()), name=split.title())
        table[f"{split.title()} beats"] = pd.Series(values)
        table[f"{split.title()} share"] = pd.Series(values) / sum(values.values())
    chart.update_layout(barmode="group", yaxis_type="log" if log else "linear", yaxis_title="Beats")
    plot(chart)
    st.dataframe(pd.DataFrame(table), column_config={f"{name} share": st.column_config.NumberColumn(format="percent")
                                                     for name in ("Train", "Test")})
    with st.expander("Signal quality and exact duplicates"):
        st.json(signals["quality"], expanded=True)
        st.dataframe(pd.Series({c: row["flat_fraction"] for c, row in signals["classes"].items()},
                               name="Flat-beat fraction"))

with tabs[1]:
    selected = st.multiselect("Waveform classes", CLASS_NAMES, default=list(CLASS_NAMES))
    chart = go.Figure()
    for label in selected:
        row = signals["classes"][label]
        mean, std = np.array(row["mean"]), np.array(row["std"])
        times = np.arange(len(mean)) * 8
        color = CLASS_COLORS[label]
        band = "rgba" + str((*bytes.fromhex(color[1:]), .14))
        chart.add_scatter(x=times, y=mean + std, mode="lines", line_width=0, showlegend=False, hoverinfo="skip")
        chart.add_scatter(x=times, y=mean - std, fill="tonexty", fillcolor=band, mode="lines", line_width=0,
                          showlegend=False, hoverinfo="skip")
        chart.add_scatter(x=times, y=mean, mode="lines", line_color=color, name=label)
    chart.update_layout(xaxis_title="Time (ms)", yaxis_title="Amplitude")
    plot(chart, key="mean")
    geography = st.radio("Histogram", ["Maximum-amplitude index", "Effective unpadded length"], horizontal=True)
    quantity = "peak_hist" if geography.startswith("Maximum") else "length_hist"
    chart = go.Figure()
    for label in selected:
        values = np.asarray(signals["classes"][label][quantity])
        chart.add_scatter(y=values / values.sum(), name=label, line_color=CLASS_COLORS[label], mode="lines")
    chart.update_layout(xaxis_title=geography, yaxis_title="Fraction of beats")
    plot(chart, key="peak_length")
    st.caption("Maximum amplitude serves as a proxy for the R peak. Effective length ends at the final nonzero sample.")

with tabs[2]:
    label = st.selectbox("Example beat class", CLASS_NAMES)
    index = st.radio("Example", range(1, 9), horizontal=True)
    if st.button("Shuffle examples"):
        st.session_state.example_order = np.random.default_rng().permutation(8).tolist()
    order = st.session_state.get("example_order", list(range(8)))
    plot(signal_figure({label: np.asarray(signals["classes"][label]["examples"][order[index - 1]])}), key="examples")

with tabs[3]:
    features = signals["features"]
    plot(go.Figure(go.Heatmap(z=features["correlation"], x=features["names"], y=features["names"], zmin=-1, zmax=1,
                              colorscale="RdBu")), key="correlation", height=495)
    with st.expander("All engineered features"):
        plot(go.Figure(go.Heatmap(z=features["full_correlation"], x=features["full_names"],
                                  y=features["full_names"], zmin=-1, zmax=1, colorscale="RdBu")),
             key="all_correlations", height=740)
    feature = st.selectbox("Feature distribution", features["names"])
    quantiles = {c: data["feature_quantiles"][feature] for c, data in signals["classes"].items()}
    st.dataframe(pd.DataFrame.from_dict(quantiles, orient="index", columns=["P05", "P25", "Median", "P75", "P95"]))
    estimator = st.selectbox("Feature importance · original models", ["Random Forest", "XGBoost"])
    top = st.slider("Number of features", 5, 30, 12)
    try:
        name = "random_forest" if estimator == "Random Forest" else "xgboost"
        importance = sorted(artifact_json(f"eda/importance_{name}.json").items(), key=lambda item: -item[1])[:top][::-1]
        plot(go.Figure(go.Bar(x=[v for _, v in importance], y=[k for k, _ in importance], orientation="h",
                              marker_color="#59e0bf")), key="importance", height=420)
    except (OSError, ValueError):
        st.info("Feature importance appears after base-model evaluation.")

with tabs[4]:
    method = st.radio("Projection", ["PCA", "t-SNE"], horizontal=True)
    points, labels = np.asarray(embeddings[method]), np.asarray(embeddings["labels"])
    chart = go.Figure()
    for i, label in enumerate(CLASS_NAMES):
        values = points[labels == i]
        chart.add_scattergl(x=values[:, 0], y=values[:, 1], mode="markers", name=label,
                            marker=dict(size=5, opacity=.65, color=CLASS_COLORS[label]))
    chart.update_layout(xaxis_title=f"{method} component 1", yaxis_title=f"{method} component 2")
    plot(chart, key="embedding", height=430)

with tabs[5]:
    plot(signal_figure({label: np.asarray(x) for label, x in signals["preprocess"].items()},
                       {"before": "#82b6ff", "after": "#59e0bf"}), key="smoothing")
    st.caption("Savitzky–Golay filter with a 7-sample window and degree 3.")
