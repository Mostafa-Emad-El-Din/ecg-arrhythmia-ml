"""Report the frozen model comparison and its experimental context."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import artifact_json, confusion, init_page, plot
from src.ecgml.config import ARTIFACTS
from src.ecgml.constants import CLASS_NAMES, MODEL_LABELS

init_page("Model benchmarks", "Compare quality, CPU cost, and sensitivity to waveform perturbations on the official test split.")
try:
    benchmark = artifact_json("reports/benchmark.json")
except (OSError, ValueError):
    st.error("The benchmark is missing. Run the evaluation command in the README.")
    st.stop()

rows = benchmark["models"]
title = MODEL_LABELS[benchmark["recommended_model"]]
st.caption(f"{benchmark['test_size']:,} beats · Original models · Highest original Macro-F1 · {title}")
names = [MODEL_LABELS[name] for name in rows]
leaderboard = pd.DataFrame([{
    "Model": MODEL_LABELS[name], "Macro-F1": row["macro_f1"], "Accuracy": row["accuracy"],
    "Balanced accuracy": row["balanced_accuracy"], "Weighted F1": row["weighted_f1"],
    "S recall": row["per_class"]["S"]["recall"], "V recall": row["per_class"]["V"]["recall"],
    "Macro average precision": row["pr_auc"]["macro"], "κ": row["kappa"], "MCC": row["mcc"],
} for name, row in rows.items()]).sort_values("Macro-F1", ascending=False)
highlight = leaderboard.style.highlight_max(axis=0, color="#275a50",
                                             subset=list(leaderboard.columns[1:])).format(precision=3)
st.dataframe(highlight, width="stretch", hide_index=True)
with st.expander("How to read these results"):
    st.write("Macro-F1 averages F1 across the five classes. Accuracy counts all correct beats equally, so it is heavily "
             "influenced by class N. Average precision summarizes each one-vs-rest precision–recall curve.")
    st.caption("Patient identifiers are absent. Beat-level bootstrap intervals describe variation across sampled beats "
               "and do not quantify inter-patient uncertainty.")

changes, quality, errors, cost, stress, studies = st.tabs(
    ["Before and after", "Quality", "Confusion and PR", "CPU and size", "Robustness", "Studies"])
with changes:
    study = artifact_json("reports/multiclass.json")
    st.subheader("What changed after tuning?")
    st.caption("Same 21,892 test beats across all five comparisons. Each class contributes equally to Macro-F1. "
               "Changes and paired 95% intervals are in percentage points (pp).")
    summary = []
    for key, pair in study["models"].items():
        low, high = pair["paired_delta_ci95"]["macro_f1"]
        old, new = pair["before"]["macro_f1"], pair["after"]["macro_f1"]
        summary.append({"Model": MODEL_LABELS[key], "Original": f"{old:.2%}", "Candidate": f"{new:.2%}",
                        "Change (pp)": f"{100*(new-old):+.2f}", "95% interval": f"{100*low:+.2f} to {100*high:+.2f}",
                        "Availability": "Optimized" if pair["released"] else "Study only"})
    st.dataframe(pd.DataFrame(summary), hide_index=True, width="stretch")
    st.caption(study["rule"])
    choice = st.selectbox("Compare classes", tuple(rows), format_func=MODEL_LABELS.get, key="study_model")
    pair = study["models"][choice]
    detail = []
    for c in CLASS_NAMES:
        first, last = [pair[stage]["per_class"][c] for stage in ("before", "after")]
        record = {"Class": c, "Beats": first["support"]}
        for metric in ("precision", "recall", "f1"):
            label = "F1" if metric == "f1" else metric.title()
            record[label + " before"] = f"{first[metric]:.2%}"
            record[label + " after"] = f"{last[metric]:.2%}"
            record["Δ " + label + " (pp)"] = f"{100*(last[metric]-first[metric]):+.2f}"
        detail.append(record)
    st.dataframe(pd.DataFrame(detail), width="stretch", hide_index=True)
    st.caption("The test split was reused for evaluation. Beat-level intervals cannot establish performance "
               "on unseen patients. Model selection used the validation split.")
    st.download_button("Download all 25 class comparisons", (ARTIFACTS / "reports/multiclass.csv").read_bytes(),
                       "CardioTrace-comparison.csv", "text/csv")

with quality:
    left, right = st.columns(2)
    with left:
        st.subheader("Macro-F1")
        plot(px.bar(leaderboard, x="Model", y="Macro-F1", color_discrete_sequence=["#59e0bf"]), key="macro_bar")
    with right:
        st.subheader("Per-class recall")
        plot(go.Figure(go.Heatmap(
            x=CLASS_NAMES, y=names, z=[[row["per_class"][c]["recall"] for c in CLASS_NAMES] for row in rows.values()],
            zmin=0, zmax=1, colorscale="Teal", texttemplate="%{z:.1%}",
        )), key="per_recall")
    st.subheader("Per-class recall comparison")
    recall = pd.DataFrame([{"Model": MODEL_LABELS[name], "Class": c, "Recall": row["per_class"][c]["recall"]}
                           for name, row in rows.items() for c in CLASS_NAMES])
    plot(px.bar(recall, x="Class", y="Recall", color="Model", barmode="group"), key="recall_bar")
    st.subheader("95% bootstrap intervals")
    intervals = pd.DataFrame([{"Model": MODEL_LABELS[name], "Metric": metric, "Lower": interval[0], "Upper": interval[1]}
                              for name, row in rows.items() for metric, interval in row["ci95"].items()])
    st.dataframe(intervals, hide_index=True, width="stretch")

with errors:
    selected = st.selectbox("Inspect model", tuple(rows), format_func=MODEL_LABELS.get,
                           index=tuple(rows).index(benchmark["recommended_model"]))
    row = rows[selected]
    left, right = st.columns(2)
    with left:
        normalized = st.toggle("Normalize each true-class row", value=True)
        plot(confusion(row["confusion_normalized"] if normalized else row["confusion"], normalized), key="bench_cm")
    with right:
        classes = st.multiselect("Precision–recall classes", CLASS_NAMES, default=list(CLASS_NAMES))
        chart = go.Figure()
        for c in classes:
            curve = row["pr_curves"][c]
            chart.add_scatter(x=curve["recall"], y=curve["precision"], mode="lines",
                              name=f"{c} · AP {row['pr_auc'][c]:.3f}")
        chart.update_layout(xaxis_title="Recall", yaxis_title="Precision")
        plot(chart, key="bench_pr")
    st.dataframe(pd.DataFrame(row["per_class"]).T, width="stretch")

with cost:
    timing = pd.DataFrame([{
        "Model": MODEL_LABELS[name], "Macro-F1": row["macro_f1"], "Median (ms)": row["latency_ms_median"],
        "P95 (ms)": row["latency_ms_p95"], "Batch beats/s": row["throughput_bps"],
        "Training (s)": row["train_time_s"], "Bundle (MB)": row["size_mb"], "Parameters": row["params"],
    } for name, row in rows.items()])
    st.dataframe(timing, width="stretch", hide_index=True)
    plot(px.scatter(timing, x="Median (ms)", y="Macro-F1", color="Model", log_x=True), key="bench_scatter")
    st.caption("CPU single-beat timings use 300 calls after warm-up. Throughput uses 512 beats per batch.")

with stress:
    family = st.selectbox("Perturbation", ["Noise", "Baseline wander", "Amplitude scale", "Time shift"])
    data = pd.DataFrame([{"Model": MODEL_LABELS[name], "Condition": sample["condition"],
                          "Macro-F1": sample["macro_f1"], "Drop": sample["drop"]}
                         for name, row in rows.items() for sample in row["robustness"]["conditions"]
                         if sample["family"] == family])
    units = {"Noise": "SNR (dB)", "Baseline wander": "Amplitude", "Amplitude scale": "Scale factor",
             "Time shift": "Shift (samples)"}
    chart = px.line(data, x="Condition", y="Macro-F1", color="Model", markers=True)
    chart.update_xaxes(title=units[family])
    plot(chart, key="stress")
    st.dataframe(data, width="stretch", hide_index=True)

with studies:
    for filename, section in (("feature_ablation.json", "Feature ablation"),
                              ("imbalance_ablation.json", "Imbalance ablation")):
        st.subheader(section)
        try:
            study = artifact_json(f"reports/{filename}")
            st.caption(study["protocol"])
            st.dataframe(pd.DataFrame(study["results"]), width="stretch", hide_index=True)
        except (OSError, ValueError):
            st.info("Run the ablations command to generate this comparison.")
    st.subheader("Simulated adaptation")
    try:
        simulation = artifact_json("reports/retrain_demo.json")
        st.caption(simulation["protocol"])
        st.dataframe(pd.DataFrame([{"Dataset": dataset, "Before Macro-F1": simulation["before"][dataset]["macro_f1"],
                                   "After Macro-F1": simulation["after"][dataset]["macro_f1"]}
                                  for dataset in ("uploaded", "reference")]), hide_index=True, width="stretch")
    except (OSError, ValueError):
        st.info("Run the adaptation simulation to generate this comparison.")
    st.subheader("Deep-model training curves")
    curve = pd.DataFrame([{"Model": MODEL_LABELS[name], **point}
                          for name, row in rows.items() for point in row["training_history"].get("curve", [])])
    if not curve.empty:
        plot(px.line(curve, x="epoch", y="val_macro_f1", color="Model", markers=True), key="bench_training")
