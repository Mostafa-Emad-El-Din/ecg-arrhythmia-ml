"""Upload, classify, inspect, compare, and export heartbeat predictions."""

import json
import sys
from hashlib import sha256
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from app.components import confusion, get_predictor, init_page, model_label, plot, sample, signal_figure
from src.ecgml.constants import CLASS_COLORS, CLASS_LONG, CLASS_NAMES, MODEL_IDS, MODEL_LABELS, N_SAMPLES
from src.ecgml.image import (
    EXAMPLE_DURATION, EXAMPLE_IMAGE, MAX_DURATION, MAX_IMAGE_MIB, MIN_DURATION, ImageBeat, read_image_beat,
)
from src.ecgml.image_prediction import ImagePrediction, ImagePredictor
from src.ecgml.inference import ECGInputError, read_beats_csv
from src.ecgml.metrics import classification_metrics
from src.ecgml.preprocessing import beat_minmax


@st.cache_resource
def get_image_predictor() -> ImagePredictor:
    return ImagePredictor.load()


def image_input() -> tuple[tuple | None, ImageBeat | None]:
    st.caption("Use a PNG or JPEG crop of one complete beat with a dark trace on a light background. "
               "Images are processed by the Streamlit server.")
    use_example = st.radio("Image source", ["Upload a file", "Use the example image"], horizontal=True) != "Upload a file"
    if use_example:
        payload = EXAMPLE_IMAGE.read_bytes()
        st.caption("The example crop shows 0.416 seconds.")
    else:
        uploaded_image = st.file_uploader("ECG image", type=["png", "jpg", "jpeg"], max_upload_size=MAX_IMAGE_MIB)
        payload = uploaded_image.getvalue() if uploaded_image is not None else None

    left, right = st.columns(2)
    duration = left.number_input("Crop duration (seconds)", MIN_DURATION, MAX_DURATION,
                                 EXAMPLE_DURATION if use_example else None, step=0.001, format="%.3f",
                                 key="example_duration" if use_example else "upload_duration",
                                 help="Enter the elapsed time across the crop from the ECG time scale.")
    rotation = right.number_input("Tilt correction (degrees)", -30.0, 30.0, 0.0, step=1.0,
                                  help="Positive values rotate the crop counterclockwise.")
    image_key = (sha256(payload).digest(), duration, rotation) if payload is not None and duration is not None else None
    preview = st.session_state.get("image_beat")
    if preview is not None and preview[0] != image_key:
        st.session_state.pop("image_beat")
        preview = None
    if st.button("Extract waveform", disabled=image_key is None):
        try:
            beat = read_image_beat(payload, duration, rotation)
            preview = st.session_state.image_beat = (image_key, beat)
        except ECGInputError as error:
            st.session_state.pop("image_beat", None)
            preview = None
            st.error(str(error))
    if preview is None:
        return image_key, None

    beat = preview[1]
    st.subheader("Review the recovered waveform")
    left, right = st.columns(2)
    left.image(beat.crop, caption="ECG crop used for extraction", width="stretch")
    with right:
        plot(signal_figure({"Recovered beat": beat.samples}), key="image_waveform", height=260)
        st.caption(f"{beat.sample_count} recovered samples at 125 Hz. The model input is padded to {N_SAMPLES} samples.")
    return image_key, beat


def render_image_prediction(prediction: ImagePrediction, comparison: dict, input_key: tuple, sample_count: int):
    st.subheader("Image prediction · Research use")
    if prediction.estimate is None:
        st.warning("Inconclusive. The image model and the waveform reference assigned different beat types.")
    else:
        st.info(f"Research estimate · {prediction.estimate} — {CLASS_LONG[prediction.estimate]}")
    st.caption("This is one isolated beat. Validation found missed premature atrial and fusion beats. "
               "A Normal estimate cannot rule out an arrhythmia.")
    row = {"Beat": 1, "Research estimate": prediction.estimate or "Inconclusive",
           "Image model": prediction.image_label, "Waveform reference": prediction.reference_label}
    row.update({f"P({name})": float(score) for name, score in zip(CLASS_NAMES, prediction.scores, strict=True)})
    if comparison:
        row.update(comparison)
        row["All models agree"] = len(set(comparison.values())) == 1
    table = pd.DataFrame([row])
    st.metric("Beats", 1)
    with st.expander("Classifier details"):
        st.caption("The waveform reference uses the original XGBoost model after aligning the main deflection. "
                   "The scores are uncalibrated for ECG photos.")
        st.caption("On 765 rendered crops from annotated ECG records, 162 estimates matched the reference label, "
                   "130 were incorrect, and 473 were inconclusive.")
        if comparison:
            st.caption("The base digital models use the recovered waveform shown in the preview.")
        st.dataframe(table, hide_index=True, width="stretch", column_config={
            f"P({name})": st.column_config.NumberColumn(format="percent") for name in CLASS_NAMES
        })
        summary = dict(row, input_type="image", crop_duration_s=input_key[1], tilt_correction_deg=input_key[2],
                       recovered_samples=sample_count)
        left, right = st.columns(2)
        left.download_button("Download predictions CSV", table.to_csv(index=False),
                             "cardiotrace-predictions.csv", "text/csv")
        right.download_button("Download summary JSON", json.dumps(summary, indent=2),
                              "cardiotrace-summary.json", "application/json")


registry = init_page("Predict beats", "Classify one beat from an ECG image or run predictions on ECG rows from a CSV.")
source = st.radio("Data source", ["Sample labeled beats", "Sample unlabeled beats", "Upload CSV", "Upload image"],
                  horizontal=True)
is_image = source == "Upload image"
if is_image:
    st.session_state.pop("prediction", None)
    input_key, extracted = image_input()
    compare = st.checkbox("Compare all base models")
    st.caption("The sidebar model selection applies to CSVs and digital samples. Image uploads use the image model.")
    saved_image = st.session_state.get("image_prediction")
    if extracted is None or (saved_image is not None and saved_image[0] != (input_key, compare)):
        st.session_state.pop("image_prediction", None)
        saved_image = None
    if st.button("Run predictions", type="primary", disabled=extracted is None):
        st.session_state.pop("image_prediction", None)
        saved_image = None
        try:
            with st.spinner("Classifying the recovered beat…"):
                prediction = get_image_predictor().predict(extracted)
                comparison = {
                    f"Digital {MODEL_LABELS[name]}": str(get_predictor(registry, name).predict(
                        extracted.samples[None, :]
                    ).pred_names[0]) for name in MODEL_IDS
                } if compare else {}
                saved_image = st.session_state.image_prediction = ((input_key, compare), prediction, comparison)
        except (OSError, ValueError, KeyError, RuntimeError) as error:
            st.error(f"Could not run image prediction. Check that the application bundles are installed. {error}")
    if saved_image is not None:
        render_image_prediction(saved_image[1], saved_image[2], input_key, extracted.sample_count)
    st.stop()

st.session_state.pop("image_beat", None)
st.session_state.pop("image_prediction", None)
uploaded = st.file_uploader("Heartbeat CSV", type=["csv"]) if source == "Upload CSV" else None
st.caption("Use one beat per row with 187 amplitude samples at 125 Hz. A labeled CSV adds a final class from 0 to 4.")
left, right = st.columns(2)
normalize = left.checkbox("Normalize each beat to [0, 1]")
drop_invalid = right.checkbox("Skip invalid rows")
input_key = (getattr(uploaded, "file_id", None), normalize, drop_invalid)
ready = source != "Upload CSV" or uploaded is not None

prediction_source = (source, input_key)
if st.session_state.get("prediction_source") != prediction_source or not ready:
    st.session_state.pop("prediction", None)
compare = st.checkbox("Compare all base models")
if registry.active is None:
    st.error("Train and evaluate the base model bundles before running predictions.")
    st.stop()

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
                for name in MODEL_IDS:
                    comparison[MODEL_LABELS[name]] = (value.pred_names if name == selected else
                                                      get_predictor(registry, name).predict(x).pred_names)
        st.session_state.prediction = (x, frame, selected, value, comparison)
        st.session_state.prediction_source = prediction_source
    except ECGInputError as error:
        st.error(str(error))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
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
if selected == "svm_rbf" or registry.get(selected)["name"] == "svm_rbf":
    st.caption("RBF SVM uses pseudo-confidence from temperature-scaled decision scores.")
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
if frame.y is not None:
    table["True class"] = np.asarray(CLASS_NAMES)[frame.y]
for i, name in enumerate(names):
    table[f"P({name})"] = result.probs[:, i]
if comparison:
    for label, predictions in comparison.items():
        table[label] = predictions
    predicted_models = np.column_stack(list(comparison.values()))
    table["All models agree"] = (predicted_models == predicted_models[:, :1]).all(axis=1)
    st.caption(f"All base models agree on {table['All models agree'].mean():.1%} of these rows.")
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
    "model_id": selected, "beats": len(x), "class_counts": dict(zip(names, predicted_counts.tolist(), strict=True)),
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
