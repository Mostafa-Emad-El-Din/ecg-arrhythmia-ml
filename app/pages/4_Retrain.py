"""Adapt a model using labeled beats and compare new and reference holdouts."""

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import confusion, init_page, model_label, plot, sample
from src.ecgml.config import load_config
from src.ecgml.inference import ECGInputError, read_beats_csv
from src.ecgml.preprocessing import beat_minmax
from src.ecgml.retrain import TrainingJob, bundle_zip, validate_upload
from src.ecgml.transfer import restore_bundle

registry = init_page("Adapt a model", "Train on your labeled beats and compare the parent and adapted models on "
                     "two held-out sets.")
st.info("Session models are temporary. Download a model bundle to keep it.")
bases = [row["model_id"] for row in registry.list_models() if row["source"] == "base"]
if not bases:
    st.error("Retraining needs the trained base bundles and the shipped replay data.")
    st.stop()


def results_view(result: dict) -> None:
    model_id = result["model_id"]
    size = result["rows"]
    st.subheader("Before and after")
    st.caption(f"{size['upload_fit']:,} upload training rows · {size['replay']:,} replay beats · "
               f"{size['validation']:,} validation beats · {size['upload_holdout']:,} upload holdout beats · "
               f"{size['reference']:,} reference beats")
    uploaded_change = result["after"]["uploaded"]["macro_f1"] - result["before"]["uploaded"]["macro_f1"]
    baseline_n = result["before"]["reference"]["per_class"]["N"]["recall"]
    new_n = result["after"]["reference"]["per_class"]["N"]["recall"]
    verdict = "improved" if uploaded_change > 0 else "declined" if uploaded_change < 0 else "was unchanged"
    st.write(f"Macro-F1 {verdict} on the uploaded holdout ({uploaded_change:+.3f}). "
             f"Normal-beat recall on the reference set changed by {(new_n - baseline_n) * 100:+.2f} percentage points.")
    st.caption("Macro-F1 covers all five AAMI categories. A missing class contributes zero.")
    for tab, name in zip(st.tabs(["Uploaded holdout", "Reference test subset"]), ("uploaded", "reference"), strict=True):
        with tab:
            before, after = result["before"][name], result["after"][name]
            left, right = st.columns(2)
            left.metric("Parent Macro-F1", f"{before['macro_f1']:.3f}")
            right.metric("Adapted Macro-F1", f"{after['macro_f1']:.3f}",
                         f"{after['macro_f1'] - before['macro_f1']:+.3f}")
            st.dataframe(pd.DataFrame([
                {"Class": label, "Support": previous["support"], "Parent recall": previous["recall"],
                 "Adapted recall": after["per_class"][label]["recall"],
                 "Change": after["per_class"][label]["recall"] - previous["recall"]}
                for label, previous in before["per_class"].items()
            ]), hide_index=True, width="stretch")
            left, right = st.columns(2)
            with left:
                st.caption("Parent confusion matrix")
                plot(confusion(before["confusion"]), key=f"{name}_before")
            with right:
                st.caption("Adapted confusion matrix")
                plot(confusion(after["confusion"]), key=f"{name}_after")
    left, middle, right = st.columns(3)
    if left.button("Activate adapted model", type="primary"):
        registry.set_active(model_id)
        st.success("The adapted model is active in this session.")
        st.rerun()
    try:
        middle.download_button("Download model bundle", bundle_zip(registry.path(model_id)),
                               f"cardiotrace-{model_id}.zip", "application/zip")
    except (OSError, KeyError):
        middle.error("The model bundle is unavailable.")
    if right.button("Discard adapted model"):
        shutil.rmtree(registry.path(model_id))
        if registry.active == model_id:
            registry.set_active(registry.recommended)
        st.session_state.pop("prediction", None)
        del st.session_state.adaptation_result
        st.rerun()


def show_curve(curve: list) -> None:
    if curve:
        frame = pd.DataFrame(curve)
        st.dataframe(frame, width="stretch", hide_index=True)
        if frame["train_loss"].notna().any():
            chart = px.line(frame, x="epoch", y=["train_loss", "val_loss"], markers=True)
            plot(chart, key="retrain_loss", height=260)


@st.fragment(run_every=1 if "training_job" in st.session_state else None)
def monitor() -> None:
    job = st.session_state.get("training_job")
    if job is None:
        return
    status = job.status()
    state = status["state"]
    curve = status.get("curve", [])
    if state == "running":
        total = st.session_state.get("job_epochs", 5)
        st.progress(min(.95, max(.02, len(curve) / total)), text="Training on the upload and replay…")
        if st.button("Cancel training"):
            job.stop()
            st.rerun()
        show_curve(curve)
        return
    job.close()
    del st.session_state.training_job
    if state == "done":
        registry.register(registry.path(status["result"]["model_id"]))
        st.session_state.adaptation_result = status["result"]
        st.session_state.adaptation_status = "Training completed."
        st.session_state.pop("adaptation_error", None)
    else:
        messages = {"cancelled": "Training was cancelled.", "timeout": "Training reached its time limit."}
        st.session_state.adaptation_error = status.get("message", messages.get(state, "The training worker stopped."))
    st.rerun()


monitor()
if "adaptation_status" in st.session_state:
    st.success(st.session_state.pop("adaptation_status"))
if "adaptation_error" in st.session_state:
    st.warning(st.session_state.pop("adaptation_error"))

source = st.radio("Labeled source", ["Sample training CSV", "Upload labeled CSV"], horizontal=True)
file = st.file_uploader("Labeled heartbeat CSV", type=["csv"]) if source == "Upload labeled CSV" else None
normalize = st.checkbox("Normalize uploaded beats to [0, 1]")
frame = None
if file is not None or source == "Sample training CSV":
    try:
        frame = read_beats_csv(file if file is not None else sample("sample_retrain.csv"))
        counts = validate_upload(frame)
        st.dataframe(pd.DataFrame([counts], index=["Beats"]), width="content")
        rare = [label for label, count in counts.items() if 0 < count < 10]
        if rare:
            st.warning(f"Fewer than 10 examples for {', '.join(rare)}. Their estimated recall may vary widely.")
        for warning in frame.warnings:
            st.warning(warning)
    except ECGInputError as error:
        frame = None
        st.error(str(error))

with st.form("adaptation_options"):
    default = bases.index(registry.recommended) if registry.recommended in bases else 0
    left, right = st.columns(2)
    parent = left.selectbox("Base model", bases, format_func=model_label, index=default)
    mode = right.selectbox("Training mode", ["Fine-tune or warm-start", "Retrain from scratch"])
    st.caption("MLP, CNN and BiLSTM continue their weights. XGBoost adds trees. Random Forest and RBF SVM refit "
               "on merged data in both modes.")
    left, middle, right = st.columns(3)
    epochs = left.number_input("Deep model epochs", 1, 15, 5)
    replay = middle.number_input("Replay beats per upload training beat", .25, 5.0, 2.0, step=.25)
    seed = right.number_input("Random seed", 0, 2**32 - 1, 42)
    weighted = st.checkbox("Use class weighting", value=True)
    start = st.form_submit_button("Start training", type="primary", disabled=frame is None or
                                  "training_job" in st.session_state)
if start and frame is not None:
    if normalize:
        frame.X = beat_minmax(frame.X)
    options = {"mode": "fine_tune" if mode.startswith("Fine") else "scratch", "epochs": int(epochs),
               "replay": float(replay), "seed": int(seed), "weighted": weighted}
    try:
        st.session_state.training_job = TrainingJob(registry.user_root, frame, parent, options,
                                                    timeout=load_config()["retrain"]["timeout"])
        st.session_state.job_epochs = int(epochs)
        st.rerun()
    except (OSError, ValueError) as error:
        st.error(f"Could not start training. {error}")

if "adaptation_result" in st.session_state:
    result = st.session_state.adaptation_result
    if "training_job" not in st.session_state:
        show_curve(result["training_history"].get("curve", []))
    results_view(result)

with st.expander("Restore a downloaded model bundle"):
    st.caption("Restore a CardioTrace bundle signed by this deployment. Model files can be unsafe if modified.")
    restore = st.file_uploader("Signed CardioTrace bundle", type=["zip"])
    trust = st.checkbox("I trust this file")
    if st.button("Restore and activate", disabled=restore is None or not trust):
        try:
            model_id = restore_bundle(restore.getvalue(), registry.user_root)
            registry.register(registry.path(model_id))
            registry.set_active(model_id)
            st.session_state.adaptation_status = "The restored model is active in this session."
            st.rerun()
        except (ValueError, OSError, KeyError) as error:
            st.error(str(error))
