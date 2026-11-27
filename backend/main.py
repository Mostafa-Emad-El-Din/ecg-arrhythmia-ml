import hmac
import io
import json
import os
from contextlib import asynccontextmanager
from threading import Lock
from time import perf_counter
from typing import Annotated

import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.config import CLASSES, LENGTH, MODEL_NAMES, MODELS, REPORTS, normalize
from src.data_loader import read_numeric_csv
from src.evaluate import load_classifier, model_path, probabilities
from src.explainability import compute_saliency
from src.models_deep import load_deep
from src.preprocessing import denoise_ecg_wavelet
from src.retrain import retrain_hybrid_model, validate_labeled_csv

from .schemas import CheckpointRequest, ModelName, PredictionRequest

MAX_UPLOAD = 4 * 1024 * 1024
models = {}
model_lock = Lock()
retrain_lock = Lock()
active_checkpoint = "hybrid"


@asynccontextmanager
async def lifespan(_app):
    global active_checkpoint
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    with model_lock:
        models.clear()
        models.update({name: load_classifier(name) for name in MODEL_NAMES if model_path(name).is_file()})
        active_checkpoint = "hybrid"
    yield


app = FastAPI(title="ECG Research API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv("ALLOWED_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(","),
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Retrain-Key"],
)


def get_model(name):
    model = models.get(name)
    if model is None:
        raise HTTPException(503, detail=f"{name} checkpoint is missing. Train the models first.")
    return model


def read_csv(file, columns, max_rows):
    raw = file.file.read(MAX_UPLOAD + 1)
    if len(raw) > MAX_UPLOAD:
        raise HTTPException(413, detail="CSV exceeds the 4 MiB upload limit.")
    try:
        if b"\x00" in raw:
            raise ValueError("Unexpected null byte.")
        csv = read_numeric_csv(io.BytesIO(raw), nrows=max_rows + 1)
        if csv.shape[1] != columns or not 1 <= len(csv) <= max_rows or not np.isfinite(csv.to_numpy()).all():
            raise ValueError()
    except (pd.errors.ParserError, ValueError, UnicodeError) as error:
        raise HTTPException(422, detail=f"Expected up to {max_rows} complete numeric rows of {columns} columns.") from error
    return csv


def require_retraining_key(key):
    expected = os.getenv("RETRAIN_API_KEY")
    if not expected:
        raise HTTPException(503, detail="Retraining is disabled. Configure RETRAIN_API_KEY on the API server.")
    if not hmac.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(401, detail="An authorized experiment key is required.")


@app.get("/api/health")
def health():
    with model_lock:
        return {"models": sorted(models), "device": "cpu", "checkpoint": active_checkpoint,
                "retraining": bool(os.getenv("RETRAIN_API_KEY"))}


@app.post("/api/predict")
def predict(body: PredictionRequest):
    try:
        beat = np.asarray([body.signal], np.float32)
        beat = denoise_ecg_wavelet(beat) if body.denoise else beat
        started = perf_counter()
        with model_lock:
            model = get_model(body.model_name)
            predicted = probabilities(model, beat)[0]
            latency = (perf_counter() - started) * 1000
            label = int(predicted.argmax())
            saliency, method = (None, None)
            if body.include_saliency and isinstance(model, torch.nn.Module):
                saliency, method = compute_saliency(model, normalize(beat)[0], label)
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error
    return {"label": label, "probabilities": predicted.tolist(), "latencyMs": latency,
            "saliency": saliency, "attribution": method, "waveform": beat[0].tolist()}


@app.post("/api/predict-batch")
def batch_predict(file: Annotated[UploadFile, File()], model_name: Annotated[ModelName, Form()] = "hybrid",
                  denoise: Annotated[bool, Form()] = False):
    beats = read_csv(file, LENGTH, 1000).to_numpy()
    if denoise:
        beats = denoise_ecg_wavelet(beats)
    started = perf_counter()
    with model_lock:
        predicted = probabilities(get_model(model_name), beats)
    elapsed = (perf_counter() - started) * 1000
    labels = predicted.argmax(1)
    return {"predictions": [{"label": int(label), "probabilities": prob.tolist(), "latencyMs": elapsed / len(beats)}
                            for label, prob in zip(labels, predicted)],
            "counts": dict(zip(CLASSES, np.bincount(labels, minlength=5).tolist())), "latencyMs": elapsed}


@app.get("/api/benchmarks")
def benchmarks():
    path = REPORTS / "benchmark_results.json"
    if not path.is_file():
        raise HTTPException(404, detail="Run the evaluation pipeline to generate results.")
    return json.loads(path.read_text(encoding="utf-8"))


@app.post("/api/retrain")
def retrain(
    file: Annotated[UploadFile, File()],
    epochs: Annotated[int, Form(ge=1, le=5)] = 3,
    lr: Annotated[float, Form(ge=0.000001, le=0.01)] = 0.0003,
    freeze_cnn: Annotated[bool, Form()] = True,
    x_retrain_key: Annotated[str | None, Header()] = None,
):
    require_retraining_key(x_retrain_key)
    dataset = read_csv(file, LENGTH + 1, 2000)
    try:
        validate_labeled_csv(dataset)
        with model_lock:
            get_model("hybrid")
            checkpoint = MODELS / f"{active_checkpoint}.pt"
        if not retrain_lock.acquire(blocking=False):
            raise HTTPException(409, detail="Another experiment is already running.")
        try:
            return retrain_hybrid_model(dataset, checkpoint, epochs, lr, freeze_cnn)
        finally:
            retrain_lock.release()
    except ValueError as error:
        raise HTTPException(422, detail=str(error)) from error
    except FileNotFoundError as error:
        raise HTTPException(503, detail="The API requires the training dataset and hybrid checkpoint.") from error


@app.post("/api/activate-checkpoint")
def activate(body: CheckpointRequest, x_retrain_key: Annotated[str | None, Header()] = None):
    global active_checkpoint
    require_retraining_key(x_retrain_key)
    path = MODELS / f"{body.checkpoint_id}.pt"
    if not path.is_file():
        raise HTTPException(404, detail="Checkpoint not found.")
    replacement = load_deep("hybrid", path)
    with model_lock:
        models["hybrid"] = replacement
        active_checkpoint = body.checkpoint_id
    return {"checkpointId": body.checkpoint_id}
