"""Export the fitted classifiers used by the public dashboard."""

import gzip
from io import BytesIO

import joblib
import numpy as np
import torch
from onnx import TensorProto, helper, numpy_helper
from onnxmltools import convert_xgboost
from onnxmltools.convert.common.data_types import FloatTensorType as XgbTensorType
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from torch import nn

from .config import CLASSES, LENGTH, MODELS, PUBLIC
from .models_deep import DEEP_MODELS, ECGHybridCNNBiLSTM, load_deep
from .preprocessing import FEATURE_NAMES

OPSET = 17
FEATURE_COUNT = len(FEATURE_NAMES)


class NeuralProbabilities(nn.Module):
    def __init__(self, classifier):
        super().__init__()
        self.classifier = classifier

    def forward(self, signal):
        if isinstance(self.classifier, ECGHybridCNNBiLSTM):
            context, attention = self.classifier.encode(signal)
            return torch.softmax(self.classifier.head(context), dim=-1), attention.squeeze(-1)
        return torch.softmax(self.classifier(signal), dim=-1)


def export_nystroem_pipeline(pipeline):
    scaler, kernel, classifier = (step for _, step in pipeline.steps)
    # Fold the Nyström projection and logistic classifier into one matrix.
    gamma = kernel.gamma if kernel.gamma is not None else 1 / FEATURE_COUNT
    constants = {
        "mean": scaler.mean_, "scale": scaler.scale_, "centers": kernel.components_,
        "negative_gamma": -gamma, "projection": kernel.normalization_.T @ classifier.coef_.T,
        "bias": classifier.intercept_,
    }
    parameters = [numpy_helper.from_array(np.asarray(value, dtype=np.float32), name)
                  for name, value in constants.items()]
    parameters.extend([
        numpy_helper.from_array(np.array([1], dtype=np.int64), "expand_axis"),
        numpy_helper.from_array(np.array([-1], dtype=np.int64), "distance_axis"),
    ])
    steps = [
        ("Sub", ["features", "mean"], "centered"),
        ("Div", ["centered", "scale"], "standardized"),
        ("Unsqueeze", ["standardized", "expand_axis"], "expanded"),
        ("Sub", ["expanded", "centers"], "difference"),
        ("Mul", ["difference", "difference"], "squared"),
    ]
    nodes = [helper.make_node(operation, inputs, [output]) for operation, inputs, output in steps]
    nodes.extend([
        helper.make_node("ReduceSum", ["squared", "distance_axis"], ["distance"], keepdims=0),
        helper.make_node("Mul", ["distance", "negative_gamma"], ["scaled_distance"]),
        helper.make_node("Exp", ["scaled_distance"], ["rbf_scores"]),
        helper.make_node("MatMul", ["rbf_scores", "projection"], ["weighted"]),
        helper.make_node("Add", ["weighted", "bias"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=-1),
    ])
    return helper.make_model_gen_version(
        helper.make_graph(
            nodes, "ECG Nyström RBF classifier",
            [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, FEATURE_COUNT])],
            [helper.make_tensor_value_info("probabilities", TensorProto.FLOAT, [None, len(CLASSES)])],
            initializer=parameters,
        ),
        opset_imports=[helper.make_opsetid("", OPSET)],
    )


def export_feature_model(name, classifier):
    if name == "svm" and "nystroem" in classifier.named_steps:
        return export_nystroem_pipeline(classifier)
    if name == "xgb":
        booster = classifier.get_booster()
        best_iteration = getattr(classifier, "best_iteration", None)
        if best_iteration is not None:
            booster = booster[: best_iteration + 1]
        return convert_xgboost(booster, initial_types=[("features", XgbTensorType([None, FEATURE_COUNT]))])
    final = classifier.steps[-1][1] if name == "svm" else classifier
    return convert_sklearn(
        classifier, initial_types=[("features", FloatTensorType([None, FEATURE_COUNT]))],
        options={id(final): {"zipmap": False}}, target_opset=OPSET,
    )


def export_browser_models():
    public_models = PUBLIC / "models"
    public_models.mkdir(parents=True, exist_ok=True)
    for name in ("svm", "rf", "xgb"):
        classifier = joblib.load(MODELS / f"{name}.joblib")
        graph = export_feature_model(name, classifier)
        path = public_models / f"{name}.onnx.gz"
        path.write_bytes(gzip.compress(graph.SerializeToString(), compresslevel=5, mtime=0))
        print(f"Exported {path.name} ({path.stat().st_size:,} bytes).", flush=True)

    for name in DEEP_MODELS:
        model = load_deep(name, MODELS / f"{name}.pt")
        hybrid = name == "hybrid"
        filename = "hybrid_cnn_bilstm.onnx" if hybrid else f"{name}.onnx"
        encoded = BytesIO()
        # Use a fixed one-beat shape for the hybrid LSTM.
        torch.onnx.export(
            NeuralProbabilities(model).eval(), torch.zeros(1, 1, LENGTH), encoded,
            input_names=["signal"], output_names=["probabilities", "attention"] if hybrid else ["probabilities"],
            opset_version=OPSET, dynamo=False,
        )
        data = encoded.getvalue()
        (public_models / filename).write_bytes(data)
        if hybrid:
            (MODELS / filename).write_bytes(data)
        print(f"Exported {filename} ({len(data):,} bytes).", flush=True)


if __name__ == "__main__":
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    export_browser_models()
