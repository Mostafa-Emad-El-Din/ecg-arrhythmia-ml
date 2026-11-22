import numpy as np
import torch
from torch import nn
from torch.nn.functional import interpolate


def compute_saliency(model, signal, target):
    beat = torch.as_tensor(signal.copy()).reshape(1, 1, -1).requires_grad_()
    layers = [layer for layer in model.modules() if isinstance(layer, nn.Conv1d)]
    activation = []
    # Use the final main-path convolution for the residual network.
    layer = model.cnn[-1].features[1] if hasattr(model, "cnn") else (layers[-1] if layers else None)
    if layer is None:
        gradients = torch.autograd.grad(model(beat)[0, target], beat)[0]
        return scale(gradients.detach().abs().numpy().ravel()), "Input saliency"

    handle = layer.register_forward_hook(lambda _, __, output: activation.append(output))
    try:
        logit = model(beat)[0, target]
        gradients = torch.autograd.grad(logit, activation[0])[0]
        cam = (gradients.mean(dim=-1, keepdim=True) * activation[0]).sum(dim=1, keepdim=True).relu()
        cam = interpolate(cam, size=beat.shape[-1], mode="linear", align_corners=False)
        return scale(cam.detach().numpy().ravel()), "Grad-CAM"
    finally:
        handle.remove()


def scale(values):
    values = values - values.min()
    return (values / max(float(np.max(values)), 1e-8)).tolist()
