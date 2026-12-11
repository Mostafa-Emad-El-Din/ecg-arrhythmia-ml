"""Digitize a single ECG beat from a cropped PNG or JPEG."""

import io
import math
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

from src.config import SAMPLE_RATE

from .config import ROOT
from .constants import N_SAMPLES
from .inference import ECGInputError

EXAMPLE_IMAGE = ROOT / "web" / "public" / "samples" / "sample_ecg_strip.png"
EXAMPLE_DURATION = 0.416
MIN_DURATION = 0.2
MAX_DURATION = N_SAMPLES / SAMPLE_RATE
MAX_IMAGE_MIB = 4
MAX_IMAGE_BYTES = MAX_IMAGE_MIB * 1024**2
MAX_IMAGE_PIXELS = 16_000_000
_UNREADABLE = "Could not follow one ECG trace. Crop a single dark beat on a light background."


@dataclass
class ImageBeat:
    samples: np.ndarray
    sample_count: int
    crop: Image.Image


def read_image_beat(content: bytes, duration_s: float, rotation_deg: float = 0) -> ImageBeat:
    """Read one trace, sample it at 125 Hz, and pad it to the model input width."""
    if not math.isfinite(duration_s) or not MIN_DURATION <= duration_s <= MAX_DURATION:
        raise ECGInputError(f"Enter a crop duration between {MIN_DURATION} and {MAX_DURATION} seconds.")
    if not math.isfinite(rotation_deg) or abs(rotation_deg) > 30:
        raise ECGInputError("Use a tilt correction between -30 and 30 degrees.")
    if len(content) > MAX_IMAGE_BYTES:
        raise ECGInputError(f"Choose an image no larger than {MAX_IMAGE_MIB} MiB.")
    crop = _open_crop(content, rotation_deg)
    sample_count = math.floor(duration_s * SAMPLE_RATE + 0.5)
    width, height = crop.size
    if width < sample_count or height < 24:
        raise ECGInputError("Use a larger crop with a clear ECG trace.")

    # Keep the legacy dashboard's luminance, contrast, and trace-following rules.
    pixels = np.asarray(crop, dtype=np.float64)
    luma = pixels @ np.array((0.299, 0.587, 0.114))
    background = np.sort(luma[::max(1, height // 32), ::max(1, width // 64)], axis=None)
    contrast_threshold = np.clip((background[int(len(background) * 0.85)] - background[0]) * 0.32, 35, 95)
    local_background = np.sort(luma, axis=0)[int(height * 0.9)]
    contrast = local_background - luma
    trace = _follow_trace(contrast, contrast_threshold, sample_count)

    minimum = trace.min()
    amplitude = trace.max() - minimum
    if amplitude < max(6, height * 0.04):
        raise ECGInputError(_UNREADABLE)
    positions = np.arange(sample_count) * (len(trace) - 1) / (duration_s * SAMPLE_RATE)
    beat = np.zeros(N_SAMPLES, dtype=np.float32)
    beat[:sample_count] = (np.interp(positions, np.arange(len(trace)), trace) - minimum) / amplitude
    return ImageBeat(beat, sample_count, crop)


def _open_crop(content: bytes, rotation_deg: float) -> Image.Image:
    try:
        with Image.open(io.BytesIO(content), formats=("PNG", "JPEG")) as image:
            if image.width * image.height > MAX_IMAGE_PIXELS:
                raise ECGInputError("Use an ECG image with at most 16 megapixels.")
            if getattr(image, "is_animated", False):
                raise ECGInputError("Choose a single-frame PNG or JPEG image.")
            rgba = ImageOps.exif_transpose(image).convert("RGBA")
    except Image.DecompressionBombError as error:
        raise ECGInputError("Use an ECG image with at most 16 megapixels.") from error
    except ECGInputError:
        raise
    except (OSError, SyntaxError, ValueError) as error:
        raise ECGInputError("Could not open this image. Choose an intact PNG or JPEG.") from error

    crop = Image.new("RGB", rgba.size, "white")
    crop.paste(rgba, mask=rgba.getchannel("A"))
    crop.thumbnail((1200, 480), Image.Resampling.BILINEAR)
    if rotation_deg:
        crop = crop.rotate(rotation_deg, resample=Image.Resampling.NEAREST, fillcolor="white")
    return crop


def _follow_trace(contrast: np.ndarray, threshold: float, sample_count: int) -> np.ndarray:
    height, width = contrast.shape
    vertical = np.arange(height - 1, -1, -1)
    max_bar_height = max(8, int(height * 0.65))
    columns = np.full(width, np.nan)
    previous = None
    for x, values in enumerate(contrast.T):
        edges = np.flatnonzero(np.diff(values >= threshold, prepend=False, append=False))
        best = -math.inf
        for start, end in edges.reshape(-1, 2):
            if end - start > max_bar_height:
                continue
            weights = values[start:end]
            center = float(np.average(vertical[start:end], weights=weights))
            proximity = abs(center - previous) * 1.5 if previous is not None else 0
            score = float(weights.sum()) - proximity
            if score > best:
                columns[x], best = center, score
        if np.isfinite(columns[x]):
            previous = columns[x]

    observed = np.flatnonzero(np.isfinite(columns))
    if not len(observed):
        raise ECGInputError(_UNREADABLE)
    first, last = observed[0], observed[-1]
    active_width = last - first + 1
    if active_width < max(20, sample_count * 0.4) or len(observed) < active_width * 0.5:
        raise ECGInputError(_UNREADABLE)
    return np.interp(np.arange(first, last + 1), observed, columns[observed])
