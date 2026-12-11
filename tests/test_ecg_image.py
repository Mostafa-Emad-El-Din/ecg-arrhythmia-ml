"""Verify image decoding, trace extraction, and the model's padded input."""

from io import BytesIO
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from src.ecgml.constants import N_SAMPLES
from src.ecgml.image import EXAMPLE_DURATION, EXAMPLE_IMAGE, MAX_IMAGE_BYTES, read_image_beat
from src.ecgml.image_prediction import ImagePredictor, reference_input
from src.ecgml.inference import ECGInputError


@pytest.fixture
def image_payloads():
    png = EXAMPLE_IMAGE.read_bytes()
    jpeg = BytesIO()
    with Image.open(BytesIO(png)) as example:
        example.save(jpeg, format="JPEG", quality=90)
    return {"PNG": png, "JPEG": jpeg.getvalue()}


@pytest.mark.parametrize("format_name", ["PNG", "JPEG"])
def test_image_beat_samples(image_payloads, format_name):
    beat = read_image_beat(image_payloads[format_name], EXAMPLE_DURATION)
    assert beat.samples.shape == (N_SAMPLES,)
    assert beat.samples.dtype == np.float32
    assert beat.sample_count == 52
    assert np.isfinite(beat.samples).all()
    np.testing.assert_array_equal(beat.samples[52:], 0)
    assert 0 <= beat.samples.min() < beat.samples.max() <= 1
    assert beat.samples.max() > 0.9


def test_image_beat_tilt_correction(image_payloads):
    rotated = read_image_beat(image_payloads["PNG"], EXAMPLE_DURATION, 4)
    default = read_image_beat(image_payloads["PNG"], EXAMPLE_DURATION)
    assert rotated.crop.size == default.crop.size
    assert rotated.sample_count == default.sample_count
    assert not np.array_equal(default.samples, rotated.samples)


def test_image_beat_validation(image_payloads):
    blank = BytesIO()
    Image.new("RGB", (400, 100), "white").save(blank, format="PNG")
    with pytest.raises(ECGInputError, match="follow one ECG trace"):
        read_image_beat(blank.getvalue(), EXAMPLE_DURATION)
    with pytest.raises(ECGInputError, match="intact PNG or JPEG"):
        read_image_beat(b"invalid", EXAMPLE_DURATION)
    with pytest.raises(ECGInputError, match="4 MiB"):
        read_image_beat(bytes(MAX_IMAGE_BYTES + 1), EXAMPLE_DURATION)
    with pytest.raises(ECGInputError, match="duration"):
        read_image_beat(image_payloads["PNG"], 3)
    with pytest.raises(ECGInputError, match="tilt correction"):
        read_image_beat(image_payloads["PNG"], EXAMPLE_DURATION, 31)


def test_image_prediction_is_inconclusive_on_disagreement(image_payloads):
    beat = read_image_beat(image_payloads["PNG"], EXAMPLE_DURATION)
    model = Mock()
    model.predict_proba.return_value = np.array([[0.01, 0.01, 0.96, 0.01, 0.01]])
    reference = Mock()
    reference.predict.return_value.pred_names = ["N"]
    predictor = ImagePredictor(model, reference)

    result = predictor.predict(beat)
    assert result.image_label == "V"
    assert result.reference_label == "N"
    assert result.estimate is None
    assert np.isnan(model.predict_proba.call_args.args[0][0, -6:]).all()
    np.testing.assert_array_equal(reference.predict.call_args.args[0][0],
                                  reference_input(beat.samples[:beat.sample_count]))

    reference.predict.return_value.pred_names = ["V"]
    assert predictor.predict(beat).estimate == "V"
