"""CSV and partition contracts exercised without the original dataset."""

from io import BytesIO

import numpy as np
import pytest

from src.ecgml.data import counts, duplicate_summary, load_mitbih, load_training, stratified_split
from src.ecgml.inference import ECGInputError, read_beats_csv


@pytest.fixture
def beats():
    rng = np.random.default_rng(42)
    labels = np.repeat(np.arange(5), 60)
    samples = rng.uniform(0, .035, (len(labels), 187)).astype(np.float32)
    grid = np.arange(187)
    samples += np.exp(-((grid[None, :] - 12 - 8 * labels[:, None]) / 3) ** 2).astype(np.float32)
    samples[:, 140:] = 0
    return samples.clip(0, 1), labels


def csv_bytes(data):
    result = BytesIO()
    np.savetxt(result, data, delimiter=",", fmt="%.9g")
    return result.getvalue()


def test_raw_loader_and_stratification(tmp_path, beats):
    x, y = beats
    path = tmp_path / "fixture.csv"
    path.write_bytes(csv_bytes(np.column_stack([x, y])))
    loaded_x, loaded_y = load_mitbih(path)
    np.testing.assert_array_equal(x, loaded_x)
    np.testing.assert_array_equal(y, loaded_y)
    train, val, ty, vy = stratified_split(x, y)
    assert len(train) == 240 and len(val) == 60
    assert list(counts(ty).values()) == [48] * 5
    assert list(counts(vy).values()) == [12] * 5
    assert duplicate_summary(train, val)["test_rows_also_in_train"] == 0
    with pytest.raises(ValueError, match="Training requires"):
        load_training(tmp_path / "mitbih_test.csv")


def test_csv_uploads(beats):
    x, y = beats
    payload = csv_bytes(np.column_stack([x, y]))
    header = ",".join([f"sample_{i}" for i in range(187)] + ["label"]).encode()
    frame = read_beats_csv(header + b"\n" + payload)
    np.testing.assert_array_equal(frame.y, y)
    assert frame.row_numbers[0] == 2
    assert read_beats_csv(csv_bytes(x)).y is None

    bad = b"nan," + payload.split(b",", 1)[1]
    with pytest.raises(ECGInputError, match="finite"):
        read_beats_csv(bad)
    assert len(read_beats_csv(bad, drop_invalid=True).X) == len(y) - 1

    bad = np.column_stack([x[:1], [5]])
    with pytest.raises(ECGInputError, match="label"):
        read_beats_csv(csv_bytes(bad))
    with pytest.raises(ECGInputError, match="columns"):
        read_beats_csv(b"0,1,2")
    with pytest.raises(ECGInputError, match="No valid"):
        read_beats_csv(b"\n")
