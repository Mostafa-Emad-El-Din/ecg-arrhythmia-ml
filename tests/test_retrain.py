from io import BytesIO

import numpy as np
import pandas as pd
import pytest

from src.config import LENGTH
from src.data_loader import read_numeric_csv
from src.retrain import validate_labeled_csv


def test_labeled_csv_validation():
    values = np.column_stack([np.zeros((10, LENGTH)), np.arange(10) % 5])
    x, y = validate_labeled_csv(pd.DataFrame(values))
    assert x.shape == (10, LENGTH)
    assert y.shape == (10,)
    values[0, -1] = 0.5
    with pytest.raises(ValueError, match="integers"):
        validate_labeled_csv(pd.DataFrame(values))


def test_fractional_label_survives_csv_parsing():
    row = ",".join(["0"] * LENGTH + ["1.00000001"])
    frame = read_numeric_csv(BytesIO(("\n".join([row] * 10)).encode()))
    with pytest.raises(ValueError, match="integers"):
        validate_labeled_csv(frame)
