import numpy as np
import pandas as pd
import pytest

from src.config import LENGTH
from src.retrain import validate_labeled_csv


def test_labeled_csv_validation():
    values = np.column_stack([np.zeros((10, LENGTH)), np.arange(10) % 5])
    x, y = validate_labeled_csv(pd.DataFrame(values))
    assert x.shape == (10, LENGTH)
    assert y.shape == (10,)
    values[0, -1] = 0.5
    with pytest.raises(ValueError, match="integers"):
        validate_labeled_csv(pd.DataFrame(values))
