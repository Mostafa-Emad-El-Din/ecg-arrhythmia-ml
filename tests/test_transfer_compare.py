"""No raw records or network access required."""

import numpy as np
from sklearn.svm import SVC
from scripts import transfer_models as models
from scripts.transfer_compare import select_rule
from scripts.svdb_precision import decide


def test_chunked_rbf_matches_sklearn():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(125, 8))
    model = SVC(gamma="auto", C=30).fit(x, np.arange(125) % 5)
    test = rng.normal(size=(513, 8))
    np.testing.assert_allclose(models.fast_svm(model, test), model.decision_function(test), atol=1e-7)


def test_timing_uses_train_and_marks_absence(monkeypatch):
    train = np.tile(np.arange(4, dtype="f")[:, None], (1, 26))
    train[3] = np.nan
    val = train.copy()
    val[0] = 1234
    monkeypatch.setattr(models, "data", lambda part, key: train if part == "train" else val)
    z = models.timing("validation")
    assert z.shape == (4, 27)
    assert (z[-1] == 0).all() and (z[:3, -1] == 1).all()
    assert z[1, 0] == 0 and z[0, 0] == 6


def test_validation_rejects_spurious_s_without_promotions():
    p = np.array([[0.2, 0.8, 0, 0, 0], [0.1, 0.9, 0, 0, 0], [0.1, 0.9, 0, 0, 0], [0.6, 0.4, 0, 0, 0]])
    truth = np.array([1, 1, 0, 0])
    ratio = np.array([0.6, 0.7, 1.1, 1.0])
    rule = select_rule(p, truth, ratio, 0.65)
    np.testing.assert_array_equal(decide(p, ratio, **rule), truth)


def test_rule_handles_no_s_winners():
    p = np.eye(5)[[0, 0, 2]]
    ratio = np.ones(3)
    rule = select_rule(p, np.array([1, 0, 2]), ratio, 0.65)
    np.testing.assert_array_equal(decide(p, ratio, **rule), p.argmax(1))
