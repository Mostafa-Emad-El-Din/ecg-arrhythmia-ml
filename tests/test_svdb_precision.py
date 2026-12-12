import numpy as np
from scripts.svdb_precision import CONFIGS, choose, contextual, decide, missing


def test_only_s_winners_can_be_demoted():
    p = np.array(
        [[0.3, 0.5, 0.2, 0, 0], [0.05, 0.55, 0.4, 0, 0], [0.1, 0.8, 0.1, 0, 0], [0.6, 0.3, 0.1, 0, 0]]
    )
    ratio = np.array([0.7, 0.95, 0.8, 0.99])
    np.testing.assert_array_equal(decide(p, ratio), p.argmax(1))
    np.testing.assert_array_equal(decide(p, ratio, 0.55, 0.8), [0, 2, 1, 0])
    np.testing.assert_array_equal(decide(p, ratio, 0.55), [0, 1, 1, 0])


def test_context_is_relative_and_missing_time_stays_missing():
    rr = np.ones((155, 5))
    rr[77, 0] = 0.5
    f = contextual(rr)
    assert f.shape == (155, 21) and f[77, 9] == 0.5
    assert np.isfinite(f).all()
    assert np.isnan(missing(rr, 26)[:, 5:]).all()


def test_validation_recall_constraint():
    p = np.tile([0.1, 0.9, 0.0, 0.0, 0.0], (102, 1))
    p[-4:, :2] = [0.4, 0.6]
    y = np.r_[np.ones(100), 0, 0]
    plan = choose(dict(rows=np.column_stack([y, y, y]), ctx=np.ones((102, 21)), **dict.fromkeys(CONFIGS, p)))
    rule = plan["rules"][plan["selected"]]
    labels = decide(p, np.ones(len(p)), rule["threshold"], rule["limit"])
    assert (labels[:100] == 1).sum() == 98 and (labels[-2:] == 0).all()
