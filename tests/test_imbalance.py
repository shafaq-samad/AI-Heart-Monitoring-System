import numpy as np

from src.imbalance import class_weights, smote


def make():
    rng = np.random.default_rng(0)
    y = np.repeat([0, 1, 2, 3, 4], [200, 20, 60, 10, 8])
    return rng.normal(size=(len(y), 16)).astype(np.float32), rng.normal(size=(len(y), 4)).astype(np.float32), y


def test_smote_marks_synthetic_beats_and_keeps_the_real_ones():
    X, rr, y = make()
    X2, rr2, y2, synthetic = smote(X, rr, y, seed=1, target=100)
    np.testing.assert_array_equal(X2[~synthetic], X)
    np.testing.assert_array_equal(rr2[~synthetic], rr)
    assert np.bincount(y2).tolist() == [200, 100, 60, 100, 8]
    assert set(y2[synthetic]) == {1, 3}


def test_rarer_classes_weigh_more():
    weights = class_weights(make()[2])
    assert weights[4] > weights[1] > weights[0]
