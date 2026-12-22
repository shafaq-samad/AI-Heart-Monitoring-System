import numpy as np
import pytest

from src.features import FEATURE_NAMES, SHAPE_NAMES, beat_features, shape_features
from src.preprocess import BEFORE, WINDOW, normalise


def beat(width):
    t = np.arange(WINDOW) - BEFORE
    return normalise(np.exp(-0.5 * (t / width) ** 2))


def test_shapes_names_and_finite_values():
    X = np.random.default_rng(0).normal(size=(6, WINDOW))
    F = beat_features(X, np.ones((6, 4)))
    assert F.shape == (6, len(FEATURE_NAMES)) and np.isfinite(F).all()
    np.testing.assert_array_equal(F[:, -4:], 1)


def test_a_wide_beat_has_a_wider_qrs():
    width = shape_features(np.stack([beat(4), beat(12)]))[:, SHAPE_NAMES.index("qrs_width_s")]
    assert width[1] > 2 * width[0]


def test_each_beat_is_handled_alone():
    X = np.random.default_rng(1).normal(size=(5, WINDOW))
    np.testing.assert_allclose(shape_features(X)[2:3], shape_features(X[2:3]), rtol=1e-6)


def test_wrong_window_is_an_error():
    with pytest.raises(ValueError):
        shape_features(np.zeros((2, 100)))
