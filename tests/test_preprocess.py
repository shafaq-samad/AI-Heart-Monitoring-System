import numpy as np

from src.preprocess import AFTER, BEFORE, WINDOW, rr_features, segment


def test_segment_skips_non_beats_and_edge_beats():
    signal = np.random.default_rng(0).normal(size=2000)
    samples = [10, 500, 600, 900, 1990]
    symbols = ["N", "N", "+", "V", "N"]
    X, y, rr = segment(signal, samples, symbols)
    assert X.shape == (2, WINDOW)
    assert y.tolist() == [0, 2]
    assert len(rr) == 2
    np.testing.assert_allclose(X.mean(axis=1), 0, atol=1e-5)


def test_window_is_centred_on_the_peak():
    signal = np.zeros(2000)
    signal[1000] = 1.0
    X, _, _ = segment(signal, [500, 1000, 1500], ["N", "N", "N"])
    assert X[1].argmax() == BEFORE
    assert BEFORE + AFTER == WINDOW


def test_rr_features():
    rr = rr_features(np.array([0, 360, 720, 900]))
    np.testing.assert_allclose(rr[:, 0], [1.0, 1.0, 1.0, 0.5])
    np.testing.assert_allclose(rr[:, 1], [1.0, 1.0, 0.5, 0.5])
    np.testing.assert_allclose(rr[3, 2], 0.5 / 0.875, rtol=1e-6)
