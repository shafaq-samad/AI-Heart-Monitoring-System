import json

import numpy as np
import pytest

from src.config import FS
from src.preprocess import WINDOW, bandpass
from src.robustness import FILLS, PATIENT_PATH, add_noise, drop_signal, patient_rows
from src.split import TEST


def beats(n=20):
    return np.random.default_rng(0).normal(size=(n, WINDOW)).astype(np.float32)


@pytest.mark.parametrize("snr", [20, 0])
def test_noise_has_the_requested_level(snr):
    signal = np.sin(2 * np.pi * 5 * np.arange(60 * FS) / FS)
    noise = add_noise(signal, snr, np.random.default_rng(0)) - signal
    measured = 10 * np.log10(np.var(bandpass(signal)) / np.var(noise))
    assert measured == pytest.approx(snr, abs=0.3)


@pytest.mark.parametrize("fill", FILLS)
def test_gaps_change_the_beats_but_keep_them_normalised(fill):
    X = beats()
    before = X.copy()
    out = drop_signal(X, 0.3, fill, np.random.default_rng(0))
    np.testing.assert_array_equal(X, before)
    assert out.shape == X.shape and not np.allclose(out, X)
    np.testing.assert_allclose(out.mean(axis=1), 0, atol=1e-5)
    np.testing.assert_allclose(out.std(axis=1), 1, atol=1e-3)


def test_interpolating_a_straight_line_changes_nothing():
    line = np.linspace(-1, 1, WINDOW)[None, :]
    line = (line - line.mean()) / line.std()
    np.testing.assert_allclose(drop_signal(line, 0.3, "interpolate", np.random.default_rng(0)), line, atol=1e-5)


def test_impossible_gap_and_fill_are_errors():
    with pytest.raises(ValueError):
        drop_signal(beats(), 1.0, "flat", np.random.default_rng(0))
    with pytest.raises(ValueError):
        drop_signal(beats(), 0.1, "guess", np.random.default_rng(0))


def test_patient_rows_leave_out_missing_classes():
    rows = patient_rows(np.array([1, 1, 2, 2]), np.array([0, 2, 0, 0]), np.array([0, 0, 0, 0]))
    assert rows[0]["sensitivity"]["V"] == 0 and rows[0]["accuracy"] == 0.5
    assert rows[1]["sensitivity"]["V"] is None and rows[1]["macro_f1_present"] == 1


@pytest.mark.skipif(not PATIENT_PATH.is_file(), reason="run src.robustness first")
def test_every_test_patient_has_a_row():
    for rows in json.loads(PATIENT_PATH.read_text()).values():
        assert [r["record"] for r in rows] == sorted(TEST)
        assert sum(r["beats"] for r in rows) == 49_691
