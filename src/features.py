"""Hand-made features for the classical models, all computed from one beat at a time.

Nothing here is fitted on the data set, so no statistic can leak between patients.
"""
import numpy as np
from scipy.stats import kurtosis, skew

from src.config import FS
from src.preprocess import BEFORE, RR_NAMES, WINDOW

QRS = slice(BEFORE - 18, BEFORE + 19)  # 50 ms each side of the R peak
P_WAVE = slice(BEFORE - 80, BEFORE - 20)
T_WAVE = slice(BEFORE + 30, BEFORE + 140)
WIDE = slice(BEFORE - 40, BEFORE + 41)  # used for the QRS width
BINS = 16  # the beat averaged into 16 equal pieces, a coarse copy of its shape

SHAPE_NAMES = [
    "qrs_max", "qrs_min", "qrs_range", "qrs_abs_mean", "qrs_width_s",
    "p_max", "p_range", "p_mean",
    "t_max", "t_min", "t_range", "t_peak_time_s",
    "max_slope", "min_slope", "skewness", "kurtosis",
] + [f"bin_{i:02d}" for i in range(BINS)]
FEATURE_NAMES = SHAPE_NAMES + RR_NAMES


def shape_features(X: np.ndarray) -> np.ndarray:
    """Shape of each normalised beat window: QRS, P and T regions, slopes and a coarse outline."""
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != WINDOW:
        raise ValueError(f"X must have shape (n, {WINDOW}), got {X.shape}.")
    qrs, p, t = X[:, QRS], X[:, P_WAVE], X[:, T_WAVE]
    slope = np.diff(X[:, WIDE], axis=1) * FS
    size = np.abs(X[:, WIDE] - np.median(X, axis=1, keepdims=True))
    width = (size > 0.5 * size.max(axis=1, keepdims=True)).sum(axis=1) / FS
    columns = [
        qrs.max(1), qrs.min(1), np.ptp(qrs, axis=1), np.abs(qrs).mean(1), width,
        p.max(1), np.ptp(p, axis=1), p.mean(1),
        t.max(1), t.min(1), np.ptp(t, axis=1), (T_WAVE.start - BEFORE + t.argmax(1)) / FS,
        slope.max(1), slope.min(1), skew(X, axis=1), kurtosis(X, axis=1),
    ]
    outline = X.reshape(len(X), BINS, WINDOW // BINS).mean(axis=2)
    return np.column_stack([*columns, outline]).astype(np.float32)


def beat_features(X: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Shape features followed by the four RR features, in the order of FEATURE_NAMES."""
    return np.hstack([shape_features(X), np.asarray(rr, dtype=np.float32)])
