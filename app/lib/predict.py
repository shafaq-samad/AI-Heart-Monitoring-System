"""Prediction helpers using the exact CNN training-time inputs."""
from time import perf_counter

import keras
import numpy as np

from src.labels import CLASSES
from src.preprocess import RR_NAMES, WINDOW

from .model_io import load_model, load_scaler

PREDICTION_BATCH_SIZE = 256


def _prepare_inputs(
    X: np.ndarray,
    rr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    signals = np.asarray(X, dtype=np.float32)
    if signals.ndim == 1 and signals.shape == (WINDOW,):
        signals = signals[None, :]
    elif signals.ndim == 2 and signals.shape == (WINDOW, 1):
        signals = signals[None, :, :]
    elif signals.ndim == 2 and signals.shape[1] == WINDOW:
        signals = signals[..., None]
    elif signals.ndim == 3 and signals.shape[1:] == (WINDOW, 1):
        pass
    else:
        raise ValueError(
            f"X must have shape (n, {WINDOW}), (n, {WINDOW}, 1), "
            f"({WINDOW},), or ({WINDOW}, 1); got {signals.shape}."
        )

    features = np.asarray(rr, dtype=np.float32)
    if features.ndim == 1 and features.shape == (len(RR_NAMES),):
        features = features[None, :]
    if features.ndim != 2 or features.shape[1] != len(RR_NAMES):
        raise ValueError(
            f"rr must have shape (n, {len(RR_NAMES)}) or "
            f"({len(RR_NAMES)},); got {features.shape}."
        )
    if len(signals) != len(features):
        raise ValueError(
            f"X and rr must contain the same number of beats, "
            f"got {len(signals)} and {len(features)}."
        )
    if len(signals) == 0:
        raise ValueError("At least one beat is required for prediction.")
    if not np.isfinite(signals).all() or not np.isfinite(features).all():
        raise ValueError("X and rr must contain only finite values.")

    mean, std = load_scaler()
    scaled_features = (features - mean) / std
    return signals.reshape(len(signals), WINDOW, 1), scaled_features


def _predict_with_model(
    model: keras.Model,
    X: np.ndarray,
    rr: np.ndarray,
) -> dict:
    """Predict normalized beat windows with raw RR features in seconds."""
    signals, scaled_rr = _prepare_inputs(X, rr)
    probabilities = np.asarray(
        model.predict(
            [signals, scaled_rr],
            batch_size=PREDICTION_BATCH_SIZE,
            verbose=0,
        )
    )
    expected_shape = (len(signals), len(CLASSES))
    if probabilities.shape != expected_shape:
        raise ValueError(
            f"Model returned probabilities with shape {probabilities.shape}; "
            f"expected {expected_shape}."
        )
    predicted_index = probabilities.argmax(axis=1)
    return {
        "probabilities": probabilities,
        "predicted_index": predicted_index,
        "predicted_class": np.asarray(CLASSES)[predicted_index],
        "confidence": probabilities[np.arange(len(predicted_index)), predicted_index],
    }


def predict_beats(X: np.ndarray, rr: np.ndarray) -> dict:
    """Predict beats using the cached trained model."""
    return _predict_with_model(load_model(), X, rr)


def time_per_beat_ms(
    model: keras.Model,
    X: np.ndarray,
    rr: np.ndarray,
    n: int = 500,
) -> float:
    """Measure average batched model prediction time per available beat."""
    if n < 1:
        raise ValueError(f"n must be at least 1, got {n}.")
    signals, scaled_rr = _prepare_inputs(X, rr)
    count = min(int(n), len(signals))
    model.predict(
        [signals[: min(count, 32)], scaled_rr[: min(count, 32)]],
        batch_size=PREDICTION_BATCH_SIZE,
        verbose=0,
    )
    start = perf_counter()
    model.predict(
        [signals[:count], scaled_rr[:count]],
        batch_size=PREDICTION_BATCH_SIZE,
        verbose=0,
    )
    return (perf_counter() - start) * 1000 / count
