"""Load the trained model, preprocessing values, and saved beat data."""
from pathlib import Path

import keras
import numpy as np
import streamlit as st

from src.config import MODELS_DIR, PROCESSED_DIR
from src.labels import CLASSES
from src.split import SPLITS

BEATS_PATH = PROCESSED_DIR / "beats.npz"
MODEL_PATH = MODELS_DIR / "cnn.keras"
SCALER_PATH = MODELS_DIR / "rr_scaler.npz"


def _require_file(path: Path, command: str) -> None:
    if not path.is_file():
        st.error(f"Required file is missing: {path}. Run `{command}`.")
        st.stop()


@st.cache_resource
def load_model() -> keras.Model:
    """Load and cache the saved Keras CNN."""
    _require_file(MODEL_PATH, r".\.venv\Scripts\python.exe -m src.train")
    return keras.models.load_model(MODEL_PATH)


def load_scaler() -> tuple[np.ndarray, np.ndarray]:
    """Return the training-set RR feature mean and standard deviation."""
    _require_file(SCALER_PATH, r".\.venv\Scripts\python.exe -m src.train")
    with np.load(SCALER_PATH, allow_pickle=False) as scaler:
        mean = np.asarray(scaler["mean"], dtype=np.float32)
        std = np.asarray(scaler["std"], dtype=np.float32)

    if mean.shape != (4,) or std.shape != (4,):
        raise ValueError(
            f"RR scaler must contain mean and std arrays of shape (4,), "
            f"got {mean.shape} and {std.shape}."
        )
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0):
        raise ValueError("RR scaler values must be finite and standard deviations positive.")
    return mean, std


@st.cache_data
def load_beats() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load the saved beat windows, labels, RR features, and record IDs."""
    _require_file(
        BEATS_PATH,
        r".\.venv\Scripts\python.exe -m src.download, then "
        r".\.venv\Scripts\python.exe -m src.preprocess",
    )
    with np.load(BEATS_PATH, allow_pickle=False) as beats:
        return tuple(
            np.asarray(beats[key])
            for key in ("X", "y", "rr", "record")
        )


def get_split_indices(record_ids: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """Return beat indices for each patient-wise split."""
    if record_ids is None:
        record_ids = load_beats()[3]
    record_ids = np.asarray(record_ids)
    if record_ids.ndim != 1:
        raise ValueError(f"record_ids must be one-dimensional, got shape {record_ids.shape}.")
    return {
        name: np.flatnonzero(np.isin(record_ids, records))
        for name, records in SPLITS.items()
    }
