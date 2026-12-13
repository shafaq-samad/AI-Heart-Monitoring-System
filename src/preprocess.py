"""Filter each record and cut one window around every annotated beat.

Run from the repo root: python -m src.preprocess
"""
import numpy as np
import wfdb
from scipy.signal import butter, sosfiltfilt

from src.config import FS, LEAD, PROCESSED_DIR, RAW_DIR
from src.labels import CLASSES, class_index
from src.split import ALL_RECORDS

BEFORE = 100  # samples before the R peak (0.28 s)
AFTER = 156  # samples after it (0.43 s)
WINDOW = BEFORE + AFTER
BAND = (0.5, 40.0)  # Hz
LOCAL_BEATS = 10  # past intervals used for the local RR average
RR_NAMES = ["pre_rr", "post_rr", "pre_over_local", "post_over_local"]


def bandpass(signal: np.ndarray) -> np.ndarray:
    sos = butter(3, BAND, btype="bandpass", fs=FS, output="sos")
    return sosfiltfilt(sos, signal)


def normalise(window: np.ndarray) -> np.ndarray:
    """Scale one beat by its own mean and spread, so no data set statistic is needed."""
    return (window - window.mean()) / (window.std() + 1e-8)


def rr_features(peaks: np.ndarray) -> np.ndarray:
    """Interval before and after each beat, in seconds and against the recent average."""
    rr = np.diff(peaks) / FS
    pre = np.concatenate([rr[:1], rr])
    post = np.concatenate([rr, rr[-1:]])
    local = np.array([pre[max(0, i - LOCAL_BEATS + 1) : i + 1].mean() for i in range(len(pre))])
    return np.stack([pre, post, pre / local, post / local], axis=1).astype(np.float32)


def segment(signal: np.ndarray, samples, symbols):
    """Windows, class numbers and RR features for the beats of one record."""
    beats = [(s, class_index(y)) for s, y in zip(samples, symbols)]
    beats = [(s, c) for s, c in beats if c is not None]
    peaks = np.array([s for s, _ in beats])
    labels = np.array([c for _, c in beats], dtype=np.int64)
    features = rr_features(peaks)
    # Beats too close to either end have no full window
    keep = (peaks >= BEFORE) & (peaks + AFTER <= len(signal))
    windows = np.stack([normalise(signal[p - BEFORE : p + AFTER]) for p in peaks[keep]])
    return windows.astype(np.float32), labels[keep], features[keep]


def load_record(record: int):
    path = str(RAW_DIR / str(record))
    data = wfdb.read_record(path, layout="uniform", channel_names=[LEAD])  # 114 has it second
    signal = data.signals.values[:, 0]
    notes = wfdb.read_annotations(path, annotator="atr")
    return segment(bandpass(signal), notes.sample, notes.symbol)


def main() -> None:
    parts = []
    for record in ALL_RECORDS:
        X, y, rr = load_record(record)
        parts.append((X, y, rr, np.full(len(y), record)))
    X, y, rr, records = (np.concatenate(column) for column in zip(*parts))
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(PROCESSED_DIR / "beats.npz", X=X, y=y, rr=rr, record=records)
    print(f"{len(y)} beats from {len(ALL_RECORDS)} records, window {WINDOW}")
    print("class counts:", dict(zip(CLASSES, np.bincount(y, minlength=len(CLASSES)).tolist())))


if __name__ == "__main__":
    main()
