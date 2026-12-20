"""Class weights and SMOTE. Both take training data only."""
import numpy as np
from imblearn.over_sampling import SMOTE

from src.labels import CLASSES


def class_weights(y: np.ndarray) -> dict:
    """Square root of the balanced weight. The full weight for Q (8 beats) is in the hundreds."""
    counts = np.bincount(y, minlength=len(CLASSES))
    return {i: float(np.sqrt(len(y) / (len(CLASSES) * c))) for i, c in enumerate(counts) if c}


def smote(X: np.ndarray, rr: np.ndarray, y: np.ndarray, seed: int, target: int = 3000):
    """Raise S and F to `target` beats. Returns X, rr, y and a flag marking synthetic beats.

    Q is left alone: thousands of copies built from 8 beats would teach nothing.
    """
    counts = np.bincount(y, minlength=len(CLASSES))
    wanted = {i: target for i in (CLASSES.index("S"), CLASSES.index("F")) if counts[i] < target}
    joined, labels = SMOTE(sampling_strategy=wanted, random_state=seed).fit_resample(
        np.hstack([X, rr]), y
    )
    synthetic = np.arange(len(labels)) >= len(y)  # imblearn appends new samples at the end
    width = X.shape[1]
    return joined[:, :width].astype(np.float32), joined[:, width:].astype(np.float32), labels, synthetic
