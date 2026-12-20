"""Metrics for the imbalanced five-class problem. Accuracy is never the headline."""
import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from src.labels import CLASSES


def evaluate(y_true, y_pred) -> dict:
    ids = list(range(len(CLASSES)))
    precision, sensitivity, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=ids, average=None, zero_division=0
    )
    return {
        "macro_f1": float(f1.mean()),
        # Q has only a handful of beats once paced records are left out
        "macro_f1_nsvf": float(f1[:4].mean()),
        "accuracy": float(np.mean(np.asarray(y_true) == np.asarray(y_pred))),
        "per_class": {
            name: {
                "sensitivity": float(sensitivity[i]),
                "precision": float(precision[i]),
                "f1": float(f1[i]),
                "beats": int(support[i]),
            }
            for i, name in enumerate(CLASSES)
        },
        "confusion": confusion_matrix(y_true, y_pred, labels=ids).tolist(),
    }
