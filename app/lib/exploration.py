"""Pure helpers for exploring processed MIT-BIH beat data."""
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.labels import CLASSES


def _validated_labels_records(
    y: np.ndarray,
    record: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    labels = np.asarray(y)
    records = np.asarray(record)
    if labels.ndim != 1 or records.ndim != 1:
        raise ValueError("y and record must both be one-dimensional arrays.")
    if len(labels) != len(records):
        raise ValueError("y and record must have the same number of entries.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must contain integer class indices.")
    if labels.size and (np.min(labels) < 0 or np.max(labels) >= len(CLASSES)):
        raise ValueError(f"y values must be class indices from 0 to {len(CLASSES) - 1}.")
    return labels, records


def class_counts_by_split(
    y: np.ndarray,
    record: np.ndarray,
    splits: Mapping[str, object],
) -> pd.DataFrame:
    """Count AAMI classes and beats in each record-wise split."""
    labels, records = _validated_labels_records(y, record)
    columns = [*CLASSES, "total"]
    rows = []
    split_names = []
    for split_name, split_records in splits.items():
        in_split = np.isin(records, split_records)
        row = {
            class_name: int(np.count_nonzero(in_split & (labels == class_index)))
            for class_index, class_name in enumerate(CLASSES)
        }
        row["total"] = int(np.count_nonzero(in_split))
        rows.append(row)
        split_names.append(split_name)
    return pd.DataFrame(
        rows,
        index=pd.Index(split_names, name="split"),
        columns=columns,
    )


def class_counts_by_record(y: np.ndarray, record: np.ndarray) -> pd.DataFrame:
    """Count AAMI classes per record and include V and S percentages."""
    labels, records = _validated_labels_records(y, record)
    counts = pd.DataFrame({"record": np.unique(records)})
    for class_index, class_name in enumerate(CLASSES):
        counts[class_name] = [
            int(np.count_nonzero((records == record_id) & (labels == class_index)))
            for record_id in counts["record"]
        ]
    counts["total"] = counts[CLASSES].sum(axis=1)
    totals = counts["total"].to_numpy(dtype=float)
    for class_name in ("V", "S"):
        counts[f"{class_name} (%)"] = np.divide(
            counts[class_name].to_numpy(dtype=float) * 100,
            totals,
            out=np.zeros(len(counts), dtype=float),
            where=totals != 0,
        )
    return counts


def example_beats(
    X: np.ndarray,
    y: np.ndarray,
    n_per_class: int = 3,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return up to n_per_class deterministic examples for each present class."""
    signals = np.asarray(X)
    labels = np.asarray(y)
    if signals.ndim < 2:
        raise ValueError("X must contain a batch dimension and beat samples.")
    if labels.ndim != 1 or len(labels) != len(signals):
        raise ValueError("y must be one-dimensional and match the number of beats in X.")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("y must contain integer class indices.")
    if labels.size and (np.min(labels) < 0 or np.max(labels) >= len(CLASSES)):
        raise ValueError(f"y values must be class indices from 0 to {len(CLASSES) - 1}.")
    if n_per_class < 0:
        raise ValueError("n_per_class must be zero or greater.")

    rng = np.random.default_rng(seed)
    examples = {}
    for class_index, class_name in enumerate(CLASSES):
        indices = np.flatnonzero(labels == class_index)
        if not len(indices):
            continue
        selected = np.sort(
            rng.choice(indices, size=min(n_per_class, len(indices)), replace=False)
        )
        examples[class_name] = signals[selected]
    return examples


def split_overlap(
    record: np.ndarray,
    splits: Mapping[str, object],
) -> dict[int, list[str]]:
    """Return present record IDs assigned to more than one split."""
    records = np.asarray(record)
    if records.ndim != 1:
        raise ValueError("record must be a one-dimensional array.")
    present_records = set(records.tolist())
    memberships: dict[int, list[str]] = {}
    for split_name, split_records in splits.items():
        for record_id in set(np.asarray(split_records).reshape(-1).tolist()):
            if record_id in present_records:
                memberships.setdefault(int(record_id), []).append(split_name)
    return {
        record_id: split_names
        for record_id, split_names in memberships.items()
        if len(split_names) > 1
    }


def imbalance_ratio(counts: Mapping[str, object] | pd.Series | np.ndarray) -> dict[str, float]:
    """Return majority-to-class ratios, using infinity for absent classes."""
    if isinstance(counts, pd.DataFrame):
        if len(counts) != 1:
            raise ValueError("counts DataFrame must contain exactly one row.")
        counts = counts.iloc[0]
    if isinstance(counts, pd.Series):
        values = np.asarray([counts.get(name, 0) for name in CLASSES], dtype=float)
    elif isinstance(counts, Mapping):
        values = np.asarray([counts.get(name, 0) for name in CLASSES], dtype=float)
    else:
        values = np.asarray(counts, dtype=float)
    if values.shape != (len(CLASSES),):
        raise ValueError(f"counts must contain {len(CLASSES)} class values.")
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("counts must be finite and non-negative.")
    majority = float(np.max(values))
    if majority == 0:
        return {class_name: 1.0 for class_name in CLASSES}
    return {
        class_name: float(majority / count) if count else float("inf")
        for class_name, count in zip(CLASSES, values)
    }
