"""CSV input and export helpers for single-beat ECG predictions.

Upload CSV format:
- One row per beat.
- 256 ordered signal columns named s0 through s255.
- Required pre_rr and post_rr columns, in seconds.
- Optional pre_over_local and post_over_local columns. If either is missing,
  the missing ratio is computed from the file's row order using the training
  definition: local is the mean of the current and up to nine preceding
  usable pre_rr values, then pre_rr/local and post_rr/local are formed. Rows must be
  consecutive beats from one record when ratios are computed.
- Optional beat_id, record, and label columns (label is N, S, V, F, or Q).
  An optional timestamp column is ignored.

Each accepted beat is normalized with the training-time per-beat formula
(x - mean(x)) / (std(x) + 1e-8). This is effectively idempotent for a beat
already normalized by the project. The training 0.5-40 Hz band-pass is NOT
applied to uploaded beats; this is a documented preprocessing limitation.

Dropped-row and exported beat_number values use one-based data-row numbers,
excluding the header. ValidationResult.kept_rows uses zero-based indexes into
those data rows.
"""
import csv
import io
from dataclasses import dataclass, field
from os import PathLike
from pathlib import Path
from typing import BinaryIO, TextIO

import numpy as np
import pandas as pd

CLASSES = ["N", "S", "V", "F", "Q"]
SIGNAL_COLUMNS = [f"s{index}" for index in range(256)]
RR_COLUMNS = ["pre_rr", "post_rr"]
RATIO_COLUMNS = ["pre_over_local", "post_over_local"]
MAX_DROP_FRACTION = 0.2
MAX_RR_SECONDS = 5
MAX_RATIO = 100
MAX_SIGNAL = 1e6
NORMALISE_EPSILON = 1e-8


@dataclass
class ValidationResult:
    """Parsed and normalized upload rows with row-level diagnostics."""

    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    X: np.ndarray = field(default_factory=lambda: np.empty((0, 256), dtype=np.float64))
    rr: np.ndarray = field(default_factory=lambda: np.empty((0, 4), dtype=np.float64))
    labels: np.ndarray | None = None
    kept_rows: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    dropped: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(columns=["original_row", "reason"])
    )
    n_rows_in: int = 0
    n_rows_kept: int = 0


def _failure(
    message: str,
    n_rows_in: int = 0,
    warnings: list[str] | None = None,
) -> ValidationResult:
    return ValidationResult(
        ok=False,
        errors=[message],
        warnings=[] if warnings is None else warnings,
        n_rows_in=n_rows_in,
    )


def _read_source(
    source: str | PathLike[str] | bytes | bytearray | BinaryIO | TextIO,
    max_bytes: int,
) -> tuple[str | None, str | None]:
    try:
        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        elif isinstance(source, (str, PathLike)):
            path = Path(source)
            if not path.is_file():
                return None, f"CSV file was not found: {path}."
            if path.stat().st_size > max_bytes:
                return None, f"CSV file is larger than the {max_bytes:,}-byte limit."
            with path.open("rb") as input_file:
                raw = input_file.read(max_bytes + 1)
            if len(raw) > max_bytes:
                return None, f"CSV file is larger than the {max_bytes:,}-byte limit."
        elif hasattr(source, "read"):
            content = source.read(max_bytes + 1)
            if isinstance(content, str):
                text = content
                size = len(text.encode("utf-8"))
                if size > max_bytes:
                    return None, f"CSV file is larger than the {max_bytes:,}-byte limit."
                return text, None
            if not isinstance(content, (bytes, bytearray)):
                return None, "The uploaded file did not provide text or bytes."
            raw = bytes(content)
        else:
            return None, "Choose a CSV file, file path, or CSV bytes."
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return None, f"Could not read the CSV input: {error}."

    if len(raw) > max_bytes:
        return None, f"CSV file is larger than the {max_bytes:,}-byte limit."
    try:
        return raw.decode("utf-8-sig"), None
    except UnicodeDecodeError:
        return None, "CSV file must be readable UTF-8 text."


def _compute_ratios(pre_rr: np.ndarray, post_rr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute training-style local RR ratios in existing file row order.

    Unusable pre_rr values are left out of the local average, so one bad row
    does not take the nine rows after it down as well.
    """
    usable = np.isfinite(pre_rr) & (pre_rr > 0) & (pre_rr <= MAX_RR_SECONDS)
    pre_ratio = np.full(len(pre_rr), np.nan, dtype=np.float64)
    post_ratio = np.full(len(pre_rr), np.nan, dtype=np.float64)
    for index in range(len(pre_rr)):
        start = max(0, index - 9)
        if not usable[index] or not np.isfinite(post_rr[index]):
            continue
        local = float(np.mean(pre_rr[start : index + 1][usable[start : index + 1]]))
        pre_ratio[index] = pre_rr[index] / local
        post_ratio[index] = post_rr[index] / local
    return pre_ratio, post_ratio


def _row_warning_messages(
    frame: pd.DataFrame,
    kept_rows: np.ndarray,
    labels: np.ndarray | None,
    normalized_x: np.ndarray,
    ratios_computed: bool,
) -> list[str]:
    warnings = []
    if len(kept_rows):
        used_rr = frame.iloc[kept_rows][RR_COLUMNS].to_numpy(dtype=np.float64)
        if np.any((used_rr < 0.2) | (used_rr > 3.0)):
            warnings.append(
                "Some accepted RR intervals are outside the usual 0.2-3.0 second range."
            )
        if normalized_x.size and np.any(np.max(np.abs(normalized_x), axis=1) > 10):
            warnings.append(
                "Some normalized beats have unusually large amplitudes above 10."
            )
    if labels is not None and len(np.unique(labels)) == 1:
        warnings.append("Labels are present, but only one class is represented.")
    if ratios_computed and "record" in frame.columns:
        records = frame.iloc[kept_rows]["record"].astype(str).to_numpy()
        if len(np.unique(records)) > 1:
            warnings.append(
                "RR ratios were computed across rows from multiple records; "
                "keep consecutive beats from one record in file order."
            )
    if ratios_computed and "beat_id" in frame.columns:
        beat_ids = pd.to_numeric(frame.iloc[kept_rows]["beat_id"], errors="coerce").to_numpy(
            dtype=np.float64
        )
        if len(beat_ids) > 1 and (
            not np.isfinite(beat_ids).all() or np.any(np.diff(beat_ids) <= 0)
        ):
            warnings.append(
                "RR ratios were computed in row order, but beat_id values indicate "
                "the beats may be reordered or non-consecutive."
            )
    return warnings


def validate_csv(
    source: str | PathLike[str] | bytes | bytearray | BinaryIO | TextIO,
    max_rows: int = 5000,
    max_bytes: int = 20_000_000,
    drop_bad_rows: bool = True,
) -> ValidationResult:
    """Validate, normalize, and prepare upload rows without raising on bad input."""
    if max_rows < 1:
        return _failure("The row limit must be at least 1.")
    if max_bytes < 1:
        return _failure("The byte limit must be at least 1.")

    text, read_error = _read_source(source, max_bytes)
    if read_error:
        return _failure(read_error)
    if text is None or not text.strip():
        return _failure("CSV file is empty.")

    try:
        header = next(csv.reader(io.StringIO(text)))
    except (csv.Error, StopIteration, TypeError, ValueError):
        return _failure("Could not read a CSV header.")
    if not header:
        return _failure("CSV file is empty.")
    header = [str(column).strip() for column in header]
    duplicate_columns = sorted(
        {column for column in header if header.count(column) > 1}
    )
    if duplicate_columns:
        return _failure(
            "CSV has duplicate column names: " + ", ".join(duplicate_columns) + "."
        )

    signal_columns = [
        column
        for column in header
        if column.startswith("s") and column[1:].isdigit()
    ]
    missing_signals = [column for column in SIGNAL_COLUMNS if column not in header]
    if len(signal_columns) != 256 or missing_signals:
        details = []
        if len(signal_columns) != 256:
            details.append(f"found {len(signal_columns)} signal columns; expected 256")
        if missing_signals:
            details.append("missing " + ", ".join(missing_signals[:5]))
        return _failure("CSV signal columns are invalid: " + "; ".join(details) + ".")
    if signal_columns != SIGNAL_COLUMNS:
        return _failure("Signal columns must be ordered from s0 through s255.")
    missing_rr = [column for column in RR_COLUMNS if column not in header]
    if missing_rr:
        return _failure(
            "CSV is missing required RR column(s): " + ", ".join(missing_rr) + "."
        )

    try:
        frame = pd.read_csv(
            io.StringIO(text),
            skip_blank_lines=True,
            on_bad_lines="error",
        )
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeError, ValueError):
        return _failure("File could not be read as a valid CSV.")
    if not isinstance(frame.index, pd.RangeIndex):
        return _failure(
            "Rows have more values than the header. Check for extra commas."
        )
    frame.columns = [str(column).strip() for column in frame.columns]
    if len(frame) == 0:
        return _failure("CSV contains a header but no data rows.")
    n_rows_in = len(frame)
    if n_rows_in > max_rows:
        return _failure(
            f"CSV has {n_rows_in:,} data rows, above the {max_rows:,}-row limit.",
            n_rows_in=n_rows_in,
        )

    has_labels = "label" in frame.columns
    has_pre_ratio = "pre_over_local" in frame.columns
    has_post_ratio = "post_over_local" in frame.columns
    ratios_computed = not (has_pre_ratio and has_post_ratio)

    numeric_columns = [*SIGNAL_COLUMNS, *RR_COLUMNS]
    if has_pre_ratio:
        numeric_columns.append("pre_over_local")
    if has_post_ratio:
        numeric_columns.append("post_over_local")
    numeric_values = frame[numeric_columns].apply(pd.to_numeric, errors="coerce")
    numeric_array = numeric_values.to_numpy(dtype=np.float64)
    finite_rows = np.isfinite(numeric_array).all(axis=1)

    signal_values = numeric_values[SIGNAL_COLUMNS].to_numpy(dtype=np.float64)
    pre_rr = numeric_values["pre_rr"].to_numpy(dtype=np.float64)
    post_rr = numeric_values["post_rr"].to_numpy(dtype=np.float64)
    if ratios_computed:
        computed_pre, computed_post = _compute_ratios(pre_rr, post_rr)
        pre_ratio = (
            numeric_values["pre_over_local"].to_numpy(dtype=np.float64)
            if has_pre_ratio
            else computed_pre
        )
        post_ratio = (
            numeric_values["post_over_local"].to_numpy(dtype=np.float64)
            if has_post_ratio
            else computed_post
        )
    else:
        pre_ratio = numeric_values["pre_over_local"].to_numpy(dtype=np.float64)
        post_ratio = numeric_values["post_over_local"].to_numpy(dtype=np.float64)

    row_reasons: list[list[str]] = [[] for _ in range(n_rows_in)]
    for index in range(n_rows_in):
        if not finite_rows[index]:
            row_reasons[index].append("contains a non-numeric, NaN, or infinite value")
        if np.isfinite(pre_rr[index]) and (pre_rr[index] <= 0 or pre_rr[index] > 5):
            row_reasons[index].append("pre_rr must be greater than 0 and no more than 5 seconds")
        if np.isfinite(post_rr[index]) and (post_rr[index] <= 0 or post_rr[index] > 5):
            row_reasons[index].append("post_rr must be greater than 0 and no more than 5 seconds")
        if not np.isfinite(pre_ratio[index]) or not np.isfinite(post_ratio[index]):
            row_reasons[index].append("RR ratios could not be computed from the available row history")
        elif not (0 < pre_ratio[index] <= MAX_RATIO and 0 < post_ratio[index] <= MAX_RATIO):
            row_reasons[index].append(f"RR ratios must be greater than 0 and no more than {MAX_RATIO}")
        if finite_rows[index] and np.max(np.abs(signal_values[index])) > MAX_SIGNAL:
            row_reasons[index].append(f"signal values must be between -{MAX_SIGNAL:,.0f} and {MAX_SIGNAL:,.0f}")
            continue
        if finite_rows[index] and np.std(signal_values[index]) <= 1e-12:
            row_reasons[index].append("signal is flat and cannot be normalized")
        if has_labels:
            label = str(frame.iloc[index]["label"]).strip()
            if label not in CLASSES:
                row_reasons[index].append(f"label {label!r} is not one of N, S, V, F, Q")

    invalid_rows = np.asarray([bool(reasons) for reasons in row_reasons])
    dropped_rows = np.flatnonzero(invalid_rows)
    kept_rows = np.flatnonzero(~invalid_rows)
    dropped = pd.DataFrame(
        [
            {
                "original_row": int(index + 1),
                "reason": f"Row {index + 1}: " + "; ".join(row_reasons[index]),
            }
            for index in dropped_rows
        ],
        columns=["original_row", "reason"],
    )
    if len(dropped_rows) and not drop_bad_rows:
        return ValidationResult(
            ok=False,
            errors=[
                f"{len(dropped_rows)} of {n_rows_in} rows contain invalid values; "
                "row dropping is disabled."
            ],
            X=np.empty((0, 256), dtype=np.float64),
            rr=np.empty((0, 4), dtype=np.float64),
            labels=None,
            kept_rows=np.empty(0, dtype=np.int64),
            dropped=dropped,
            n_rows_in=n_rows_in,
            n_rows_kept=0,
        )

    if len(kept_rows) == 0:
        return ValidationResult(
            ok=False,
            errors=["No valid beat rows remain after checking the CSV."],
            X=np.empty((0, 256), dtype=np.float64),
            rr=np.empty((0, 4), dtype=np.float64),
            labels=None if not has_labels else np.empty(0, dtype=str),
            kept_rows=kept_rows.astype(np.int64),
            dropped=dropped,
            n_rows_in=n_rows_in,
            n_rows_kept=0,
        )

    drop_fraction = len(dropped_rows) / n_rows_in
    block_errors = []
    if drop_fraction > MAX_DROP_FRACTION:
        block_errors.append(
            f"{len(dropped_rows)} of {n_rows_in} rows were dropped "
            f"({drop_fraction:.1%}), above the 20% limit."
        )

    accepted_signal = signal_values[kept_rows]
    means = accepted_signal.mean(axis=1, keepdims=True)
    stds = accepted_signal.std(axis=1, keepdims=True)
    normalized_x = (accepted_signal - means) / (stds + NORMALISE_EPSILON)
    rr = np.column_stack(
        [
            pre_rr[kept_rows],
            post_rr[kept_rows],
            pre_ratio[kept_rows],
            post_ratio[kept_rows],
        ]
    ).astype(np.float64, copy=False)
    labels = (
        frame.iloc[kept_rows]["label"].astype(str).str.strip().to_numpy(dtype=str)
        if has_labels
        else None
    )
    warnings = _row_warning_messages(
        frame,
        kept_rows,
        labels,
        normalized_x,
        ratios_computed,
    )
    if len(dropped_rows):
        warnings.append(
            f"{len(dropped_rows)} invalid row(s) were dropped; see the row list for reasons."
        )
    return ValidationResult(
        ok=not block_errors,
        errors=block_errors,
        warnings=warnings,
        X=normalized_x.astype(np.float64, copy=False),
        rr=rr,
        labels=labels,
        kept_rows=kept_rows.astype(np.int64),
        dropped=dropped,
        n_rows_in=n_rows_in,
        n_rows_kept=len(kept_rows),
    )


def make_template_csv(
    X: np.ndarray,
    rr: np.ndarray,
    labels: np.ndarray | list[str] | None = None,
) -> str:
    """Serialize beats and RR data in the documented upload format."""
    signals = np.asarray(X, dtype=np.float64)
    features = np.asarray(rr, dtype=np.float64)
    if signals.ndim == 3 and signals.shape[2] == 1:
        signals = signals[:, :, 0]
    if signals.ndim != 2 or signals.shape[1] != 256:
        raise ValueError(f"X must have shape (n, 256), got {signals.shape}.")
    if features.ndim != 2 or features.shape[0] != len(signals) or features.shape[1] not in (2, 4):
        raise ValueError(f"rr must have shape (n, 2) or (n, 4), got {features.shape}.")
    if not np.isfinite(signals).all() or not np.isfinite(features).all():
        raise ValueError("X and rr must contain only finite values.")
    if labels is not None:
        label_values = np.asarray(labels, dtype=str)
        if label_values.ndim != 1 or len(label_values) != len(signals):
            raise ValueError("labels must be one-dimensional and match X.")
        if not np.isin(label_values, CLASSES).all():
            raise ValueError("labels must contain only N, S, V, F, or Q.")
    else:
        label_values = None

    frame = pd.DataFrame(signals, columns=SIGNAL_COLUMNS)
    frame["pre_rr"] = features[:, 0]
    frame["post_rr"] = features[:, 1]
    if features.shape[1] == 4:
        frame["pre_over_local"] = features[:, 2]
        frame["post_over_local"] = features[:, 3]
    if label_values is not None:
        frame["label"] = label_values
    return frame.to_csv(index=False, float_format="%.17g")


def results_to_dataframe(
    validation: ValidationResult,
    probabilities: np.ndarray,
    predicted_class: np.ndarray | list[str],
    confidence: np.ndarray,
    hr_bpm: np.ndarray,
) -> pd.DataFrame:
    """Build prediction results for export, retaining original data-row numbers."""
    count = validation.n_rows_kept
    probability_values = np.asarray(probabilities, dtype=np.float64)
    predicted_values = np.asarray(predicted_class, dtype=str)
    confidence_values = np.asarray(confidence, dtype=np.float64)
    heart_rates = np.asarray(hr_bpm, dtype=np.float64)
    if probability_values.shape != (count, len(CLASSES)):
        raise ValueError(
            f"probabilities must have shape ({count}, 5), got {probability_values.shape}."
        )
    for name, values in (
        ("predicted_class", predicted_values),
        ("confidence", confidence_values),
        ("hr_bpm", heart_rates),
    ):
        if values.shape != (count,):
            raise ValueError(f"{name} must have shape ({count},), got {values.shape}.")
    if len(validation.kept_rows) != count:
        raise ValueError("validation.kept_rows does not match the number of kept rows.")

    result = pd.DataFrame(
        {
            "beat_number": validation.kept_rows + 1,
            "predicted_class": predicted_values,
            "confidence": confidence_values,
        }
    )
    for index, class_name in enumerate(CLASSES):
        result[f"p_{class_name}"] = probability_values[:, index]
    result["hr_bpm"] = heart_rates
    if validation.labels is not None:
        if len(validation.labels) != count:
            raise ValueError("validation.labels does not match the number of kept rows.")
        result["recorded_label"] = validation.labels
        result["match"] = predicted_values == validation.labels
    return result
