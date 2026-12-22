from io import BytesIO, StringIO

import numpy as np
import pandas as pd
import pytest

from app.lib.csv_io import (
    SIGNAL_COLUMNS,
    make_template_csv,
    results_to_dataframe,
    validate_csv,
)
from src.config import PROCESSED_DIR
from src.labels import CLASSES
from src.split import SPLITS


def _sample_arrays(n=3):
    phase = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    X = np.stack(
        [
            np.sin(phase) + 0.1 * np.cos(3 * phase) + row * 0.02
            for row in range(n)
        ]
    ).astype(np.float64)
    X = (X - X.mean(axis=1, keepdims=True)) / (
        X.std(axis=1, keepdims=True) + 1e-8
    )
    pre_rr = np.linspace(0.75, 1.05, n, dtype=np.float64)
    post_rr = np.linspace(0.8, 1.1, n, dtype=np.float64)
    local = np.array(
        [pre_rr[max(0, index - 9) : index + 1].mean() for index in range(n)]
    )
    rr = np.column_stack([pre_rr, post_rr, pre_rr / local, post_rr / local])
    return X, rr


def _template_frame(n=3, labels=None):
    X, rr = _sample_arrays(n)
    if labels is None:
        labels = ["N"] * n
    text = make_template_csv(X, rr, labels=labels)
    return pd.read_csv(StringIO(text))


def _csv_bytes(frame):
    return frame.to_csv(index=False).encode("utf-8")


def _csv_text(text):
    return StringIO(text)


def test_template_round_trip_normalizes_and_preserves_rr():
    X, rr = _sample_arrays()

    result = validate_csv(
        _csv_text(make_template_csv(X, rr, labels=["N", "V", "S"]))
    )

    assert result.ok
    assert result.n_rows_in == result.n_rows_kept == 3
    np.testing.assert_allclose(result.X, X, atol=1e-6)
    np.testing.assert_allclose(result.rr, rr, atol=1e-12)
    assert result.labels.tolist() == ["N", "V", "S"]


def test_accepts_bytes_file_like_and_path(tmp_path):
    X, rr = _sample_arrays(2)
    payload = make_template_csv(X, rr).encode("utf-8")
    path = tmp_path / "beats.csv"
    path.write_bytes(payload)

    results = [
        validate_csv(payload),
        validate_csv(BytesIO(payload)),
        validate_csv(path),
    ]

    assert all(result.ok for result in results)
    for result in results[1:]:
        np.testing.assert_allclose(result.X, results[0].X)
        np.testing.assert_allclose(result.rr, results[0].rr)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (b"", "empty"),
        (b"not a CSV file", "signal columns"),
        (b"\xff\xfe", "UTF-8"),
        (None, "choose a CSV"),
        (123, "choose a CSV"),
        (object(), "choose a CSV"),
    ],
)
def test_garbage_inputs_return_errors(source, message):
    result = validate_csv(source)

    assert not result.ok
    assert any(message.lower() in error.lower() for error in result.errors)


def test_header_only_csv_is_rejected():
    header = make_template_csv(
        np.empty((0, 256)),
        np.empty((0, 4)),
    )

    result = validate_csv(_csv_text(header))

    assert not result.ok
    assert "no data rows" in result.errors[0].lower()


def test_wrong_signal_count_and_missing_middle_column_are_rejected():
    frame = _template_frame(1)

    wrong_count = validate_csv(_csv_bytes(frame.drop(columns=["s255"])))
    missing_middle = validate_csv(_csv_bytes(frame.drop(columns=["s128"])))

    assert not wrong_count.ok
    assert any("256" in error or "s255" in error for error in wrong_count.errors)
    assert not missing_middle.ok
    assert any("s128" in error for error in missing_middle.errors)


def test_missing_rr_and_duplicate_columns_are_rejected():
    frame = _template_frame(1)
    missing_rr = validate_csv(_csv_bytes(frame.drop(columns=["pre_rr"])))
    header = frame.columns.tolist()
    header[1] = header[0]
    duplicate_csv = ",".join(header) + "\n"

    duplicate = validate_csv(_csv_text(duplicate_csv))

    assert not missing_rr.ok
    assert any("pre_rr" in error for error in missing_rr.errors)
    assert not duplicate.ok
    assert any("duplicate" in error.lower() for error in duplicate.errors)


def test_row_level_numeric_errors_drop_bad_rows_and_preserve_original_rows():
    frame = _template_frame(20)
    frame["s0"] = frame["s0"].astype(object)
    frame.loc[0, "s0"] = "text"
    frame.loc[1, "s1"] = np.nan
    frame.loc[2, "s2"] = np.inf

    result = validate_csv(_csv_bytes(frame))

    assert result.ok
    assert result.kept_rows.tolist() == list(range(3, 20))
    assert result.dropped["original_row"].tolist() == [1, 2, 3]
    assert result.n_rows_in == 20
    assert result.n_rows_kept == 17
    assert result.dropped["reason"].str.contains("Row").all()
    assert all("non-numeric" in reason.lower() for reason in result.dropped["reason"])


def test_flat_signal_and_invalid_pre_rr_rows_are_dropped():
    frame = _template_frame(4)
    frame.loc[0, SIGNAL_COLUMNS] = 4.0
    frame.loc[1, "pre_rr"] = 0.0
    frame.loc[2, "pre_rr"] = -0.5
    frame.loc[3, "pre_rr"] = 6.0

    result = validate_csv(_csv_bytes(frame))

    assert not result.ok
    assert result.kept_rows.size == 0
    assert result.dropped["original_row"].tolist() == [1, 2, 3, 4]
    assert "flat" in result.dropped.loc[0, "reason"].lower()
    assert all("pre_rr" in reason for reason in result.dropped["reason"].iloc[1:])

    # Impossible ratios and absurd signal values are dropped, not predicted
    for column, value in (
        ("pre_over_local", 1e300),
        ("pre_over_local", -5.0),
        ("post_over_local", 0.0),
        ("s5", 1e300),
    ):
        frame = _template_frame(n=10)
        frame.loc[2, column] = value
        result = validate_csv(_csv_bytes(frame))
        assert result.ok
        assert result.dropped["original_row"].tolist() == [3]

    # A comma at the end of every row would shift all the columns
    lines = _csv_bytes(_template_frame(n=5)).decode().splitlines()
    shifted = "\n".join([lines[0], *(line + "," for line in lines[1:])])
    result = validate_csv(shifted.encode())
    assert not result.ok
    assert "extra commas" in result.errors[0]


def test_more_than_twenty_percent_bad_rows_blocks_validation():
    frame = _template_frame(5)
    frame["s0"] = frame["s0"].astype(object)
    frame.loc[0, "s0"] = "bad"
    frame.loc[1, "s1"] = np.nan

    result = validate_csv(_csv_bytes(frame))

    assert not result.ok
    assert result.n_rows_kept == 3
    assert any("above the 20% limit" in error for error in result.errors)


def test_row_and_byte_limits_are_enforced():
    frame = _template_frame(2)

    too_many_rows = validate_csv(_csv_bytes(frame), max_rows=1)
    too_many_bytes = validate_csv(_csv_bytes(frame), max_bytes=100)

    assert not too_many_rows.ok
    assert any("row limit" in error for error in too_many_rows.errors)
    assert not too_many_bytes.ok
    assert any("byte limit" in error for error in too_many_bytes.errors)


def test_missing_rr_ratios_use_training_rolling_definition():
    X, _ = _sample_arrays(3)
    pre_rr = np.array([0.8, 1.0, 1.2])
    post_rr = np.array([1.0, 0.8, 1.5])
    csv_text = make_template_csv(X, np.column_stack([pre_rr, post_rr]))

    result = validate_csv(_csv_text(csv_text))

    local = np.array([0.8, 0.9, 1.0])
    expected = np.column_stack([pre_rr, post_rr, pre_rr / local, post_rr / local])
    assert result.ok
    np.testing.assert_allclose(result.rr, expected, atol=1e-12)


def test_present_rr_ratios_are_used_as_given():
    X, rr = _sample_arrays(2)
    rr[:, 2] = [8.0, 9.0]
    rr[:, 3] = [10.0, 11.0]

    result = validate_csv(_csv_text(make_template_csv(X, rr)))

    assert result.ok
    np.testing.assert_array_equal(result.rr[:, 2:], rr[:, 2:])


def test_unknown_labels_are_dropped_and_valid_labels_returned():
    frame = _template_frame(5)
    frame["label"] = ["N", "X", "Q", "S", "V"]

    result = validate_csv(_csv_bytes(frame))

    assert result.ok
    assert result.kept_rows.tolist() == [0, 2, 3, 4]
    assert result.labels.tolist() == ["N", "Q", "S", "V"]
    assert "label" in result.dropped.loc[0, "reason"].lower()


def test_results_export_has_probabilities_and_correct_match_values():
    X, rr = _sample_arrays(3)
    validation = validate_csv(
        _csv_text(make_template_csv(X, rr, labels=["N", "V", "S"]))
    )
    probabilities = np.array(
        [
            [0.8, 0.05, 0.05, 0.05, 0.05],
            [0.1, 0.1, 0.7, 0.05, 0.05],
            [0.1, 0.6, 0.1, 0.1, 0.1],
        ]
    )

    exported = results_to_dataframe(
        validation,
        probabilities,
        np.array(["N", "V", "F"]),
        np.array([0.8, 0.7, 0.6]),
        np.array([60.0, 70.0, 80.0]),
    )

    assert exported.columns.tolist() == [
        "beat_number",
        "predicted_class",
        "confidence",
        "p_N",
        "p_S",
        "p_V",
        "p_F",
        "p_Q",
        "hr_bpm",
        "recorded_label",
        "match",
    ]
    assert exported["beat_number"].tolist() == [1, 2, 3]
    assert exported["match"].tolist() == [True, True, False]
    np.testing.assert_allclose(
        exported[["p_N", "p_S", "p_V", "p_F", "p_Q"]].sum(axis=1),
        np.ones(3),
    )


def test_validation_outputs_are_float64_finite_and_have_required_shapes():
    X, rr = _sample_arrays(2)

    result = validate_csv(_csv_text(make_template_csv(X, rr)))

    assert result.ok
    assert result.X.shape == (2, 256)
    assert result.rr.shape == (2, 4)
    assert result.X.dtype == result.rr.dtype == np.float64
    assert np.isfinite(result.X).all()
    assert np.isfinite(result.rr).all()


def test_ratios_computed_for_multiple_records_warn_about_row_order():
    X, rr = _sample_arrays(2)
    frame = pd.read_csv(StringIO(make_template_csv(X, rr[:, :2])))
    frame = pd.concat(
        [frame, pd.Series([101, 102], name="record")],
        axis=1,
    )

    result = validate_csv(_csv_bytes(frame))

    assert result.ok
    assert any("multiple records" in warning for warning in result.warnings)


def test_implausible_rr_and_large_normalized_amplitudes_are_warnings():
    frame = _template_frame(2)
    frame.loc[0, "pre_rr"] = 3.5
    frame.loc[1, "s0"] = 100.0

    result = validate_csv(_csv_bytes(frame))

    assert result.ok
    assert any("0.2-3.0" in warning for warning in result.warnings)
    assert any("amplitudes above 10" in warning for warning in result.warnings)


@pytest.mark.skipif(
    not (PROCESSED_DIR / "beats.npz").is_file(),
    reason="run src.download and src.preprocess first",
)
def test_real_record_233_template_round_trip_and_computed_ratios():
    with np.load(PROCESSED_DIR / "beats.npz", allow_pickle=False) as data:
        X_all, y_all, rr_all, record_all = (
            data["X"],
            data["y"],
            data["rr"],
            data["record"],
        )
    test_records = set(SPLITS["test"])
    indices = np.flatnonzero((record_all == 233) & np.isin(record_all, list(test_records)))
    indices = indices[:20]
    assert len(indices) == 20
    signals = X_all[indices].astype(np.float64)
    features = rr_all[indices].astype(np.float64)
    labels = np.asarray(CLASSES, dtype=str)[y_all[indices]]

    supplied_ratios = validate_csv(
        _csv_text(make_template_csv(signals, features, labels))
    )
    computed_ratios = validate_csv(
        _csv_text(make_template_csv(signals, features[:, :2], labels))
    )

    assert supplied_ratios.ok
    assert computed_ratios.ok
    np.testing.assert_allclose(supplied_ratios.X, signals, atol=1e-6)
    np.testing.assert_allclose(supplied_ratios.rr, features, atol=1e-6)
    np.testing.assert_allclose(computed_ratios.rr[9:, 2:], features[9:, 2:], atol=1e-6)


def test_one_bad_interval_does_not_drop_the_rows_after_it():
    X, rr = _sample_arrays(30)
    rr[:, 0] = np.linspace(0.7, 1.0, 30)
    frame = pd.read_csv(StringIO(make_template_csv(X, rr[:, :2])))
    clean = validate_csv(_csv_bytes(frame))
    frame["pre_rr"] = frame["pre_rr"].astype(object)
    frame.loc[5, "pre_rr"] = "bad"

    result = validate_csv(_csv_bytes(frame))

    assert result.ok
    assert result.dropped["original_row"].tolist() == [6]
    local = np.delete(rr[:10, 0], 5).mean()
    np.testing.assert_allclose(result.rr[8, 2], rr[9, 0] / local, rtol=1e-9)
    # Ten rows later the bad value is out of the window
    np.testing.assert_allclose(result.rr[14:], clean.rr[15:], rtol=1e-12)
