import numpy as np
import pytest

from app.lib.exploration import (
    class_counts_by_record,
    class_counts_by_split,
    example_beats,
    imbalance_ratio,
    split_overlap,
)
from src.config import PROCESSED_DIR
from src.split import SPLITS


def test_class_counts_by_split_includes_all_classes_and_totals():
    y = np.array([0, 2, 1, 2, 4])
    record = np.array([100, 100, 200, 300, 300])

    counts = class_counts_by_split(
        y,
        record,
        {"train": [100], "val": [200], "test": [300]},
    )

    assert list(counts.columns) == ["N", "S", "V", "F", "Q", "total"]
    assert counts.loc["train"].tolist() == [1, 0, 1, 0, 0, 2]
    assert counts.loc["val"].tolist() == [0, 1, 0, 0, 0, 1]
    assert counts.loc["test"].tolist() == [0, 0, 1, 0, 1, 2]


def test_class_counts_by_record_includes_ectopic_percentages():
    counts = class_counts_by_record(
        np.array([0, 2, 1, 2, 4]),
        np.array([10, 10, 20, 20, 20]),
    ).set_index("record")

    assert counts.loc[10, ["N", "V", "total"]].tolist() == [1, 1, 2]
    assert counts.loc[10, ["V (%)", "S (%)"]].tolist() == [50.0, 0.0]
    assert counts.loc[20, ["V (%)", "S (%)"]].tolist() == pytest.approx(
        [100 / 3, 100 / 3]
    )


def test_example_beats_are_seeded_and_return_available_examples():
    X = np.arange(12).reshape(6, 2)
    y = np.array([0, 0, 0, 1, 2, 2])

    first = example_beats(X, y, n_per_class=3, seed=17)
    second = example_beats(X, y, n_per_class=3, seed=17)

    assert set(first) == {"N", "S", "V"}
    assert first["N"].shape == (3, 2)
    assert first["S"].shape == (1, 2)
    assert first["V"].shape == (2, 2)
    for class_name in first:
        np.testing.assert_array_equal(first[class_name], second[class_name])


def test_split_overlap_reports_only_records_in_multiple_splits():
    overlap = split_overlap(
        np.array([1, 2, 3]),
        {"train": [1, 2, 99], "val": [2], "test": [3]},
    )

    assert overlap == {2: ["train", "val"]}


def test_imbalance_ratio_handles_zero_and_empty_classes():
    ratios = imbalance_ratio({"N": 10, "S": 5, "V": 0, "F": 2, "Q": 1})
    assert ratios == {"N": 1.0, "S": 2.0, "V": np.inf, "F": 5.0, "Q": 10.0}
    assert imbalance_ratio(np.zeros(5)) == dict.fromkeys(
        ("N", "S", "V", "F", "Q"),
        1.0,
    )


@pytest.mark.skipif(
    not (PROCESSED_DIR / "beats.npz").is_file(),
    reason="run src.download and src.preprocess first",
)
def test_saved_beats_do_not_overlap_patient_splits():
    with np.load(PROCESSED_DIR / "beats.npz", allow_pickle=False) as data:
        record = data["record"]

    assert split_overlap(record, SPLITS) == {}
