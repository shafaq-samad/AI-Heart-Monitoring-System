from itertools import combinations

import numpy as np
import pytest

from src.config import PROCESSED_DIR
from src.split import ALL_RECORDS, PACED, SAME_SUBJECT, SPLITS, load_split


def subject(record):
    for group in SAME_SUBJECT:
        if record in group:
            return group[0]
    return record


def test_no_patient_is_in_two_parts():
    for a, b in combinations(SPLITS, 2):
        assert not {subject(r) for r in SPLITS[a]} & {subject(r) for r in SPLITS[b]}, (a, b)


def test_no_paced_records():
    assert not set(PACED) & set(ALL_RECORDS)


def test_records_are_listed_once():
    listed = [r for part in SPLITS.values() for r in part]
    assert len(listed) == len(set(listed)) == 43


@pytest.mark.skipif(not (PROCESSED_DIR / "beats.npz").exists(), reason="run src.preprocess first")
def test_saved_beats_follow_the_split():
    for name, records in SPLITS.items():
        X, y, rr, record = load_split(name)
        assert set(np.unique(record)) == set(records)
        assert len(X) == len(y) == len(rr) == len(record)
        assert np.isfinite(X).all() and np.isfinite(rr).all()
