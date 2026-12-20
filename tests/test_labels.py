import pytest
import wfdb

from src.config import RAW_DIR
from src.labels import NON_BEAT_SYMBOLS, SYMBOL_TO_CLASS, class_index


def test_known_symbols():
    assert [class_index(s) for s in "NAVF/"] == [0, 1, 2, 3, 4]
    assert class_index("+") is None


def test_beat_and_non_beat_sets_do_not_overlap():
    assert not set(SYMBOL_TO_CLASS) & NON_BEAT_SYMBOLS


def test_unknown_symbol_is_an_error():
    with pytest.raises(KeyError):
        class_index("?")


@pytest.mark.skipif(not RAW_DIR.exists(), reason="dataset not downloaded")
def test_every_symbol_in_the_database_is_covered():
    records = [p.stem for p in RAW_DIR.glob("*.hea")]
    assert len(records) == 48
    for record in records:
        for symbol in set(wfdb.read_annotations(str(RAW_DIR / record), annotator="atr").symbol):
            class_index(symbol)
