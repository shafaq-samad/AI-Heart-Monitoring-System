"""The one place where MIT-BIH annotation symbols map to AAMI EC57 classes."""

CLASSES = ["N", "S", "V", "F", "Q"]

SYMBOL_TO_CLASS = {
    # normal and bundle branch block beats, atrial and nodal escape
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # supraventricular ectopic
    "A": "S", "a": "S", "J": "S", "S": "S",
    # ventricular ectopic
    "V": "V", "E": "V",
    # fusion of ventricular and normal
    "F": "F",
    # paced, fusion of paced and normal, unclassifiable
    "/": "Q", "f": "Q", "Q": "Q",
}

# Symbols in the database that do not mark a beat: rhythm and noise notes,
# artefacts, ventricular flutter waves and non-conducted P waves.
NON_BEAT_SYMBOLS = {"+", "~", "|", '"', "[", "]", "!", "x"}


def class_index(symbol: str) -> int | None:
    """Class number for a beat symbol, or None for a non-beat symbol."""
    if symbol in NON_BEAT_SYMBOLS:
        return None
    return CLASSES.index(SYMBOL_TO_CLASS[symbol])  # unknown symbol raises KeyError
