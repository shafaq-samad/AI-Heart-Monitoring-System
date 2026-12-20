"""Patient-wise split, based on DS1 and DS2 from de Chazal et al. (2004).

DS2 is the test set, unchanged, so results can be compared with published ones.
Records 201 and 202 come from the same person, and the published split puts one
in DS1 and the other in DS2, so 201 is left out of training here.
Paced records 102, 104, 107 and 217 are not used.
"""
import numpy as np

from src.config import PROCESSED_DIR

PACED = [102, 104, 107, 217]
SAME_SUBJECT = [(201, 202)]

DS1 = [101, 106, 108, 109, 112, 114, 115, 116, 118, 119, 122, 124, 201, 203,
       205, 207, 208, 209, 215, 220, 223, 230]
TEST = [100, 103, 105, 111, 113, 117, 121, 123, 200, 202, 210, 212, 213, 214,
        219, 221, 222, 228, 231, 232, 233, 234]
# Chosen from the class counts, before any model was trained. 208 holds nearly all
# the fusion beats in DS1, so it stays in training.
VALIDATION = [118, 124, 205, 223]
DROPPED = [201]
TRAIN = [r for r in DS1 if r not in VALIDATION + DROPPED]

SPLITS = {"train": TRAIN, "val": VALIDATION, "test": TEST}
ALL_RECORDS = sorted(TRAIN + VALIDATION + TEST)


def load_split(name: str):
    """Beats, labels, RR features and record numbers of one part of the split."""
    data = np.load(PROCESSED_DIR / "beats.npz")
    mask = np.isin(data["record"], SPLITS[name])
    return data["X"][mask], data["y"][mask], data["rr"][mask], data["record"][mask]
