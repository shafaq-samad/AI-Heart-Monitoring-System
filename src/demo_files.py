"""Build the CSV files for the demo from test patients the model never trained on.

Run: python -m src.demo_files
"""
import numpy as np
import pandas as pd

from src.config import PROCESSED_DIR, ROOT
from src.labels import CLASSES
from src.split import SPLITS

DEMO_DIR = ROOT / "demo_files"
BEATS = 40


def segment(data: dict, record: int, start: int, labels: bool = True) -> pd.DataFrame:
    """Return consecutive beats of one test patient in the upload format."""
    assert record in SPLITS["test"]
    rows = np.flatnonzero(data["record"] == record)[start : start + BEATS]
    assert len(rows) == BEATS
    frame = pd.DataFrame(data["X"][rows], columns=[f"s{i}" for i in range(256)]).round(4)
    names = ["pre_rr", "post_rr", "pre_over_local", "post_over_local"]
    frame[names] = data["rr"][rows].round(5)
    if labels:
        frame["label"] = np.array(CLASSES)[data["y"][rows]]
    return frame


def main() -> None:
    with np.load(PROCESSED_DIR / "beats.npz") as saved:
        data = {name: saved[name] for name in saved.files}

    damaged = segment(data, 200, 40).astype(str).astype(object)
    damaged.loc[4, "s50"] = "error"
    damaged.loc[11, "s120"] = ""
    damaged.loc[20, "pre_rr"] = -1

    files = {
        "1_normal_patient.csv": segment(data, 103, 0),
        "2_ventricular_alert.csv": segment(data, 200, 0),
        "3_new_patient_no_labels.csv": segment(data, 221, 0, labels=False),
        "4_hard_patient.csv": segment(data, 232, 0),
        "5_damaged_rows.csv": damaged,
        "6_wrong_format.csv": segment(data, 103, 0).drop(columns=["s200", "pre_rr"]),
    }
    DEMO_DIR.mkdir(exist_ok=True)
    for name, frame in files.items():
        frame.to_csv(DEMO_DIR / name, index=False)
        print(name, frame.shape)


if __name__ == "__main__":
    main()
