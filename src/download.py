"""Download the MIT-BIH Arrhythmia Database into data/raw/mitdb.

Run from the repo root: python -m src.download
"""
import wfdb

from src.config import RAW_DIR


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    wfdb.dl_database("mitdb", str(RAW_DIR))
    print(f"{len(list(RAW_DIR.glob('*.hea')))} records in {RAW_DIR}")


if __name__ == "__main__":
    main()
