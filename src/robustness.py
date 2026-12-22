"""How the saved models cope with extra noise, lost signal and different patients.

Run from the repo root, after src.train and src.classical: python -m src.robustness
All noise and signal loss here is simulated. The models are not retrained. Beat
positions stay the annotated ones, so the RR features are not disturbed.

Every finished scenario is kept in data/processed, so a stopped run carries on where
it left off. Delete robustness_partial.json after changing the models or this file.
"""
import json

import joblib
import keras
import numpy as np
import wfdb
from sklearn.metrics import f1_score

from src.classical import MODEL_PATH
from src.config import LEAD, MODELS_DIR, PROCESSED_DIR, RAW_DIR, SEED
from src.evaluate import evaluate
from src.features import beat_features
from src.labels import CLASSES
from src.preprocess import WINDOW, bandpass, normalise, segment
from src.split import TEST, load_split

SNR_DB = [24, 18, 12, 6, 0]
GAP_SHARES = [0.1, 0.2, 0.3, 0.5]
FILLS = ["flat", "interpolate"]
SEEDS = [SEED, SEED + 1, SEED + 2]
ROBUSTNESS_PATH = MODELS_DIR / "robustness_metrics.json"
PATIENT_PATH = MODELS_DIR / "per_patient_metrics.json"
PARTIAL_PATH = PROCESSED_DIR / "robustness_partial.json"


def add_noise(signal: np.ndarray, snr_db: float, rng) -> np.ndarray:
    """White noise on the raw signal, sized against the power of the filtered ECG."""
    power = np.var(bandpass(signal)) / 10 ** (snr_db / 10)
    return signal + rng.normal(0, np.sqrt(power), len(signal))


def drop_signal(X: np.ndarray, share: float, fill: str, rng) -> np.ndarray:
    """Remove one random stretch from every beat, fill it, and normalise again.

    "flat" puts the mean of the remaining samples in the gap. "interpolate" draws a
    straight line between the samples on both sides.
    """
    if fill not in FILLS:
        raise ValueError(f"fill must be one of {FILLS}, got {fill!r}.")
    length = int(round(share * WINDOW))
    if not 0 < length < WINDOW - 1:
        raise ValueError(f"share {share} leaves no usable signal.")
    out = np.array(X, dtype=np.float64)
    starts = rng.integers(1, WINDOW - length, size=len(out))  # one sample is left on each side
    for beat, start in zip(out, starts):
        end = start + length
        if fill == "flat":
            beat[start:end] = np.concatenate([beat[:start], beat[end:]]).mean()
        else:
            beat[start:end] = np.linspace(beat[start - 1], beat[end], length + 2)[1:-1]
        beat[:] = normalise(beat)
    return out.astype(np.float32)


def load_predictor():
    """A function X, rr -> class numbers of the CNN and the best version of each classical model."""
    cnn = keras.models.load_model(MODELS_DIR / "cnn.keras")
    scaler = np.load(MODELS_DIR / "rr_scaler.npz")
    bundle = joblib.load(MODEL_PATH)

    def predict(X, rr) -> dict:
        inputs = [X[..., None], (rr - scaler["mean"]) / scaler["std"]]
        answers = {"CNN": cnn.predict(inputs, batch_size=1024, verbose=0).argmax(axis=1)}
        # The classical models share one feature table
        F = (beat_features(X, rr) - bundle["mean"]) / bundle["std"]
        return answers | {name: model.predict(F) for name, model in bundle["models"].items()}

    return predict


def read_raw(record: int):
    path = str(RAW_DIR / str(record))
    signal = wfdb.read_record(path, layout="uniform", channel_names=[LEAD]).signals.values[:, 0]
    notes = wfdb.read_annotations(path, annotator="atr")
    return np.asarray(signal, dtype=np.float64), notes.sample, notes.symbol


def noisy_test(raw: list, snr_db: float, rng):
    parts = [segment(bandpass(add_noise(s, snr_db, rng)), samples, symbols) for s, samples, symbols in raw]
    X, y, rr = (np.concatenate(column) for column in zip(*parts))
    return X, y, rr


def patient_rows(record: np.ndarray, y: np.ndarray, pred: np.ndarray) -> list[dict]:
    """One row per test record. Sensitivity is None for a class the patient does not have."""
    rows = []
    for number in np.unique(record):
        true, guess = y[record == number], pred[record == number]
        present = np.unique(true)
        rows.append({
            "record": int(number),
            "beats": int(len(true)),
            "counts": {c: int((true == i).sum()) for i, c in enumerate(CLASSES)},
            "macro_f1_present": float(f1_score(true, guess, labels=present, average="macro", zero_division=0)),
            "accuracy": float((true == guess).mean()),
            "sensitivity": {c: float((guess[true == i] == i).mean()) if i in present else None
                            for i, c in enumerate(CLASSES)},
        })
    return rows


def main() -> None:
    predict = load_predictor()
    X, y, rr, record = load_split("test")

    PATIENT_PATH.write_text(json.dumps(
        {name: patient_rows(record, y, pred) for name, pred in predict(X, rr).items()}, indent=2))

    rows = json.loads(PARTIAL_PATH.read_text()) if PARTIAL_PATH.is_file() else []
    done = {(r["test"], r["level"], r["fill"], r["seed"]) for r in rows}

    def score(test, level, fill, seed, damaged):
        if (test, level, fill, seed) in done:
            return
        X, y, rr = damaged()
        answers = predict(X, rr)
        for name, pred in answers.items():
            result = evaluate(y, pred)
            rows.append({"test": test, "level": level, "fill": fill, "seed": seed, "model": name,
                         "macro_f1": result["macro_f1"], "macro_f1_nsvf": result["macro_f1_nsvf"],
                         "sensitivity": {c: result["per_class"][c]["sensitivity"] for c in CLASSES}})
        print(test, level, fill, seed, {r["model"]: round(r["macro_f1"], 3) for r in rows[-len(answers):]},
              flush=True)
        PARTIAL_PATH.write_text(json.dumps(rows))

    score("clean", None, None, None, lambda: (X, y, rr))
    raw = [read_raw(number) for number in TEST]
    for seed in SEEDS:
        for snr_db in SNR_DB:
            # Each scenario has its own generator, so the result does not depend on the order
            noise = np.random.default_rng([seed, snr_db])
            score("noise", snr_db, None, seed, lambda: noisy_test(raw, snr_db, noise))
        for share in GAP_SHARES:
            for fill in FILLS:
                # The same gaps for both fills, so only the repair differs
                gaps = np.random.default_rng([seed, int(share * 100)])
                score("gap", share, fill, seed, lambda: (drop_signal(X, share, fill, gaps), y, rr))
    ROBUSTNESS_PATH.write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
