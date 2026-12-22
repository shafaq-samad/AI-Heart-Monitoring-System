"""Logistic regression, random forest and gradient boosting on hand-made beat features.

Run from the repo root: python -m src.classical
Each model is trained plain, with class weights and with SMOTE. Settings are picked by
macro-F1 on the validation patients. The test patients are only scored afterwards.
"""
import json
from time import perf_counter

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

from src.config import MODELS_DIR, ROOT, SEED
from src.evaluate import evaluate
from src.features import SHAPE_NAMES, beat_features
from src.imbalance import class_weights, smote
from src.split import load_split

VARIANTS = ["plain", "weights", "smote"]
SEEDS = [SEED, SEED + 1, SEED + 2]
GRID = {
    "Logistic regression": [{"C": c} for c in (0.01, 0.1, 1.0)],
    "Random forest": [{"min_samples_leaf": n} for n in (1, 5, 20)],
    "Gradient boosting": [{"learning_rate": r} for r in (0.03, 0.1)],
}
METRICS_PATH = MODELS_DIR / "classical_metrics.json"
MODEL_PATH = MODELS_DIR / "classical.joblib"


def build(name: str, params: dict, seed: int):
    if name == "Logistic regression":
        # scikit-learn 1.10 renamed C to alpha = 1 / C
        return LogisticRegression(max_iter=2000, random_state=seed, alpha=1 / params["C"])
    if name == "Random forest":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=seed, **params)
    if name == "Gradient boosting":
        # Built-in early stopping would hold out random beats, not patients, so it is off
        return HistGradientBoostingClassifier(
            max_iter=150, max_leaf_nodes=15, l2_regularization=1.0,
            early_stopping=False, random_state=seed, **params
        )
    raise ValueError(f"Unknown model {name!r}.")


def fit(name: str, params: dict, variant: str, seed: int, F: np.ndarray, y: np.ndarray):
    """Train one model. F holds scaled training features and nothing else."""
    weights = None
    if variant == "weights":
        table = class_weights(y)
        weights = np.array([table[c] for c in y])
    elif variant == "smote":
        split = len(SHAPE_NAMES)
        shape, rr, y, _ = smote(F[:, :split], F[:, split:], y, seed)
        F = np.hstack([shape, rr])
    return build(name, params, seed).fit(F, y, sample_weight=weights)


def val_f1(model, F, y) -> float:
    """Macro-F1 over the classes the validation patients have, the same rule as for the CNN."""
    return float(f1_score(y, model.predict(F), labels=np.unique(y), average="macro", zero_division=0))


def predict_beats(bundle: dict, name: str, X: np.ndarray, rr: np.ndarray) -> np.ndarray:
    """Class numbers for raw beats and unscaled RR features, using a saved bundle."""
    F = (beat_features(X, rr) - bundle["mean"]) / bundle["std"]
    return bundle["models"][name].predict(F)


def time_per_beat_ms(bundle: dict, name: str, X, rr, n: int = 300) -> float:
    """Average time per beat in one batch, features included."""
    predict_beats(bundle, name, X[:n], rr[:n])  # warm up
    start = perf_counter()
    predict_beats(bundle, name, X[:n], rr[:n])
    return (perf_counter() - start) * 1000 / len(X[:n])


def main() -> None:
    parts = {name: load_split(name) for name in ("train", "val", "test")}
    features = {name: beat_features(p[0], p[2]) for name, p in parts.items()}
    y = {name: p[1] for name, p in parts.items()}
    # Scaling is fitted on the training patients only
    mean, std = features["train"].mean(axis=0), features["train"].std(axis=0)
    F = {name: (values - mean) / std for name, values in features.items()}

    entries, bundle = [], {"mean": mean, "std": std, "models": {}, "variants": {}}
    for name, grid in GRID.items():
        for variant in VARIANTS:
            tried = [(val_f1(fit(name, p, variant, SEED, F["train"], y["train"]), F["val"], y["val"]), p)
                     for p in grid]
            params = max(tried, key=lambda item: item[0])[1]
            runs = []
            for seed in SEEDS:
                model = fit(name, params, variant, seed, F["train"], y["train"])
                runs.append({"seed": seed, "val_f1": val_f1(model, F["val"], y["val"]),
                             "test": evaluate(y["test"], model.predict(F["test"]))})
                if seed == SEED:
                    first = model
            entry = {
                "name": f"{name} ({variant})", "model": name, "variant": variant, "seed": SEED,
                "params": params,
                "grid": [{"params": p, "val_f1": score} for score, p in tried],
                "val_f1": runs[0]["val_f1"], **runs[0]["test"],
                "val_f1_mean": float(np.mean([r["val_f1"] for r in runs])),
                "val_f1_std": float(np.std([r["val_f1"] for r in runs], ddof=1)),
                "macro_f1_mean": float(np.mean([r["test"]["macro_f1"] for r in runs])),
                "macro_f1_std": float(np.std([r["test"]["macro_f1"] for r in runs], ddof=1)),
                "runs": runs, "best_variant": False,
            }
            entries.append(entry)
            print(f"{entry['name']:32s} {params} val {entry['val_f1_mean']:.3f} "
                  f"test {entry['macro_f1_mean']:.3f} +- {entry['macro_f1_std']:.3f}", flush=True)
            best = max((e for e in entries if e["model"] == name), key=lambda e: e["val_f1_mean"])
            if best is entry:
                bundle["models"][name], bundle["variants"][name] = first, variant
        best["best_variant"] = True

    for entry in entries:
        if entry["best_variant"]:
            entry["time_per_beat_ms"] = time_per_beat_ms(
                bundle, entry["model"], parts["test"][0], parts["test"][2])
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(bundle, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(json.dumps(entries, indent=2))
    print(f"saved {METRICS_PATH.relative_to(ROOT)} and {MODEL_PATH.name} "
          f"({MODEL_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
