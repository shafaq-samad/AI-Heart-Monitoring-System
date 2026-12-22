"""Train the CNN three ways (plain, class weights, SMOTE) over several seeds.

Run from the repo root: python -m src.train
Early stopping watches macro-F1 on the validation patients. The test patients are
only used once, after training has finished.

Each finished run is saved in data/processed/runs, so a stopped training carries on
where it left off. Delete that folder after changing the data, the model or the training.
"""
import json

import keras
import matplotlib
import numpy as np
from sklearn.metrics import f1_score

from src.cnn import build_cnn
from src.config import MODELS_DIR, PROCESSED_DIR, ROOT, SEED
from src.evaluate import evaluate
from src.imbalance import class_weights, smote
from src.labels import CLASSES
from src.split import load_split

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

VARIANTS = ["plain", "weights", "smote"]
SEEDS = [SEED, SEED + 1, SEED + 2]
RUNS_DIR = PROCESSED_DIR / "runs"


class ValMacroF1(keras.callbacks.Callback):
    def __init__(self, inputs, y):
        super().__init__()
        self.inputs, self.y = inputs, y

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.inputs, batch_size=1024, verbose=0).argmax(axis=1)
        # Only the classes the validation patients actually have
        logs["val_f1"] = f1_score(self.y, pred, labels=np.unique(self.y), average="macro", zero_division=0)


def train_one(variant, seed, data):
    (X, rr, y), val, test = data
    keras.utils.set_random_seed(seed)
    weights = None
    if variant == "weights":
        weights = class_weights(y)
    elif variant == "smote":
        X, rr, y, _ = smote(X, rr, y, seed)

    model = build_cnn()
    stop = keras.callbacks.EarlyStopping(monitor="val_f1", mode="max", patience=6, restore_best_weights=True)
    history = model.fit(
        [X[..., None], rr], y, batch_size=128, epochs=30, class_weight=weights, verbose=0,
        validation_data=([val[0][..., None], val[1]], val[2]),
        callbacks=[ValMacroF1([val[0][..., None], val[1]], val[2]), stop],
    )
    result = {"variant": variant, "seed": seed, "epochs": len(history.history["loss"]),
              "val_f1": float(max(history.history["val_f1"])),
              "history": {k: [float(v) for v in values] for k, values in history.history.items()}}
    pred = model.predict([test[0][..., None], test[1]], batch_size=1024, verbose=0).argmax(axis=1)
    result["test"] = evaluate(test[2], pred)
    return model, result


def run_or_load(variant, seed, data):
    """The saved result of this run, training it first if there is none."""
    record = RUNS_DIR / f"{variant}_{seed}.json"
    if record.exists():
        return json.loads(record.read_text())
    model, result = train_one(variant, seed, data)
    model.save(RUNS_DIR / f"{variant}_{seed}.keras")
    record.write_text(json.dumps(result))  # written last, so it means the run is complete
    keras.backend.clear_session()
    return result


def plot_confusion(matrix, title, path):
    matrix = np.array(matrix)
    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, matrix[i, j], ha="center", va="center", fontsize=8,
                    color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES)
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parts = {name: load_split(name)[:3] for name in ("train", "val", "test")}
    # RR scaling is fitted on the training patients only
    mean, std = parts["train"][2].mean(axis=0), parts["train"][2].std(axis=0)
    data = [(parts[n][0], (parts[n][2] - mean) / std, parts[n][1]) for n in ("train", "val", "test")]

    MODELS_DIR.mkdir(exist_ok=True)
    (ROOT / "reports").mkdir(exist_ok=True)
    np.savez(MODELS_DIR / "rr_scaler.npz", mean=mean, std=std)

    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    runs, best = [], {}
    for variant in VARIANTS:
        for seed in SEEDS:
            result = run_or_load(variant, seed, data)
            runs.append(result)
            print(f"{variant:8s} seed {seed} epochs {result['epochs']:2d} "
                  f"val F1 {result['val_f1']:.3f} test macro F1 {result['test']['macro_f1']:.3f}", flush=True)
            if variant not in best or result["val_f1"] > best[variant]["val_f1"]:
                best[variant] = result

    majority = np.bincount(data[0][2]).argmax()
    baseline = evaluate(data[2][2], np.full(len(data[2][2]), majority))

    chosen = max(VARIANTS, key=lambda v: np.mean([r["val_f1"] for r in runs if r["variant"] == v]))
    result = best[chosen]
    model = keras.models.load_model(RUNS_DIR / f"{chosen}_{result['seed']}.keras")
    model.save(MODELS_DIR / "cnn.keras")
    summary = {
        "chosen_variant": chosen,
        "chosen_seed": result["seed"],
        "chosen_by": "mean validation macro-F1",
        "majority_baseline": baseline,
        "runs": runs,
    }
    (MODELS_DIR / "cnn_metrics.json").write_text(json.dumps(summary, indent=2))
    plot_confusion(result["test"]["confusion"], f"CNN ({chosen}, seed {result['seed']}), test patients",
                   ROOT / "reports" / "cnn_confusion.png")
    print("chosen:", chosen, "seed", result["seed"])


if __name__ == "__main__":
    main()
