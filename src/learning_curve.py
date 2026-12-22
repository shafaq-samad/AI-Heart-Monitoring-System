"""Train the chosen CNN once more and plot its learning curves.

Run from the repo root: python -m src.learning_curve
This only makes the figure. The saved model and its metrics are left alone.
"""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import MODELS_DIR, ROOT  # noqa: E402
from src.split import load_split  # noqa: E402
from src.train import train_one  # noqa: E402


def main() -> None:
    chosen = json.loads((MODELS_DIR / "cnn_metrics.json").read_text())
    parts = {name: load_split(name)[:3] for name in ("train", "val", "test")}
    mean, std = parts["train"][2].mean(axis=0), parts["train"][2].std(axis=0)
    data = [(parts[n][0], (parts[n][2] - mean) / std, parts[n][1]) for n in ("train", "val", "test")]
    _, result = train_one(chosen["chosen_variant"], chosen["chosen_seed"], data)
    history = result["history"]
    (MODELS_DIR / "cnn_history.json").write_text(json.dumps(result, indent=2))

    epochs = range(1, len(history["loss"]) + 1)
    best = history["val_f1"].index(max(history["val_f1"])) + 1
    fig, (left, right) = plt.subplots(1, 2, figsize=(9, 3.4))
    left.plot(epochs, history["loss"], color="#000055", marker="o", ms=3, label="Training patients")
    left.plot(epochs, history["val_loss"], color="#8D94D4", marker="s", ms=3, label="Validation patients")
    left.set_ylabel("Loss")
    left.legend(frameon=False)
    right.plot(epochs, history["val_f1"], color="#8D94D4", marker="s", ms=3)
    right.set_ylabel("Validation macro-F1")
    for axis in (left, right):
        axis.axvline(best, color="#5F6B7A", linestyle="--", linewidth=1)
        axis.set_xlabel("Epoch")
    right.annotate("weights kept", (best, min(history["val_f1"])), xytext=(4, 0), textcoords="offset points",
                   fontsize=8, color="#5F6B7A")
    fig.tight_layout()
    fig.savefig(ROOT / "reports" / "cnn_learning_curve.png", dpi=150)
    print("epochs", len(history["loss"]), "best", best, "val", max(history["val_f1"]),
          "test", result["test"]["macro_f1"])


if __name__ == "__main__":
    main()
