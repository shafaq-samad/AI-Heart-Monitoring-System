import json
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).parents[1]
BEATS_PATH = ROOT / "data" / "processed" / "beats.npz"
METRICS_PATH = ROOT / "models" / "cnn_metrics.json"


@pytest.mark.skipif(
    not BEATS_PATH.is_file() or not METRICS_PATH.is_file(),
    reason="processed beats and saved CNN metrics are required",
)
def test_saved_test_metrics_cover_only_real_test_split_beats():
    from src.split import SPLITS

    with np.load(BEATS_PATH, allow_pickle=False) as data:
        labels = np.asarray(data["y"])
        records = np.asarray(data["record"])
    test_mask = np.isin(records, SPLITS["test"])
    test_labels = labels[test_mask]
    expected_counts = np.bincount(test_labels, minlength=5)

    assert len(test_labels) == 49_691

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    assert metrics["runs"]
    for run in metrics["runs"]:
        confusion = np.asarray(run["test"]["confusion"], dtype=np.int64)
        assert confusion.shape == (5, 5), (run["variant"], run["seed"])
        assert confusion.sum() == len(test_labels), (run["variant"], run["seed"])
        np.testing.assert_array_equal(
            confusion.sum(axis=1),
            expected_counts,
            err_msg=f"test class support mismatch for {run['variant']} seed {run['seed']}",
        )


def test_smote_receives_training_only_and_val_test_remain_separate(monkeypatch):
    import src.train as training

    X_train = np.arange(24, dtype=np.float32).reshape(6, 4)
    rr_train = np.arange(24, dtype=np.float32).reshape(6, 4) / 10
    y_train = np.asarray([0, 1, 2, 3, 4, 1], dtype=np.int64)
    X_val = (100 + np.arange(12, dtype=np.float32)).reshape(3, 4)
    rr_val = (200 + np.arange(12, dtype=np.float32)).reshape(3, 4)
    y_val = np.asarray([0, 1, 2], dtype=np.int64)
    X_test = (300 + np.arange(8, dtype=np.float32)).reshape(2, 4)
    rr_test = (400 + np.arange(8, dtype=np.float32)).reshape(2, 4)
    y_test = np.asarray([3, 4], dtype=np.int64)

    calls = {}

    def fake_smote(X, rr, y, seed):
        calls["smote"] = (X.copy(), rr.copy(), y.copy(), seed)
        synthetic_X = X[:1] + 10_000
        synthetic_rr = rr[:1] + 10_000
        return (
            np.concatenate([X, synthetic_X]),
            np.concatenate([rr, synthetic_rr]),
            np.concatenate([y, np.asarray([1])]),
            np.asarray([False] * len(y) + [True]),
        )

    class FakeHistory:
        history = {"loss": [1.0], "val_f1": [0.5]}

    class FakeModel:
        def fit(self, inputs, labels, **kwargs):
            calls["fit_X"] = inputs[0].copy()
            calls["fit_rr"] = inputs[1].copy()
            calls["fit_y"] = labels.copy()
            calls["callbacks"] = kwargs["callbacks"]
            return FakeHistory()

        def predict(self, inputs, **kwargs):
            calls["test_X"] = inputs[0].copy()
            calls["test_rr"] = inputs[1].copy()
            probabilities = np.zeros((len(inputs[0]), 5), dtype=np.float32)
            probabilities[:, 0] = 1.0
            return probabilities

    model = FakeModel()
    monkeypatch.setattr(training, "smote", fake_smote)
    monkeypatch.setattr(training, "build_cnn", lambda: model)

    returned_model, result = training.train_one(
        "smote",
        17,
        (
            (X_train, rr_train, y_train),
            (X_val, rr_val, y_val),
            (X_test, rr_test, y_test),
        ),
    )

    received_X, received_rr, received_y, seed = calls["smote"]
    np.testing.assert_array_equal(received_X, X_train)
    np.testing.assert_array_equal(received_rr, rr_train)
    np.testing.assert_array_equal(received_y, y_train)
    assert seed == 17

    np.testing.assert_array_equal(calls["fit_X"][:-1, :, 0], X_train)
    np.testing.assert_array_equal(calls["fit_X"][-1, :, 0], X_train[0] + 10_000)
    np.testing.assert_array_equal(calls["fit_rr"][:-1], rr_train)
    np.testing.assert_array_equal(calls["fit_rr"][-1], rr_train[0] + 10_000)
    np.testing.assert_array_equal(calls["fit_y"][:-1], y_train)
    assert calls["fit_y"][-1] == 1

    validation_callback = calls["callbacks"][0]
    np.testing.assert_array_equal(validation_callback.inputs[0], X_val[..., None])
    np.testing.assert_array_equal(validation_callback.inputs[1], rr_val)
    np.testing.assert_array_equal(validation_callback.y, y_val)
    np.testing.assert_array_equal(calls["test_X"], X_test[..., None])
    np.testing.assert_array_equal(calls["test_rr"], rr_test)
    assert returned_model is model
    assert result["test"]["confusion"]
