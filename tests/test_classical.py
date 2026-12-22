import json

import joblib
import numpy as np
import pytest

import src.classical as classical
from app.lib.evaluation import load_classical_results
from src.classical import GRID, METRICS_PATH, MODEL_PATH, VARIANTS, fit, predict_beats
from src.config import PROCESSED_DIR
from src.features import FEATURE_NAMES, beat_features
from src.split import load_split

needs_models = pytest.mark.skipif(
    not METRICS_PATH.is_file() or not MODEL_PATH.is_file() or not (PROCESSED_DIR / "beats.npz").is_file(),
    reason="run src.preprocess and src.classical first",
)


def toy():
    y = np.repeat([0, 1, 2, 3, 4], [120, 20, 40, 10, 8])
    F = np.random.default_rng(0).normal(size=(len(y), len(FEATURE_NAMES))) + y[:, None] * 3
    return F.astype(np.float32), y


@pytest.mark.parametrize("name", GRID)
def test_models_learn_an_easy_problem(name):
    F, y = toy()
    assert (fit(name, GRID[name][0], "weights", 0, F, y).predict(F) == y).mean() > 0.9


def test_smote_only_runs_for_its_own_variant(monkeypatch):
    calls = []

    def spy(shape, rr, y, seed):
        calls.append(len(y))
        return shape, rr, y, np.zeros(len(y), dtype=bool)

    monkeypatch.setattr(classical, "smote", spy)
    F, y = toy()
    for variant in VARIANTS:
        fit("Logistic regression", {"C": 1.0}, variant, 0, F, y)
    assert calls == [len(y)]


@needs_models
def test_saved_scaler_comes_from_training_patients_only():
    bundle = joblib.load(MODEL_PATH)
    X, _, rr, _ = load_split("train")
    np.testing.assert_allclose(bundle["mean"], beat_features(X, rr).mean(axis=0), rtol=1e-4, atol=1e-5)


@needs_models
def test_saved_models_give_the_saved_confusion_matrix():
    bundle = joblib.load(MODEL_PATH)
    X, y, rr, _ = load_split("test")
    best = [e for e in json.loads(METRICS_PATH.read_text()) if e["best_variant"]]
    assert {e["model"] for e in best} == set(GRID)
    for entry in best:
        confusion = np.zeros((5, 5), dtype=int)
        np.add.at(confusion, (y, predict_beats(bundle, entry["model"], X, rr)), 1)
        np.testing.assert_array_equal(confusion, entry["confusion"], err_msg=entry["name"])


@pytest.mark.skipif(not METRICS_PATH.is_file(), reason="run src.classical first")
def test_metrics_load_in_the_app_and_the_choice_uses_validation_only():
    assert len(load_classical_results(METRICS_PATH)) == len(GRID) * len(VARIANTS)
    entries = json.loads(METRICS_PATH.read_text())
    for name in GRID:
        group = [e for e in entries if e["model"] == name]
        assert max(group, key=lambda e: e["val_f1_mean"])["best_variant"]
        assert sum(e["best_variant"] for e in group) == 1
