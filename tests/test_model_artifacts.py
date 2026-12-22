from pathlib import Path

import numpy as np
import pytest

from app.lib.model_io import load_model, load_scaler
from app.lib.predict import predict_beats
from src.config import PROCESSED_DIR
from src.labels import CLASSES
from src.split import SPLITS


pytestmark = pytest.mark.skipif(
    not (PROCESSED_DIR / "beats.npz").is_file(), reason="run src.preprocess first"
)


@pytest.fixture(scope="module")
def model_artifacts():
    model = load_model()
    mean, std = load_scaler()
    with np.load(PROCESSED_DIR / "beats.npz", allow_pickle=False) as data:
        test_indices = np.flatnonzero(
            np.isin(data["record"], SPLITS["test"])
        )[:100]
        X = np.asarray(data["X"][test_indices], dtype=np.float32)
        rr = np.asarray(data["rr"][test_indices], dtype=np.float32)
    return model, mean, std, X, rr


def test_saved_model_and_scaler_shapes_and_values(model_artifacts):
    model, mean, std, _, _ = model_artifacts

    assert model.input_shape == [(None, 256, 1), (None, 4)]
    assert model.output_shape == (None, 5)
    assert mean.shape == (4,)
    assert std.shape == (4,)
    assert np.isfinite(mean).all()
    assert np.isfinite(std).all()
    assert np.all(std > 0)


def test_predict_beats_returns_probabilities_for_100_real_test_beats(
    model_artifacts,
):
    _, _, _, X, rr = model_artifacts

    result = predict_beats(X, rr)

    assert X.shape == (100, 256)
    assert rr.shape == (100, 4)
    assert result["probabilities"].shape == (100, 5)
    np.testing.assert_allclose(
        result["probabilities"].sum(axis=1),
        np.ones(100),
        atol=1e-5,
    )
    assert set(result["predicted_class"]).issubset(set(CLASSES))


@pytest.mark.parametrize(
    ("X_slice", "rr_slice", "message"),
    [
        ((slice(None), slice(None, -1)), (slice(None), slice(None)), "X must have shape"),
        ((slice(None), slice(None)), (slice(None), slice(None, -1)), "rr must have shape"),
    ],
)
def test_predict_beats_rejects_wrong_shapes_clearly(
    model_artifacts,
    X_slice,
    rr_slice,
    message,
):
    _, _, _, X, rr = model_artifacts

    with pytest.raises(ValueError, match=message):
        predict_beats(X[X_slice], rr[rr_slice])
