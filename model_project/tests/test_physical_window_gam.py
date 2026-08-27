import numpy as np

from scripts.data import load_training_data
from scripts.physical_window_gam import (
    PhysicalWindowGAM,
    gam_features,
    h0_from_training,
)
from scripts.physics import feature_matrix


def test_window_drive_is_maximal_at_h0():
    physics = np.asarray(
        [
            [8.0, -8.0, 1.0],
            [10.0, -10.0, 1.0],
            [12.0, -12.0, 1.0],
            [14.0, -14.0, 1.0],
        ]
    )
    values = gam_features(physics, h0=12.0)
    assert values[2, 0] == np.max(values[:, 0])
    assert values[1, 0] == values[3, 0]


def test_gam_fit_accepts_signed_context_and_predicts_finite_probabilities():
    frame = load_training_data()
    physics = feature_matrix(frame["Sequence"])
    labels = frame["target"].to_numpy(dtype=int)
    context = np.linspace(-1.0, 1.0, len(frame))
    model = PhysicalWindowGAM.fit(
        physics,
        labels,
        h0=h0_from_training(physics),
        context=context,
    )
    probabilities = model.predict_proba(physics, context)
    assert model.has_context
    assert np.isfinite(probabilities).all()
    assert np.all((probabilities >= 0.0) & (probabilities <= 1.0))


def test_gam_rejects_missing_context_for_context_model():
    frame = load_training_data()
    physics = feature_matrix(frame["Sequence"])
    labels = frame["target"].to_numpy(dtype=int)
    context = np.zeros(len(frame))
    model = PhysicalWindowGAM.fit(
        physics,
        labels,
        h0=h0_from_training(physics),
        context=context,
    )
    try:
        model.predict_proba(physics)
    except ValueError as error:
        assert "requires context" in str(error)
    else:
        raise AssertionError("context model must reject missing context scores")
