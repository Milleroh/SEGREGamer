import numpy as np
import pytest

from scripts.physical_contact_features import (
    rap_contact_features,
    rap_contact_kernel,
    sigma2_profile,
)


def test_sigma2_profile_is_symmetric_and_center_weighted():
    profile = sigma2_profile(7)
    assert profile.shape == (7,)
    assert np.all(profile > 0)
    assert np.allclose(profile, profile[::-1])
    assert profile[3] == pytest.approx(profile.max())


def test_rap_contact_kernel_is_normalized_symmetric_and_no_self_contact():
    kernel = rap_contact_kernel(6)
    assert kernel.shape == (6, 6)
    assert np.allclose(kernel, kernel.T)
    assert np.allclose(np.diag(kernel), 0.0)
    assert kernel.sum() == pytest.approx(1.0)


def test_rap_contact_kernel_rejects_invalid_parameters():
    with pytest.raises(ValueError):
        rap_contact_kernel(4, exponent=0)
    with pytest.raises(ValueError):
        rap_contact_kernel(4, sigma_epsilon=-1.0)


def test_single_base_has_zero_pair_contact_but_finite_local_fields():
    features = rap_contact_features("A")
    assert features.rap_contact_energy == 0.0
    assert features.rap_contact_mean == 0.0
    assert features.contact_h > 0.0
    assert features.contact_b == 0.0
    assert features.contact_contrast == 0.0


def test_longer_sequence_has_finite_and_reproducible_features():
    first = rap_contact_features("GAA")
    second = rap_contact_features("GAA")
    assert first == second
    assert np.isfinite(first.as_array()).all()
    assert first.rap_contact_energy > 0.0
    assert first.contact_distance > 0.0
