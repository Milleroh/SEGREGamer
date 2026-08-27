"""Mechanistic two-drive descriptors for SEGREGamer phase prediction.

The descriptors are fixed algebraic combinations of the two extensive
interaction drives already used by the project. They do not inspect motif
identity, motif spacing, or Fig4c labels.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from .physics import physics_features


GATE_NAMES = ("harmonic_drive", "drive_balance")


def gate_features_from_physics(physics: np.ndarray) -> np.ndarray:
    """Return harmonic bottleneck strength and two-drive balance.

    ``delta_eps`` is treated as the PLL RNA-vs-DNA heterotypic drive and
    ``-delta_stack`` as the DNA/RNA homotypic-separation drive. The harmonic
    mean is limited by the weaker drive, while the dimensionless balance is 1
    only when the two drives are equal.
    """
    values = np.asarray(physics, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] < 2:
        raise ValueError("physics must contain delta_eps and delta_stack")

    heterotypic = np.maximum(values[:, 0], 0.0)
    separation = np.maximum(-values[:, 1], 0.0)
    denominator = heterotypic + separation
    harmonic = np.divide(
        2.0 * heterotypic * separation,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    balance = np.divide(
        2.0 * np.minimum(heterotypic, separation),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    return np.column_stack([harmonic, balance])


def gate_features(sequence: str) -> np.ndarray:
    return gate_features_from_physics(physics_features(sequence))[0]


def gate_feature_matrix(sequences: Iterable[str]) -> np.ndarray:
    physics = np.vstack([physics_features(sequence) for sequence in sequences])
    return gate_features_from_physics(physics)
