"""Continuous local-context model over PMF and stacking energy fields."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
from sklearn.covariance import LedoitWolf

from .physical_state_markov import DIMERS, dimer_physics_table
from .physics import normalize_sequence


_RAW_DIMER_PHYSICS, _STANDARD_DIMER_PHYSICS = dimer_physics_table()
_DIMER_VECTOR = {
    dimer: _STANDARD_DIMER_PHYSICS[index]
    for index, dimer in enumerate(DIMERS)
}


def local_physical_vectors(sequence: str) -> np.ndarray:
    """Return one standardized three-component literature vector per dimer."""
    seq = normalize_sequence(sequence)
    if len(seq) < 2:
        return np.zeros((0, 3), dtype=np.float64)
    return np.vstack(
        [
            _DIMER_VECTOR[seq[index : index + 2]]
            for index in range(len(seq) - 1)
        ]
    )


def physical_windows(sequence: str, order: int = 1) -> np.ndarray:
    """Return overlapping continuous interaction windows.

    ``order=1`` joins two neighboring dimer vectors and therefore describes a
    three-base local context without exposing base identity. ``order=2`` joins
    three neighboring dimer vectors and describes a four-base context.
    """
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    vectors = local_physical_vectors(sequence)
    width = order + 1
    if len(vectors) < width:
        return np.zeros((0, 3 * width), dtype=np.float64)
    return np.vstack(
        [
            vectors[index : index + width].reshape(-1)
            for index in range(len(vectors) - width + 1)
        ]
    )


@dataclass
class GaussianClassDensity:
    location: np.ndarray
    precision: np.ndarray
    log_determinant: float

    def log_density(self, values: np.ndarray) -> np.ndarray:
        if len(values) == 0:
            return np.zeros(0, dtype=np.float64)
        centered = values - self.location
        quadratic = np.einsum(
            "ni,ij,nj->n",
            centered,
            self.precision,
            centered,
        )
        dimension = values.shape[1]
        return -0.5 * (
            dimension * np.log(2.0 * np.pi)
            + self.log_determinant
            + quadratic
        )


@dataclass
class PhysicalWindowContext:
    """Class-conditional Gaussian density over local energy-field windows."""

    order: int
    densities: tuple[GaussianClassDensity, GaussianClassDensity]

    def score_total(self, sequence: str) -> float:
        windows = physical_windows(sequence, self.order)
        if len(windows) == 0:
            return 0.0
        single = self.densities[0].log_density(windows)
        core = self.densities[1].log_density(windows)
        return float(np.sum(core - single))

    def score(self, sequence: str) -> float:
        windows = physical_windows(sequence, self.order)
        if len(windows) == 0:
            return 0.0
        single = self.densities[0].log_density(windows)
        core = self.densities[1].log_density(windows)
        return float(np.mean(core - single))

    def score_many(self, sequences: Iterable[str]) -> np.ndarray:
        return np.asarray([self.score(sequence) for sequence in sequences])


def _fit_density(values: np.ndarray) -> GaussianClassDensity:
    if len(values) < 2:
        raise ValueError("At least two local windows are required per class")
    estimator = LedoitWolf(assume_centered=False).fit(values)
    sign, log_determinant = np.linalg.slogdet(estimator.covariance_)
    if sign <= 0:
        raise ValueError("Regularized covariance must be positive definite")
    return GaussianClassDensity(
        location=estimator.location_.astype(np.float64),
        precision=estimator.precision_.astype(np.float64),
        log_determinant=float(log_determinant),
    )


def fit_physical_window_context(
    sequences: Iterable[str],
    labels: np.ndarray,
    order: int = 1,
) -> PhysicalWindowContext:
    normalized = [normalize_sequence(sequence) for sequence in sequences]
    labels = np.asarray(labels, dtype=int)
    if len(normalized) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("labels must be binary values 0 and 1")

    class_windows = []
    for label in (0, 1):
        windows = [
            physical_windows(sequence, order)
            for sequence, sequence_label in zip(normalized, labels)
            if sequence_label == label
        ]
        nonempty = [item for item in windows if len(item)]
        if not nonempty:
            raise ValueError(f"No physical windows available for class {label}")
        class_windows.append(np.vstack(nonempty))
    return PhysicalWindowContext(
        order=order,
        densities=(
            _fit_density(class_windows[0]),
            _fit_density(class_windows[1]),
        ),
    )
