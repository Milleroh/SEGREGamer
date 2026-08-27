"""RAP-inspired, label-independent sequence-order descriptors.

The RAP paper supplies a position-dependent accessibility weight, not a
complete classifier for the Guo DNA/RNA--PLL system.  This module therefore
keeps two layers separate:

* ``rap_*`` fields: Gaussian-chain residue accessibility weights derived from
  Eq. (8)--(10) of de Souza et al. (arXiv:2603.12534v1).
* ``order_*`` fields: explicit local GAA/A-run grammar needed to tell apart
  insertion variants that have similar composition and global physics.

No labels are used when constructing these descriptors.
"""

from __future__ import annotations

from dataclasses import dataclass
import re

import numpy as np

from .physics import normalize_sequence


@dataclass(frozen=True)
class SequenceOrderFeatures:
    """Position and local-order features for one normalized sequence."""

    rap_A_mass: float
    rap_A_center: float
    rap_GAA_mass: float
    rap_GAA_center: float
    rap_GAA_contact: float
    gaa_count: float
    gaa_first_position: float
    gaa_last_position: float
    gaa_gap_mean: float
    gaa_gap_std: float
    gaa_gap_min: float
    gaa_gap_max: float
    agaa_count: float
    gaaa_count: float
    aaaa_count: float
    max_A_run: float
    N_terminal_A_run: float
    C_terminal_A_run: float

    def as_dict(self) -> dict[str, float]:
        return {
            field: float(getattr(self, field))
            for field in self.__dataclass_fields__
        }

    def as_array(self) -> np.ndarray:
        return np.asarray(list(self.as_dict().values()), dtype=float)


FEATURE_NAMES = tuple(SequenceOrderFeatures.__dataclass_fields__)


def rap_position_weights(length: int, exponent: float = 1.5) -> np.ndarray:
    """Return relative residue-accessibility weights from the Gaussian-chain RAP.

    The common Kuhn-length and 1/3 prefactors cancel in normalized features,
    so the implementation uses the equivalent dimensionless form of Eq. (8):

        sigma_i^2/N = (i/N - 1/2)^2 + (1 - 1/N^2)/12.

    Larger variance means a residue is less buried in the correlation hole and
    therefore more accessible to inter-chain contacts.
    """

    if length <= 0:
        return np.zeros(0, dtype=float)
    if exponent <= 0:
        raise ValueError("exponent must be positive")
    positions = np.arange(1, length + 1, dtype=float)
    sigma2_over_n = (positions / length - 0.5) ** 2 + (1.0 - length ** -2) / 12.0
    return sigma2_over_n ** (-exponent)


def _run_lengths(sequence: str) -> list[tuple[int, int]]:
    return [(match.start(), len(match.group())) for match in re.finditer(r"A+", sequence)]


def _terminal_run(runs: list[tuple[int, int]], length: int, from_start: bool) -> int:
    for start, run_length in runs:
        if from_start and start == 0:
            return run_length
        if not from_start and start + run_length == length:
            return run_length
    return 0


def _gaa_starts(sequence: str) -> np.ndarray:
    return np.asarray([match.start() for match in re.finditer("GAA", sequence)], dtype=int)


def _pair_contact(starts: np.ndarray, weights: np.ndarray) -> float:
    if len(starts) < 2:
        return 0.0
    values = 0.0
    for left in range(len(starts)):
        for right in range(left + 1, len(starts)):
            separation = int(starts[right] - starts[left])
            values += weights[starts[left]] * weights[starts[right]] * separation ** -1.5
    return float(values)


def sequence_order_features(sequence: str) -> SequenceOrderFeatures:
    """Compute RAP and explicit local-order descriptors without labels."""

    seq = normalize_sequence(sequence)
    length = len(seq)
    if length == 0:
        return SequenceOrderFeatures(*(0.0 for _ in FEATURE_NAMES))

    weights = rap_position_weights(length)
    normalized_weights = weights / weights.sum()
    positions = np.linspace(0.0, 1.0, length) if length > 1 else np.zeros(1)
    A = np.fromiter((base == "A" for base in seq), dtype=float)
    gaa_starts = _gaa_starts(seq)
    gaa_weights = weights[gaa_starts] if len(gaa_starts) else np.zeros(0)
    gaa_weight_sum = float(gaa_weights.sum())
    gaa_position = positions[gaa_starts] if len(gaa_starts) else np.zeros(0)
    gaps = np.diff(gaa_starts).astype(float) if len(gaa_starts) > 1 else np.zeros(0)
    runs = _run_lengths(seq)

    return SequenceOrderFeatures(
        rap_A_mass=float(np.dot(A, normalized_weights)),
        rap_A_center=float(np.dot(A * normalized_weights, positions) / max(np.dot(A, normalized_weights), 1e-12)),
        rap_GAA_mass=gaa_weight_sum / float(weights.sum()) if len(gaa_starts) else 0.0,
        rap_GAA_center=float(np.dot(gaa_weights / max(gaa_weight_sum, 1e-12), gaa_position)) if len(gaa_starts) else 0.0,
        rap_GAA_contact=_pair_contact(gaa_starts, weights),
        gaa_count=float(len(gaa_starts)),
        gaa_first_position=float(gaa_starts[0] / max(length - 1, 1)) if len(gaa_starts) else 0.0,
        gaa_last_position=float(gaa_starts[-1] / max(length - 1, 1)) if len(gaa_starts) else 0.0,
        gaa_gap_mean=float(gaps.mean()) if len(gaps) else 0.0,
        gaa_gap_std=float(gaps.std()) if len(gaps) else 0.0,
        gaa_gap_min=float(gaps.min()) if len(gaps) else 0.0,
        gaa_gap_max=float(gaps.max()) if len(gaps) else 0.0,
        agaa_count=float(seq.count("AGAA")),
        gaaa_count=float(seq.count("GAAA")),
        aaaa_count=float(seq.count("AAAA")),
        max_A_run=float(max((run_length for _, run_length in runs), default=0)),
        N_terminal_A_run=float(_terminal_run(runs, length, True)),
        C_terminal_A_run=float(_terminal_run(runs, length, False)),
    )


def sequence_order_feature_matrix(sequences: list[str] | np.ndarray) -> np.ndarray:
    """Return rows in the stable ``FEATURE_NAMES`` order."""

    return np.vstack([sequence_order_features(sequence).as_array() for sequence in sequences])
