"""Contour-distance grammar over literature-derived local interaction states.

The encoder never receives nucleotide identities, motif counts, or explicit
motif gaps. Each outgoing dinucleotide is first mapped to a label-independent
physical state using the PMF/stacking vector defined in
``physical_state_markov``. The supervised component then learns which pairs of
physical states occur at each contour separation in the two phase classes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .physical_state_markov import PhysicalStateMap
from .physics import normalize_sequence


@dataclass
class PhysicalPairContext:
    """Class-conditional state-pair probabilities resolved by contour lag."""

    state_map: PhysicalStateMap
    lags: tuple[int, ...]
    alpha: float
    contact_exponent: float
    counts: np.ndarray
    probabilities: np.ndarray

    def score_by_lag(self, sequence: str) -> np.ndarray:
        states = self.state_map.encode(sequence)
        output = np.zeros(len(self.lags), dtype=np.float64)
        for lag_index, lag in enumerate(self.lags):
            if lag >= len(states):
                continue
            left = states[:-lag]
            right = states[lag:]
            contributions = np.log(
                self.probabilities[1, lag_index, left, right]
                / self.probabilities[0, lag_index, left, right]
            )
            output[lag_index] = float(np.mean(contributions))
        return output

    def score(self, sequence: str) -> float:
        states = self.state_map.encode(sequence)
        by_lag = self.score_by_lag(sequence)
        available = np.asarray(
            [lag < len(states) for lag in self.lags], dtype=bool
        )
        if not np.any(available):
            return 0.0
        weights = np.asarray(
            [lag ** (-self.contact_exponent) for lag in self.lags],
            dtype=np.float64,
        )
        return float(np.average(by_lag[available], weights=weights[available]))

    def score_many(self, sequences: Iterable[str]) -> np.ndarray:
        return np.asarray([self.score(sequence) for sequence in sequences])

    def lag_matrix(self, sequences: Iterable[str]) -> np.ndarray:
        return np.vstack([self.score_by_lag(sequence) for sequence in sequences])

    def pair_table(self) -> list[dict[str, float | int]]:
        rows: list[dict[str, float | int]] = []
        for lag_index, lag in enumerate(self.lags):
            for left in range(self.state_map.n_states):
                for right in range(self.state_map.n_states):
                    p_single = self.probabilities[0, lag_index, left, right]
                    p_core = self.probabilities[1, lag_index, left, right]
                    rows.append(
                        {
                            "contour_lag": lag,
                            "left_state": left,
                            "right_state": right,
                            "single_count": int(
                                self.counts[0, lag_index, left, right]
                            ),
                            "core_shell_count": int(
                                self.counts[1, lag_index, left, right]
                            ),
                            "P_right_single": float(p_single),
                            "P_right_core_shell": float(p_core),
                            "log_odds_contribution": float(
                                np.log(p_core / p_single)
                            ),
                        }
                    )
        return rows


def fit_physical_pair_context(
    sequences: Iterable[str],
    labels: np.ndarray,
    state_map: PhysicalStateMap,
    lags: Iterable[int] = range(1, 13),
    alpha: float = 1.0,
    contact_exponent: float = 1.5,
) -> PhysicalPairContext:
    """Fit a leakage-safe physical state-pair model.

    For each lag and starting state, probabilities are normalized over the
    ending state. The fixed ``lag**(-3/2)`` default in the scalar score is the
    ideal-chain contact scaling; the lag-resolved vector remains available so
    a downstream model can test whether a specific separation is informative.
    """

    normalized = [normalize_sequence(sequence) for sequence in sequences]
    labels = np.asarray(labels, dtype=int)
    lag_values = tuple(int(lag) for lag in lags)
    if len(normalized) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("labels must be binary values 0 and 1")
    if not lag_values or any(lag <= 0 for lag in lag_values):
        raise ValueError("lags must contain positive integers")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    if contact_exponent <= 0:
        raise ValueError("contact_exponent must be positive")

    counts = np.zeros(
        (
            2,
            len(lag_values),
            state_map.n_states,
            state_map.n_states,
        ),
        dtype=np.int64,
    )
    for sequence, label in zip(normalized, labels):
        states = state_map.encode(sequence)
        for lag_index, lag in enumerate(lag_values):
            if lag >= len(states):
                continue
            for left, right in zip(states[:-lag], states[lag:]):
                counts[label, lag_index, int(left), int(right)] += 1

    smoothed = counts.astype(np.float64) + alpha
    probabilities = smoothed / smoothed.sum(axis=3, keepdims=True)
    return PhysicalPairContext(
        state_map=state_map,
        lags=lag_values,
        alpha=float(alpha),
        contact_exponent=float(contact_exponent),
        counts=counts,
        probabilities=probabilities,
    )
