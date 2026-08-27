"""Interpretable second-order Markov context model for DNA sequences."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .physics import normalize_sequence


BASES = "ACGT"
CONTEXTS = tuple(left + right for left in BASES for right in BASES)
TRIMERS = tuple(context + base for context in CONTEXTS for base in BASES)
CONTEXT_INDEX = {context: index for index, context in enumerate(CONTEXTS)}
BASE_INDEX = {base: index for index, base in enumerate(BASES)}


@dataclass
class SecondOrderMarkovContext:
    """Class-conditional P(next base | previous two bases) model."""

    alpha: float
    counts: np.ndarray
    probabilities: np.ndarray

    def score_total(self, sequence: str) -> float:
        """Return the summed core-shell vs single-phase log-likelihood ratio."""
        seq = normalize_sequence(sequence)
        score = 0.0
        for index in range(2, len(seq)):
            context = CONTEXT_INDEX[seq[index - 2 : index]]
            base = BASE_INDEX[seq[index]]
            score += np.log(
                self.probabilities[1, context, base]
                / self.probabilities[0, context, base]
            )
        return float(score)

    def score(self, sequence: str) -> float:
        """Return the mean per-transition log-likelihood ratio.

        Sequence length is already retained by delta_eps and delta_stack. The
        Markov feature is normalized so it represents local grammar preference
        instead of counting chain length a second time.
        """
        seq = normalize_sequence(sequence)
        transitions = max(len(seq) - 2, 1)
        return self.score_total(seq) / transitions

    def score_many(self, sequences: Iterable[str]) -> np.ndarray:
        return np.asarray([self.score(sequence) for sequence in sequences])

    def trimer_table(self) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for context in CONTEXTS:
            context_index = CONTEXT_INDEX[context]
            for base in BASES:
                base_index = BASE_INDEX[base]
                p_single = self.probabilities[0, context_index, base_index]
                p_core = self.probabilities[1, context_index, base_index]
                rows.append(
                    {
                        "trimer": context + base,
                        "single_count": int(
                            self.counts[0, context_index, base_index]
                        ),
                        "core_shell_count": int(
                            self.counts[1, context_index, base_index]
                        ),
                        "P_next_given_context_single": float(p_single),
                        "P_next_given_context_core_shell": float(p_core),
                        "log_odds_contribution": float(np.log(p_core / p_single)),
                    }
                )
        return rows


def fit_second_order_markov(
    sequences: Iterable[str],
    labels: np.ndarray,
    alpha: float = 1.0,
) -> SecondOrderMarkovContext:
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    normalized = [normalize_sequence(sequence) for sequence in sequences]
    labels = np.asarray(labels, dtype=int)
    if len(normalized) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("labels must be binary values 0 and 1")

    counts = np.zeros((2, len(CONTEXTS), len(BASES)), dtype=np.int64)
    for sequence, label in zip(normalized, labels):
        for index in range(2, len(sequence)):
            context = CONTEXT_INDEX[sequence[index - 2 : index]]
            base = BASE_INDEX[sequence[index]]
            counts[label, context, base] += 1

    smoothed = counts.astype(np.float64) + alpha
    probabilities = smoothed / smoothed.sum(axis=2, keepdims=True)
    return SecondOrderMarkovContext(
        alpha=float(alpha),
        counts=counts,
        probabilities=probabilities,
    )
