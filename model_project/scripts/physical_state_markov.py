"""Motif-blind Markov grammar over literature-derived interaction states."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Iterable

import numpy as np
from sklearn.cluster import AgglomerativeClustering

from .physics import EPS, STACK, normalize_sequence


BASES = "ACGT"
DIMERS = tuple("".join(item) for item in product(BASES, repeat=2))


def dimer_physics_table() -> tuple[np.ndarray, np.ndarray]:
    """Return raw and standardized PMF/stacking vectors for all dimers."""
    raw = []
    for dimer in DIMERS:
        pll_preference = float(
            np.mean(
                [
                    (EPS[base]["DNA"] - EPS[base]["RNA"]) / 2.0
                    for base in dimer
                ]
            )
        )
        raw.append(
            [
                pll_preference,
                abs(STACK[dimer]["DNA"]),
                STACK[dimer]["RNA"] - STACK[dimer]["DNA"],
            ]
        )
    values = np.asarray(raw, dtype=np.float64)
    scale = values.std(axis=0)
    standardized = (values - values.mean(axis=0)) / np.where(scale > 0, scale, 1.0)
    return values, standardized


@dataclass(frozen=True)
class PhysicalStateMap:
    """Label-independent mapping from each dimer to a physical state."""

    n_states: int
    dimer_to_state: dict[str, int]
    centroids_raw: np.ndarray

    def encode(self, sequence: str) -> np.ndarray:
        seq = normalize_sequence(sequence)
        return np.asarray(
            [
                self.dimer_to_state[seq[index : index + 2]]
                for index in range(len(seq) - 1)
            ],
            dtype=np.int64,
        )

    def state_table(self) -> list[dict[str, float | int | str]]:
        raw, _ = dimer_physics_table()
        rows = []
        for index, dimer in enumerate(DIMERS):
            rows.append(
                {
                    "dimer": dimer,
                    "physical_state": self.dimer_to_state[dimer],
                    "pll_preference": float(raw[index, 0]),
                    "dna_stack_magnitude": float(raw[index, 1]),
                    "rna_minus_dna_stack": float(raw[index, 2]),
                }
            )
        return rows


def build_physical_state_map(n_states: int = 3) -> PhysicalStateMap:
    """Cluster dimers using literature values only, before labels are read."""
    if not 2 <= n_states <= len(DIMERS):
        raise ValueError("n_states must be between 2 and 16")
    raw, standardized = dimer_physics_table()
    original = AgglomerativeClustering(
        n_clusters=n_states,
        linkage="ward",
    ).fit_predict(standardized)
    original_centroids = np.vstack(
        [raw[original == state].mean(axis=0) for state in range(n_states)]
    )
    order = sorted(
        range(n_states),
        key=lambda state: (
            original_centroids[state, 1],
            original_centroids[state, 0],
            original_centroids[state, 2],
        ),
    )
    relabel = {old: new for new, old in enumerate(order)}
    labels = np.asarray([relabel[int(state)] for state in original], dtype=np.int64)
    centroids = np.vstack(
        [raw[labels == state].mean(axis=0) for state in range(n_states)]
    )
    return PhysicalStateMap(
        n_states=n_states,
        dimer_to_state={
            dimer: int(labels[index]) for index, dimer in enumerate(DIMERS)
        },
        centroids_raw=centroids,
    )


@dataclass
class PhysicalStateMarkovContext:
    """Class-conditional Markov model over local physical states."""

    state_map: PhysicalStateMap
    order: int
    alpha: float
    counts: np.ndarray
    probabilities: np.ndarray

    @property
    def n_contexts(self) -> int:
        return self.state_map.n_states**self.order

    def _context_index(self, context: np.ndarray) -> int:
        index = 0
        for state in context:
            index = index * self.state_map.n_states + int(state)
        return index

    def score_total(self, sequence: str) -> float:
        states = self.state_map.encode(sequence)
        score = 0.0
        for index in range(self.order, len(states)):
            context = self._context_index(states[index - self.order : index])
            next_state = int(states[index])
            score += np.log(
                self.probabilities[1, context, next_state]
                / self.probabilities[0, context, next_state]
            )
        return float(score)

    def score(self, sequence: str) -> float:
        states = self.state_map.encode(sequence)
        transitions = max(len(states) - self.order, 1)
        return self.score_total(sequence) / transitions

    def score_many(self, sequences: Iterable[str]) -> np.ndarray:
        return np.asarray([self.score(sequence) for sequence in sequences])

    def transition_table(self) -> list[dict[str, float | int | str]]:
        rows: list[dict[str, float | int | str]] = []
        for context_index in range(self.n_contexts):
            digits = []
            remaining = context_index
            for _ in range(self.order):
                digits.append(remaining % self.state_map.n_states)
                remaining //= self.state_map.n_states
            context_states = tuple(reversed(digits))
            context = "-".join(str(value) for value in context_states)
            for next_state in range(self.state_map.n_states):
                p_single = self.probabilities[0, context_index, next_state]
                p_core = self.probabilities[1, context_index, next_state]
                rows.append(
                    {
                        "context_states": context,
                        "next_state": next_state,
                        "single_count": int(
                            self.counts[0, context_index, next_state]
                        ),
                        "core_shell_count": int(
                            self.counts[1, context_index, next_state]
                        ),
                        "P_next_single": float(p_single),
                        "P_next_core_shell": float(p_core),
                        "log_odds_contribution": float(np.log(p_core / p_single)),
                    }
                )
        return rows


def fit_physical_state_markov(
    sequences: Iterable[str],
    labels: np.ndarray,
    state_map: PhysicalStateMap,
    order: int = 1,
    alpha: float = 1.0,
) -> PhysicalStateMarkovContext:
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    if alpha <= 0:
        raise ValueError("alpha must be positive")
    normalized = [normalize_sequence(sequence) for sequence in sequences]
    labels = np.asarray(labels, dtype=int)
    if len(normalized) != len(labels):
        raise ValueError("sequences and labels must have the same length")
    if set(np.unique(labels)) - {0, 1}:
        raise ValueError("labels must be binary values 0 and 1")

    n_contexts = state_map.n_states**order
    counts = np.zeros(
        (2, n_contexts, state_map.n_states),
        dtype=np.int64,
    )
    helper = PhysicalStateMarkovContext(
        state_map=state_map,
        order=order,
        alpha=alpha,
        counts=counts,
        probabilities=np.empty_like(counts, dtype=np.float64),
    )
    for sequence, label in zip(normalized, labels):
        states = state_map.encode(sequence)
        for index in range(order, len(states)):
            context = helper._context_index(states[index - order : index])
            counts[label, context, int(states[index])] += 1

    smoothed = counts.astype(np.float64) + alpha
    probabilities = smoothed / smoothed.sum(axis=2, keepdims=True)
    return PhysicalStateMarkovContext(
        state_map=state_map,
        order=order,
        alpha=float(alpha),
        counts=counts,
        probabilities=probabilities,
    )
