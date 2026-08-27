"""Continuous sticker-spacer descriptors derived only from physical fields.

The descriptors in this module never inspect nucleotide identities as model
features. Base and dimer identities are used only to look up the fixed PMF and
stacking values in ``physics.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from .physics import (
    EPS,
    STACK,
    _dimer_in_homopolymer_run,
    _is_middle_of_homopolymer,
    normalize_sequence,
)


CONTACT_EXPONENT = 1.5
LOCAL_POWER_EXPONENT = 1.5

HETEROTYPIC_FIELD = {
    base: (values["DNA"] - values["RNA"]) / 2.0
    for base, values in EPS.items()
}
DNA_STACK_MAGNITUDE = {
    dimer: abs(values["DNA"]) for dimer, values in STACK.items()
}
FAVORABLE_STACK_CONTRAST = {
    dimer: max(values["DNA"] - values["RNA"], 0.0)
    for dimer, values in STACK.items()
}

_HETEROTYPIC_MAX = max(HETEROTYPIC_FIELD.values())
_DNA_STACK_MAX = max(DNA_STACK_MAGNITUDE.values())
_FAVORABLE_CONTRAST_MAX = max(FAVORABLE_STACK_CONTRAST.values())

BOND_SUPPORT = {
    dimer: float(
        np.sqrt(
            (DNA_STACK_MAGNITUDE[dimer] / _DNA_STACK_MAX)
            * (FAVORABLE_STACK_CONTRAST[dimer] / _FAVORABLE_CONTRAST_MAX)
        )
    )
    for dimer in STACK
}

COOPERATIVE_FEATURE_NAMES = (
    "sticker_total",
    "sticker_power",
    "adjacent_cooperation",
    "pair_contact",
    "effective_sticker_count",
    "contact_per_sticker",
    "contact_enrichment",
)

MULTIVALENCY_FEATURE_NAMES = (
    "effective_sticker_count",
    "contact_per_sticker",
    "contact_enrichment",
)


def dimer_physics_rows() -> list[dict[str, float | str]]:
    """Return the fixed, label-independent 16-dimer physical lookup table."""
    rows: list[dict[str, float | str]] = []
    for dimer in sorted(STACK):
        left, right = dimer
        rows.append(
            {
                "dimer": dimer,
                "left_heterotypic_field": HETEROTYPIC_FIELD[left],
                "right_heterotypic_field": HETEROTYPIC_FIELD[right],
                "mean_heterotypic_field": (
                    HETEROTYPIC_FIELD[left] + HETEROTYPIC_FIELD[right]
                )
                / 2.0,
                "dna_stack_magnitude": DNA_STACK_MAGNITUDE[dimer],
                "rna_stack_magnitude": abs(STACK[dimer]["RNA"]),
                "signed_dna_minus_rna_stack": (
                    STACK[dimer]["DNA"] - STACK[dimer]["RNA"]
                ),
                "favorable_rna_over_dna_contrast": (
                    FAVORABLE_STACK_CONTRAST[dimer]
                ),
                "bond_support": BOND_SUPPORT[dimer],
            }
        )
    return rows


def bond_support_profile(
    sequence: str,
    apply_run_bonus: bool = True,
) -> np.ndarray:
    """Return favorable homotypic support for every adjacent dimer.

    ``BOND_SUPPORT`` is an AND-like geometric mean of DNA stacking magnitude
    and the signed, favorable RNA-over-DNA stacking contrast. A dimer whose
    contrast has the unfavorable sign receives zero support instead of being
    promoted by an absolute value.
    """
    seq = normalize_sequence(sequence)
    profile = np.zeros(max(len(seq) - 1, 0), dtype=np.float64)
    for index in range(len(seq) - 1):
        multiplier = (
            1.50
            if apply_run_bonus and _dimer_in_homopolymer_run(seq, index)
            else 1.0
        )
        profile[index] = BOND_SUPPORT[seq[index : index + 2]] * multiplier
    return profile


def local_sticker_profile(
    sequence: str,
    apply_run_bonus: bool = True,
) -> np.ndarray:
    """Return a continuous physical sticker score for every internal site.

    For internal base ``i``:

        s_i = H_i / H_max * sqrt(B_(i-1,i) * B_(i,i+1))

    ``H_i`` is the local PLL RNA-vs-DNA preference and ``B`` is favorable
    homotypic bond support. This is a site-centered AND rule: a strong PLL
    field cannot compensate for a missing favorable bond on either side.
    """
    seq = normalize_sequence(sequence)
    if len(seq) < 3:
        return np.zeros(0, dtype=np.float64)

    bonds = bond_support_profile(seq, apply_run_bonus=apply_run_bonus)
    scores = np.zeros(len(seq) - 2, dtype=np.float64)
    for internal_index, sequence_index in enumerate(range(1, len(seq) - 1)):
        multiplier = (
            1.75
            if apply_run_bonus
            and _is_middle_of_homopolymer(seq, sequence_index)
            else 1.0
        )
        heterotypic = (
            HETEROTYPIC_FIELD[seq[sequence_index]]
            / _HETEROTYPIC_MAX
            * multiplier
        )
        scores[internal_index] = heterotypic * np.sqrt(
            bonds[sequence_index - 1] * bonds[sequence_index]
        )
    return scores


def _pair_contact(
    stickers: np.ndarray,
    contact_exponent: float,
) -> float:
    total = 0.0
    for left in range(len(stickers)):
        for right in range(left + 1, len(stickers)):
            separation = right - left
            total += (
                stickers[left]
                * stickers[right]
                * separation ** (-contact_exponent)
            )
    return float(total)


def _randomized_pair_expectation(
    stickers: np.ndarray,
    contact_exponent: float,
) -> float:
    """Expected contact score after randomly permuting the same site scores."""
    count = len(stickers)
    if count < 2:
        return 0.0
    total = float(stickers.sum())
    sum_squares = float(np.dot(stickers, stickers))
    mean_pair_product = (total * total - sum_squares) / (
        count * (count - 1)
    )
    kernel_sum = sum(
        (count - separation) * separation ** (-contact_exponent)
        for separation in range(1, count)
    )
    return float(mean_pair_product * kernel_sum)


@dataclass(frozen=True)
class CooperativeStickerFeatures:
    sticker_total: float
    sticker_power: float
    adjacent_cooperation: float
    pair_contact: float
    effective_sticker_count: float
    contact_per_sticker: float
    contact_enrichment: float

    def as_array(self) -> np.ndarray:
        return np.asarray(
            [getattr(self, name) for name in COOPERATIVE_FEATURE_NAMES],
            dtype=np.float64,
        )


def cooperative_sticker_features(
    sequence: str,
    contact_exponent: float = CONTACT_EXPONENT,
    local_power_exponent: float = LOCAL_POWER_EXPONENT,
    apply_run_bonus: bool = True,
) -> CooperativeStickerFeatures:
    """Summarize additive, multivalent, and arrangement-dependent physics."""
    if contact_exponent <= 0:
        raise ValueError("contact_exponent must be positive")
    if local_power_exponent <= 1:
        raise ValueError("local_power_exponent must be greater than one")

    stickers = local_sticker_profile(
        sequence,
        apply_run_bonus=apply_run_bonus,
    )
    if not len(stickers):
        return CooperativeStickerFeatures(*(0.0 for _ in range(7)))

    sticker_total = float(stickers.sum())
    sum_squares = float(np.dot(stickers, stickers))
    sticker_power = float(np.power(stickers, local_power_exponent).sum())
    adjacent = (
        float(np.dot(stickers[:-1], stickers[1:]))
        if len(stickers) > 1
        else 0.0
    )
    pair_contact = _pair_contact(stickers, contact_exponent)
    effective_count = (
        sticker_total * sticker_total / sum_squares
        if sum_squares > 0
        else 0.0
    )
    contact_per_sticker = (
        pair_contact / sticker_total if sticker_total > 0 else 0.0
    )
    expected_contact = _randomized_pair_expectation(
        stickers,
        contact_exponent,
    )
    contact_enrichment = (
        pair_contact / expected_contact if expected_contact > 0 else 0.0
    )
    return CooperativeStickerFeatures(
        sticker_total=sticker_total,
        sticker_power=sticker_power,
        adjacent_cooperation=adjacent,
        pair_contact=pair_contact,
        effective_sticker_count=effective_count,
        contact_per_sticker=contact_per_sticker,
        contact_enrichment=contact_enrichment,
    )


def cooperative_feature_vector(sequence: str) -> np.ndarray:
    return cooperative_sticker_features(sequence).as_array()


def cooperative_feature_matrix(sequences: Iterable[str]) -> np.ndarray:
    return np.vstack(
        [cooperative_feature_vector(sequence) for sequence in sequences]
    )


def multivalency_feature_matrix(sequences: Iterable[str]) -> np.ndarray:
    matrix = cooperative_feature_matrix(sequences)
    indices = [
        COOPERATIVE_FEATURE_NAMES.index(name)
        for name in MULTIVALENCY_FEATURE_NAMES
    ]
    return matrix[:, indices]
