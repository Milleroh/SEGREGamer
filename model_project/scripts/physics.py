"""Canonical sequence normalization and physics feature calculations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np


EPS = {
    base: {"RNA": rna, "DNA": dna}
    for base, rna, dna in [
        ("A", -3.436, -2.890),
        ("C", -3.827, -3.355),
        ("G", -5.125, -3.398),
        ("T", -2.672, -2.354),
    ]
}

STACK = {
    "AA": {"DNA": -0.89, "RNA": -1.64},
    "AC": {"DNA": -0.72, "RNA": -1.25},
    "AG": {"DNA": -1.26, "RNA": -1.72},
    "AT": {"DNA": -1.50, "RNA": -1.36},
    "CA": {"DNA": -0.27, "RNA": -0.60},
    "CC": {"DNA": 0.00, "RNA": -0.37},
    "CG": {"DNA": -0.40, "RNA": -0.83},
    "CT": {"DNA": -0.68, "RNA": -0.50},
    "GA": {"DNA": -1.26, "RNA": -2.13},
    "GC": {"DNA": -1.52, "RNA": -1.78},
    "GG": {"DNA": -1.65, "RNA": -1.87},
    "GT": {"DNA": -1.59, "RNA": -1.52},
    "TA": {"DNA": -0.29, "RNA": -0.51},
    "TC": {"DNA": -0.23, "RNA": -0.38},
    "TG": {"DNA": -0.37, "RNA": -0.53},
    "TT": {"DNA": -0.57, "RNA": -0.06},
}

PHYSICS_NAMES = ("delta_eps", "delta_stack", "stack_mean")
GRAMMAR_NAMES = ("P_SS", "P_WW")
CONTACT_LAGS = tuple(range(1, 13))
STICKER_DIMERS = {
    dimer for dimer, values in STACK.items() if abs(values["DNA"]) >= 1.0
}

_EPS_RMS = float(
    np.sqrt(
        np.mean(
            [
                ((values["DNA"] - values["RNA"]) / 2.0) ** 2
                for values in EPS.values()
            ]
        )
    )
)
_DNA_STACK_RMS = float(
    np.sqrt(np.mean([values["DNA"] ** 2 for values in STACK.values()]))
)
_STACK_CONTRAST_RMS = float(
    np.sqrt(
        np.mean(
            [
                (values["RNA"] - values["DNA"]) ** 2
                for values in STACK.values()
            ]
        )
    )
)


def normalize_sequence(sequence: str) -> str:
    seq = "".join(str(sequence).upper().split()).replace("U", "T")
    invalid = sorted(set(seq) - set("ACGT"))
    if invalid:
        raise ValueError(f"Unsupported bases in sequence: {invalid}")
    if not seq:
        raise ValueError("Sequence must not be empty")
    return seq


def _is_middle_of_homopolymer(seq: str, index: int) -> bool:
    return (
        0 < index < len(seq) - 1
        and seq[index - 1] == seq[index] == seq[index + 1]
    )


def _dimer_in_homopolymer_run(seq: str, index: int) -> bool:
    left, right = seq[index], seq[index + 1]
    if left != right:
        return False
    return (
        (index > 0 and seq[index - 1] == left)
        or (index + 2 < len(seq) and seq[index + 2] == left)
    )


def delta_eps(sequence: str) -> float:
    """PLL RNA-vs-DNA attraction difference with the fixed 1.75 run bonus."""
    seq = normalize_sequence(sequence)
    total_rna = 0.0
    total_dna = 0.0
    for index, base in enumerate(seq):
        multiplier = 1.75 if _is_middle_of_homopolymer(seq, index) else 1.0
        total_rna += EPS[base]["RNA"] * multiplier
        total_dna += EPS[base]["DNA"] * multiplier
    return (total_dna - total_rna) / 2.0


def delta_stack(sequence: str) -> float:
    """RNA-DNA stacking difference with the fixed 1.50 run bonus."""
    seq = normalize_sequence(sequence)
    total_rna = 0.0
    total_dna = 0.0
    for index in range(len(seq) - 1):
        dimer = seq[index : index + 2]
        multiplier = 1.50 if _dimer_in_homopolymer_run(seq, index) else 1.0
        total_rna += STACK[dimer]["RNA"] * multiplier
        total_dna += STACK[dimer]["DNA"] * multiplier
    return total_rna - total_dna


def stack_mean(sequence: str) -> float:
    seq = normalize_sequence(sequence)
    if len(seq) < 2:
        return 0.0
    return float(
        np.mean(
            [abs(STACK[seq[index : index + 2]]["DNA"]) for index in range(len(seq) - 1)]
        )
    )


def sticker_pattern(sequence: str) -> list[str]:
    seq = normalize_sequence(sequence)
    return [
        "S" if seq[index : index + 2] in STICKER_DIMERS else "W"
        for index in range(len(seq) - 1)
    ]


def grammar_features(sequence: str) -> tuple[float, float]:
    pattern = sticker_pattern(sequence)
    ss = sw = ws = ww = 0
    for left, right in zip(pattern, pattern[1:]):
        if left == "S" and right == "S":
            ss += 1
        elif left == "S" and right == "W":
            sw += 1
        elif left == "W" and right == "S":
            ws += 1
        else:
            ww += 1
    p_ss = ss / (ss + sw) if ss + sw else 0.0
    p_ww = ww / (ww + ws) if ww + ws else 0.0
    return p_ss, p_ww


def physics_features(sequence: str) -> np.ndarray:
    return np.asarray(
        [delta_eps(sequence), delta_stack(sequence), stack_mean(sequence)],
        dtype=np.float64,
    )


def legacy_features(sequence: str) -> np.ndarray:
    return np.concatenate([physics_features(sequence), grammar_features(sequence)])


def sequence_channels(sequence: str) -> np.ndarray:
    """Return the fixed seven-channel representation with shape (7, length)."""
    seq = normalize_sequence(sequence)
    channels = np.zeros((7, len(seq)), dtype=np.float32)
    base_index = {base: index for index, base in enumerate("ACGT")}
    for index, base in enumerate(seq):
        channels[base_index[base], index] = 1.0
        channels[4, index] = (EPS[base]["DNA"] - EPS[base]["RNA"]) / 2.0
        if index < len(seq) - 1:
            dimer = seq[index : index + 2]
            channels[5, index] = abs(STACK[dimer]["DNA"])
            channels[6, index] = STACK[dimer]["RNA"] - STACK[dimer]["DNA"]
    return channels


def local_interaction_channels(sequence: str) -> np.ndarray:
    """Return three local physical fields with shape (3, length).

    The channels are the site-level PLL RNA-vs-DNA preference, DNA stacking
    magnitude for the outgoing dimer, and the local RNA-DNA stacking
    difference. No motif identity or GAA count is supplied.
    """
    return sequence_channels(sequence)[4:, :]


def local_physical_hotspots(sequence: str) -> np.ndarray:
    """Return a motif-blind physical interaction strength for each dimer.

    Each value combines three independently normalized local fields:
    PLL RNA-vs-DNA preference averaged across the two bases, DNA stacking
    magnitude, and RNA-DNA stacking contrast. The fixed homopolymer
    multipliers used by the global physics features are retained.
    """
    seq = normalize_sequence(sequence)
    if len(seq) < 2:
        return np.zeros(0, dtype=np.float64)

    hotspots = np.zeros(len(seq) - 1, dtype=np.float64)
    for index in range(len(seq) - 1):
        left = seq[index]
        right = seq[index + 1]
        dimer = seq[index : index + 2]
        left_multiplier = (
            1.75 if _is_middle_of_homopolymer(seq, index) else 1.0
        )
        right_multiplier = (
            1.75 if _is_middle_of_homopolymer(seq, index + 1) else 1.0
        )
        stack_multiplier = (
            1.50 if _dimer_in_homopolymer_run(seq, index) else 1.0
        )

        pll_field = 0.5 * (
            ((EPS[left]["DNA"] - EPS[left]["RNA"]) / 2.0)
            * left_multiplier
            + ((EPS[right]["DNA"] - EPS[right]["RNA"]) / 2.0)
            * right_multiplier
        )
        dna_stack = abs(STACK[dimer]["DNA"]) * stack_multiplier
        stack_contrast = abs(
            STACK[dimer]["RNA"] - STACK[dimer]["DNA"]
        ) * stack_multiplier
        normalized = np.asarray(
            [
                pll_field / _EPS_RMS,
                dna_stack / _DNA_STACK_RMS,
                stack_contrast / _STACK_CONTRAST_RMS,
            ],
            dtype=np.float64,
        )
        hotspots[index] = float(np.sqrt(np.mean(normalized**2)))
    return hotspots


def physical_contact_profile(
    sequence: str,
    lags: Iterable[int] = CONTACT_LAGS,
    contact_exponent: float = 1.5,
) -> np.ndarray:
    """Return lag-resolved correlations of local physical hotspots.

    For contour separation ``s``, the descriptor is

        s^(-contact_exponent) * mean(h_i * h_(i+s)).

    The ideal-chain-like contact kernel is fixed independently of labels. No
    base identity, motif count, or explicit motif-gap statistic is included.
    Lags unavailable for a short sequence are represented by zero.
    """
    if contact_exponent <= 0:
        raise ValueError("contact_exponent must be positive")
    hotspots = local_physical_hotspots(sequence)
    output = []
    for lag_value in lags:
        lag = int(lag_value)
        if lag <= 0:
            raise ValueError("contact lags must be positive")
        if lag >= len(hotspots):
            output.append(0.0)
            continue
        pair_strength = float(np.mean(hotspots[:-lag] * hotspots[lag:]))
        output.append(pair_strength * lag ** (-contact_exponent))
    return np.asarray(output, dtype=np.float64)


def physical_contact_score(
    sequence: str,
    lags: Iterable[int] = CONTACT_LAGS,
    contact_exponent: float = 1.5,
) -> float:
    """Return the kernel-normalized physical contact correlation."""
    lag_values = tuple(int(lag) for lag in lags)
    profile = physical_contact_profile(
        sequence,
        lags=lag_values,
        contact_exponent=contact_exponent,
    )
    hotspots = local_physical_hotspots(sequence)
    available = np.asarray(
        [lag < len(hotspots) for lag in lag_values], dtype=bool
    )
    if not np.any(available):
        return 0.0
    weights = np.asarray(
        [lag ** (-contact_exponent) for lag in lag_values],
        dtype=np.float64,
    )
    return float(profile[available].sum() / weights[available].sum())


def feature_matrix(
    sequences: Iterable[str], include_grammar: bool = False
) -> np.ndarray:
    function = legacy_features if include_grammar else physics_features
    return np.vstack([function(sequence) for sequence in sequences])


@dataclass(frozen=True)
class FeatureRecord:
    delta_eps: float
    delta_stack: float
    stack_mean: float
    P_SS: float
    P_WW: float


def feature_record(sequence: str) -> FeatureRecord:
    de, ds, sm = physics_features(sequence)
    p_ss, p_ww = grammar_features(sequence)
    return FeatureRecord(de, ds, sm, p_ss, p_ww)
