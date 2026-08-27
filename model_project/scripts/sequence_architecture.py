"""Sequence-architecture descriptors for GAA-rich SEGREGamer designs."""

from __future__ import annotations

from collections import Counter
from math import log2

import numpy as np

from .physics import grammar_features, normalize_sequence, sticker_pattern


def motif_starts(sequence: str, motif: str = "GAA") -> list[int]:
    seq = normalize_sequence(sequence)
    motif = normalize_sequence(motif)
    return [
        index
        for index in range(len(seq) - len(motif) + 1)
        if seq[index : index + len(motif)] == motif
    ]


def max_homopolymer_run(sequence: str) -> int:
    seq = normalize_sequence(sequence)
    best = current = 1
    for left, right in zip(seq, seq[1:]):
        current = current + 1 if left == right else 1
        best = max(best, current)
    return best


def _block_lengths(pattern: list[str], state: str) -> list[int]:
    output: list[int] = []
    current = 0
    for value in pattern:
        if value == state:
            current += 1
        elif current:
            output.append(current)
            current = 0
    if current:
        output.append(current)
    return output


def _kmer_entropy(sequence: str, size: int) -> float:
    seq = normalize_sequence(sequence)
    total = len(seq) - size + 1
    if total <= 0:
        return 0.0
    counts = Counter(seq[index : index + size] for index in range(total))
    return float(
        -sum(
            (count / total) * log2(count / total)
            for count in counts.values()
        )
    )


def _best_shift_identity(sequence: str) -> tuple[int, float]:
    seq = normalize_sequence(sequence)
    candidates: list[tuple[int, float]] = []
    for lag in range(3, min(10, len(seq))):
        matches = [
            seq[index] == seq[index + lag]
            for index in range(len(seq) - lag)
        ]
        candidates.append((lag, float(np.mean(matches))))
    return max(candidates, key=lambda item: item[1]) if candidates else (0, 0.0)


def architecture_features(sequence: str) -> dict[str, float | int | str]:
    """Return interpretable composition, GAA-layout, and grammar descriptors."""
    seq = normalize_sequence(sequence)
    length = len(seq)
    counts = Counter(seq)
    starts = motif_starts(seq)
    start_gaps = np.diff(starts).astype(float) if len(starts) > 1 else np.array([])
    spacer_lengths = start_gaps - 3.0
    pattern = sticker_pattern(seq)
    sticker_blocks = _block_lengths(pattern, "S")
    weak_blocks = _block_lengths(pattern, "W")
    p_ss, p_ww = grammar_features(seq)
    repeat_lag, repeat_identity = _best_shift_identity(seq)
    dimer_count = max(length - 1, 1)

    def mean_or_zero(values: list[int]) -> float:
        return float(np.mean(values)) if values else 0.0

    def max_or_zero(values: list[int]) -> int:
        return int(max(values)) if values else 0

    return {
        "length": length,
        "A_fraction": counts["A"] / length,
        "C_fraction": counts["C"] / length,
        "G_fraction": counts["G"] / length,
        "T_fraction": counts["T"] / length,
        "purine_fraction": (counts["A"] + counts["G"]) / length,
        "GAA_count": len(starts),
        "GAA_positions_1based": ";".join(str(index + 1) for index in starts),
        "GAA_start_gaps": ";".join(str(int(value)) for value in start_gaps),
        "GAA_spacer_lengths": ";".join(
            str(int(value)) for value in spacer_lengths
        ),
        "GAA_coverage": 3.0 * len(starts) / length,
        "GAA_first_flank": int(starts[0]) if starts else length,
        "GAA_last_flank": (
            int(length - starts[-1] - 3) if starts else length
        ),
        "GAA_first_flank_fraction": starts[0] / length if starts else 1.0,
        "GAA_last_flank_fraction": (
            (length - starts[-1] - 3) / length if starts else 1.0
        ),
        "GAA_gap_mean": float(np.mean(start_gaps)) if len(start_gaps) else 0.0,
        "GAA_gap_sd": float(np.std(start_gaps)) if len(start_gaps) else 0.0,
        "GAA_gap_range": (
            float(np.ptp(start_gaps)) if len(start_gaps) else 0.0
        ),
        "GAA_spacing_regularity": (
            1.0 / (1.0 + float(np.std(start_gaps)))
            if len(start_gaps)
            else 0.0
        ),
        "max_homopolymer_run": max_homopolymer_run(seq),
        "sticker_density": pattern.count("S") / dimer_count,
        "sticker_block_count": len(sticker_blocks),
        "sticker_block_mean": mean_or_zero(sticker_blocks),
        "sticker_block_max": max_or_zero(sticker_blocks),
        "weak_block_count": len(weak_blocks),
        "weak_block_mean": mean_or_zero(weak_blocks),
        "weak_block_max": max_or_zero(weak_blocks),
        "P_SS": p_ss,
        "P_WW": p_ww,
        "best_repeat_lag": repeat_lag,
        "best_repeat_identity": repeat_identity,
        "dimer_entropy": _kmer_entropy(seq, 2),
        "trimer_entropy": _kmer_entropy(seq, 3),
    }


ARCHITECTURE_DISTANCE_FEATURES = (
    "GAA_count",
    "GAA_coverage",
    "GAA_first_flank_fraction",
    "GAA_last_flank_fraction",
    "GAA_gap_mean",
    "GAA_gap_sd",
    "purine_fraction",
    "sticker_density",
    "sticker_block_mean",
    "weak_block_mean",
    "max_homopolymer_run",
    "best_repeat_identity",
)
