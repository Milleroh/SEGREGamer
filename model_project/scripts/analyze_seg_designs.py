"""Build a label-blind post-hoc design audit for Seg1-Seg6.

The design cells are defined before looking at the Fig4c labels:

* delta_eps bands use the lower and upper tertiles of the 86-row training set.
* Markov context uses a fixed neutral interval [-0.20, 0.20] in log-likelihood
  ratio units.

The resulting table maps the already-existing sequences into interaction
regimes after the model and representative-cell rule are frozen. It is not a
model-selection or candidate-generation step and does not use the Seg labels.
"""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, trimer_frequency
from .design_candidates import score_batch
from .physics import grammar_features, normalize_sequence, sticker_pattern
from .pipeline import load_bundle


OUTPUT = Path(__file__).resolve().parents[1] / "outputs" / "seg1_seg6_design_rationale.csv"
CONTEXT_NEUTRAL_LIMIT = 0.20


def epsilon_band(value: float, lower: float, upper: float) -> str:
    if value < lower:
        return "low"
    if value <= upper:
        return "mid"
    return "high"


def context_band(value: float) -> str:
    if value < -CONTEXT_NEUTRAL_LIMIT:
        return "negative"
    if value > CONTEXT_NEUTRAL_LIMIT:
        return "positive"
    return "neutral"


def design_role(cell: str) -> str:
    roles = {
        "low__negative": "低异型作用强度 + 负向局部语法：低作用力对照",
        "mid__negative": "中等异型作用强度 + 负向局部语法：排列抑制对照",
        "mid__neutral": "中等异型作用强度 + 中性局部语法：决策边界代表",
        "high__neutral": "高异型作用强度 + 中性局部语法：高强度边界代表",
        "mid__positive": "中等异型作用强度 + 正向局部语法：中强度促进代表",
        "high__positive": "高异型作用强度 + 正向局部语法：高强度促进代表",
    }
    return roles.get(cell, "未预设的设计单元")


def max_homopolymer_run(sequence: str) -> int:
    best = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        best = max(best, current)
    return best


def count_motif(sequence: str, motif: str) -> int:
    return sum(
        sequence[index : index + len(motif)] == motif
        for index in range(len(sequence) - len(motif) + 1)
    )


def main() -> None:
    training = load_training_data()
    seg = load_seg_data()
    bundle = load_bundle()
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in training["Sequence"]]
    ).astype(np.float32)
    scored = score_batch(
        bundle,
        seg["Sequence"].tolist(),
        training_trimers,
        source="preexisting_fig4c",
    )

    train_scored = score_batch(
        bundle,
        training["Sequence"].tolist(),
        training_trimers,
        source="training",
    )
    epsilon_lower, epsilon_upper = np.quantile(
        train_scored["delta_eps"].to_numpy(dtype=float),
        [1.0 / 3.0, 2.0 / 3.0],
    )

    rows: list[dict[str, object]] = []
    for index, sequence in enumerate(seg["Sequence"]):
        sequence = normalize_sequence(sequence)
        counts = Counter(sequence)
        p_ss, p_ww = grammar_features(sequence)
        pattern = sticker_pattern(sequence)
        dimer_count = max(len(sequence) - 1, 1)
        cell = (
            f"{epsilon_band(scored.loc[index, 'delta_eps'], epsilon_lower, epsilon_upper)}__"
            f"{context_band(scored.loc[index, 'C_markov'])}"
        )
        row = {
            "Name": seg.loc[index, "Name"],
            "Sequence": sequence,
            "experimental_label": seg.loc[index, "Label"],
            "length": len(sequence),
            "A_count": counts["A"],
            "C_count": counts["C"],
            "G_count": counts["G"],
            "T_count": counts["T"],
            "A_fraction": counts["A"] / len(sequence),
            "C_fraction": counts["C"] / len(sequence),
            "G_fraction": counts["G"] / len(sequence),
            "T_fraction": counts["T"] / len(sequence),
            "GAA_count": count_motif(sequence, "GAA"),
            "GA_count": count_motif(sequence, "GA"),
            "AA_count": count_motif(sequence, "AA"),
            "delta_eps": scored.loc[index, "delta_eps"],
            "delta_stack": scored.loc[index, "delta_stack"],
            "stack_mean": scored.loc[index, "stack_mean"],
            "P_SS": p_ss,
            "P_WW": p_ww,
            "sticker_density": pattern.count("S") / dimer_count,
            "C_markov": scored.loc[index, "C_markov"],
            "probability": scored.loc[index, "probability"],
            "uncertainty": scored.loc[index, "uncertainty"],
            "novelty": scored.loc[index, "novelty"],
            "nearest_training_similarity": scored.loc[
                index, "nearest_training_similarity"
            ],
            "max_homopolymer_run": max_homopolymer_run(sequence),
            "epsilon_band": epsilon_band(
                scored.loc[index, "delta_eps"], epsilon_lower, epsilon_upper
            ),
            "context_band": context_band(scored.loc[index, "C_markov"]),
            "design_cell": cell,
            "design_role": design_role(cell),
            "analysis_stage": "posthoc_external_audit",
            "GAA_or_gap_used_for_training_or_selection": False,
            "fig4c_label_used_for_training_or_selection": False,
        }
        rows.append(row)

    output = pd.DataFrame(rows)
    output["epsilon_lower_tertile_training"] = epsilon_lower
    output["epsilon_upper_tertile_training"] = epsilon_upper
    output["context_neutral_limit"] = CONTEXT_NEUTRAL_LIMIT
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT, index=False)
    print(f"Saved {len(output)} rows to {OUTPUT}")
    print(f"delta_eps tertiles: {epsilon_lower:.4f}, {epsilon_upper:.4f}")


if __name__ == "__main__":
    main()
