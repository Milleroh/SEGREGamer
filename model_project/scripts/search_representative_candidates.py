"""Random-only search and selection of six label-blind sequence designs.

The interaction-design grid is fixed from the training distribution before
any Fig4c sequence or label is read:

    delta_eps band: low / mid / high
    C_markov band: negative / neutral / positive

Six cells are retained because they are the six most populated cells in the
86-sequence training set. This training-only occupancy rule avoids inventing
representatives for sparsely supported combinations and does not encode any
Fig4c architecture.

This script deliberately does not load ``load_seg_data``.  Seg1-Seg6 remain
external, held-out sequences and are used only later for blind scoring and
post-hoc comparison of design cells.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_training_data, trimer_frequency
from .design_candidates import random_sequences, score_batch
from .physics import physical_contact_score
from .pipeline import OUTPUT_DIR, load_bundle
from .sequence_architecture import (
    architecture_features,
)


DESIGN_CELL_COUNT = 6

BAND_LABELS = {
    "low": "低异型作用强度",
    "mid": "中等异型作用强度",
    "high": "高异型作用强度",
    "negative": "负向局部语法",
    "neutral": "中性局部语法",
    "positive": "正向局部语法",
}

DIVERSITY_FEATURES = (
    "delta_eps",
    "delta_stack",
    "stack_mean",
    "C_markov",
    "C_contact",
    "purine_fraction",
    "sticker_density",
    "sticker_block_mean",
    "weak_block_mean",
    "best_repeat_identity",
    "dimer_entropy",
    "trimer_entropy",
)


def count_motif(sequence: str, motif: str) -> int:
    return sum(
        sequence[index : index + len(motif)] == motif
        for index in range(len(sequence) - len(motif) + 1)
    )


def proposal_sequences(
    rng: np.random.Generator,
    count: int,
) -> tuple[list[str], list[str]]:
    sequences = random_sequences(rng, count)
    return sequences, ["uniform"] * count


def epsilon_band(value: float, lower: float, upper: float) -> str:
    if value < lower:
        return "low"
    if value <= upper:
        return "mid"
    return "high"


def context_band(value: float, neutral_limit: float) -> str:
    if value < -neutral_limit:
        return "negative"
    if value > neutral_limit:
        return "positive"
    return "neutral"


def assign_design_cells(
    scored: pd.DataFrame, epsilon_lower: float, epsilon_upper: float
) -> pd.Series:
    return pd.Series(
        [
            f"{epsilon_band(de, epsilon_lower, epsilon_upper)}__"
            f"{context_band(cm, 0.20)}"
            for de, cm in zip(scored["delta_eps"], scored["C_markov"])
        ],
        index=scored.index,
        dtype="string",
    )


def derive_design_cells(training_cells: pd.Series) -> tuple[tuple[str, ...], pd.DataFrame]:
    """Choose the six best-supported cells using training occupancy only."""
    occupancy = (
        training_cells.value_counts()
        .rename_axis("design_cell")
        .reset_index(name="training_count")
        .sort_values(["training_count", "design_cell"], ascending=[False, True])
        .reset_index(drop=True)
    )
    occupancy["occupancy_rank"] = np.arange(1, len(occupancy) + 1)
    occupancy["selected_for_representative_search"] = (
        occupancy["occupancy_rank"] <= DESIGN_CELL_COUNT
    )
    selected_by_occupancy = tuple(
        occupancy.loc[
            occupancy["selected_for_representative_search"], "design_cell"
        ].tolist()
    )
    epsilon_order = {"low": 0, "mid": 1, "high": 2}
    context_order = {"negative": 0, "neutral": 1, "positive": 2}
    selected = tuple(
        sorted(
            selected_by_occupancy,
            key=lambda cell: (
                epsilon_order[cell.split("__")[0]],
                context_order[cell.split("__")[1]],
            ),
        )
    )
    return selected, occupancy


def cell_role(cell: str) -> str:
    epsilon, context = cell.split("__")
    return f"{BAND_LABELS[epsilon]} + {BAND_LABELS[context]}"


def _target_values(training_scored: pd.DataFrame) -> dict[str, float]:
    """Set representative targets from training-only quantiles."""
    delta_eps = training_scored["delta_eps"].to_numpy(dtype=float)
    return {
        "low_eps": float(np.quantile(delta_eps, 0.20)),
        "mid_eps": float(np.quantile(delta_eps, 0.50)),
        "high_eps": float(np.quantile(delta_eps, 0.80)),
        "negative_context": -0.35,
        "neutral_context": 0.00,
        "positive_context": 0.35,
        "delta_stack": float(training_scored["delta_stack"].median()),
        "stack_mean": float(training_scored["stack_mean"].median()),
    }


def _scale_values(training_scored: pd.DataFrame) -> dict[str, float]:
    def iqr(name: str) -> float:
        values = training_scored[name].to_numpy(dtype=float)
        scale = float(np.subtract(*np.quantile(values, [0.75, 0.25])))
        return max(scale, 1e-6)

    return {
        "delta_eps": iqr("delta_eps"),
        "delta_stack": iqr("delta_stack"),
        "stack_mean": iqr("stack_mean"),
        "C_markov": 0.35,
    }


def add_representative_scores(
    scored: pd.DataFrame,
    training_scored: pd.DataFrame,
    epsilon_lower: float,
    epsilon_upper: float,
    targets: dict[str, float],
    scales: dict[str, float],
    design_cells: tuple[str, ...],
) -> pd.DataFrame:
    output = scored.copy()
    architecture = pd.DataFrame(
        [architecture_features(sequence) for sequence in output["Sequence"]],
        index=output.index,
    )
    for column in architecture.columns:
        output[column] = architecture[column]
    output["C_contact"] = output["Sequence"].map(physical_contact_score)
    output["design_constraints_ok"] = (
        output["length"].between(20, 25)
        & (output["max_homopolymer_run"] <= 4)
    )
    output["design_cell"] = assign_design_cells(
        output, epsilon_lower, epsilon_upper
    ).to_numpy()
    output["design_role"] = output["design_cell"].map(cell_role)

    eps_target = {
        "low": targets["low_eps"],
        "mid": targets["mid_eps"],
        "high": targets["high_eps"],
    }
    context_target = {
        "negative": targets["negative_context"],
        "neutral": targets["neutral_context"],
        "positive": targets["positive_context"],
    }

    distance = np.full(len(output), np.inf, dtype=float)
    for cell in design_cells:
        mask = output["design_cell"].to_numpy() == cell
        if not np.any(mask):
            continue
        eps_name, context_name = cell.split("__")
        delta = np.column_stack(
            [
                (
                    output.loc[mask, "delta_eps"].to_numpy(dtype=float)
                    - eps_target[eps_name]
                )
                / scales["delta_eps"],
                (
                    output.loc[mask, "delta_stack"].to_numpy(dtype=float)
                    - targets["delta_stack"]
                )
                / scales["delta_stack"],
                (
                    output.loc[mask, "stack_mean"].to_numpy(dtype=float)
                    - targets["stack_mean"]
                )
                / scales["stack_mean"],
                (
                    output.loc[mask, "C_markov"].to_numpy(dtype=float)
                    - context_target[context_name]
                )
                / scales["C_markov"],
            ]
        )
        distance[mask] = np.sqrt(np.mean(delta**2, axis=1))

    output["distance_to_cell_center"] = distance
    output["representative_score"] = (
        -output["distance_to_cell_center"]
        + 0.10 * output["novelty"].to_numpy(dtype=float)
        - 0.25 * output["uncertainty"].to_numpy(dtype=float)
    )
    return output


def retain_cell_pool(
    current: dict[str, pd.DataFrame],
    scored: pd.DataFrame,
    per_cell: int,
    design_cells: tuple[str, ...],
) -> dict[str, pd.DataFrame]:
    for cell in design_cells:
        rows = scored.loc[
            (scored["design_cell"] == cell)
            & scored["acceptable"]
            & scored["design_constraints_ok"]
        ].copy()
        if rows.empty:
            continue
        combined = pd.concat([current.get(cell), rows], ignore_index=True)
        current[cell] = (
            combined.sort_values(
                ["representative_score", "novelty"],
                ascending=[False, False],
            )
            .drop_duplicates("Sequence")
            .head(per_cell)
            .reset_index(drop=True)
        )
    return current


def _trimer_vector(sequence: str) -> np.ndarray:
    return trimer_frequency(sequence).astype(np.float64)


def select_diverse_representatives(
    cell_pool: dict[str, pd.DataFrame],
    design_cells: tuple[str, ...],
    top_per_cell: int = 50,
    beam_width: int = 500,
) -> list[pd.Series]:
    """Jointly select six high-quality, architecture-diverse representatives."""
    frames: list[pd.DataFrame] = []
    for cell in design_cells:
        frame = cell_pool.get(cell)
        if frame is None or frame.empty:
            raise RuntimeError(f"No candidate reached design cell {cell}")
        candidate_frame = (
            frame.sort_values("representative_score", ascending=False)
            .head(top_per_cell)
            .copy()
            .reset_index(drop=True)
        )
        candidate_frame["cell_quality"] = candidate_frame[
            "representative_score"
        ].rank(pct=True)
        candidate_frame["candidate_id"] = [
            f"{cell}:{index}" for index in range(len(candidate_frame))
        ]
        frames.append(candidate_frame)

    combined = pd.concat(frames, ignore_index=True)
    scale = combined[list(DIVERSITY_FEATURES)].std(ddof=0).replace(0.0, 1.0)
    architecture_vectors = {
        row["candidate_id"]: (
            row[list(DIVERSITY_FEATURES)].to_numpy(dtype=float)
            / scale.to_numpy(dtype=float)
        )
        for _, row in combined.iterrows()
    }
    trimer_vectors = {
        row["candidate_id"]: _trimer_vector(str(row["Sequence"]))
        for _, row in combined.iterrows()
    }
    row_lookup = {
        str(row["candidate_id"]): row for _, row in combined.iterrows()
    }

    beams: list[tuple[float, tuple[str, ...]]] = [(0.0, tuple())]
    for cell in design_cells:
        cell_rows = combined.loc[combined["design_cell"] == cell]
        expanded: list[tuple[float, tuple[str, ...]]] = []
        for score, selected in beams:
            for _, candidate in cell_rows.iterrows():
                candidate_id = str(candidate["candidate_id"])
                if selected:
                    architecture_distances = [
                        float(
                            np.sqrt(
                                np.mean(
                                    (
                                        architecture_vectors[candidate_id]
                                        - architecture_vectors[old]
                                    )
                                    ** 2
                                )
                            )
                        )
                        for old in selected
                    ]
                    trimer_distances = [
                        1.0
                        - float(
                            np.dot(
                                trimer_vectors[candidate_id],
                                trimer_vectors[old],
                            )
                        )
                        for old in selected
                    ]
                    diversity_bonus = (
                        0.20
                        * float(np.mean(np.minimum(architecture_distances, 3.0)))
                        + 0.15 * float(np.mean(trimer_distances))
                    )
                else:
                    diversity_bonus = 0.0
                expanded.append(
                    (
                        score
                        + float(candidate["cell_quality"])
                        + diversity_bonus,
                        selected + (candidate_id,),
                    )
                )
        beams = sorted(expanded, key=lambda item: item[0], reverse=True)[
            :beam_width
        ]

    best_score, best_ids = beams[0]
    selected_rows: list[pd.Series] = []
    for candidate_id in best_ids:
        row = row_lookup[candidate_id].copy()
        row["joint_selection_score"] = best_score
        selected_rows.append(row)
    return selected_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-count", type=int, default=500_000)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--pool-per-cell", type=int, default=200)
    parser.add_argument("--selection-top-per-cell", type=int, default=50)
    parser.add_argument("--selection-beam-width", type=int, default=500)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        help="Directory for candidate pool and representative outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_bundle()
    training = load_training_data()
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in training["Sequence"]]
    ).astype(np.float32)

    training_scored = score_batch(
        bundle,
        training["Sequence"].tolist(),
        training_trimers,
        source="training",
    )
    epsilon_lower, epsilon_upper = np.quantile(
        training_scored["delta_eps"].to_numpy(dtype=float),
        [1.0 / 3.0, 2.0 / 3.0],
    )
    training_cells = assign_design_cells(
        training_scored, epsilon_lower, epsilon_upper
    )
    design_cells, occupancy = derive_design_cells(training_cells)
    occupancy["selection_rule"] = "top_6_training_occupancy"
    occupancy["fig4c_used"] = False
    occupancy.to_csv(output_dir / "design_cell_occupancy.csv", index=False)
    targets = _target_values(training_scored)
    scales = _scale_values(training_scored)
    cell_pool: dict[str, pd.DataFrame] = {}
    generated = 0

    while generated < args.random_count:
        count = min(args.batch_size, args.random_count - generated)
        sequences, proposal_types = proposal_sequences(rng, count)
        scored = score_batch(
            bundle, sequences, training_trimers, source="random"
        )
        scored["proposal_type"] = proposal_types
        scored = add_representative_scores(
            scored,
            training_scored,
            epsilon_lower,
            epsilon_upper,
            targets,
            scales,
            design_cells,
        )
        cell_pool = retain_cell_pool(
            cell_pool, scored, args.pool_per_cell, design_cells
        )
        generated += count
        if generated % 100_000 == 0:
            print(f"Representative random candidates scored: {generated:,}")

    pool_frames: list[pd.DataFrame] = []
    for cell in design_cells:
        frame = cell_pool.get(cell)
        if frame is None or frame.empty:
            raise RuntimeError(
                f"No candidate reached design cell {cell}; increase search size"
            )
        ranked = frame.sort_values(
            ["representative_score", "novelty"],
            ascending=[False, False],
        ).copy()
        ranked["cell_pool_rank"] = np.arange(1, len(ranked) + 1)
        pool_frames.append(ranked)
    pool_output = pd.concat(pool_frames, ignore_index=True)
    pool_output["random_pool_size"] = args.random_count
    pool_output["genetic_pool_size"] = 0
    pool_output["random_seed"] = None
    pool_output["random_generator"] = "os-seeded"
    pool_output["generation_mode"] = "random_only"
    pool_output["GAA_or_gap_used_for_generation"] = False
    pool_output["fig4c_sequence_architecture_used"] = False
    pool_output["fig4c_experimental_labels_used"] = False
    pool_path = output_dir / "representative_candidate_pool.csv"
    pool_output.to_csv(pool_path, index=False)

    selected_rows = select_diverse_representatives(
        cell_pool,
        design_cells,
        top_per_cell=args.selection_top_per_cell,
        beam_width=args.selection_beam_width,
    )

    output = pd.DataFrame(selected_rows).reset_index(drop=True)
    output.insert(0, "selection_rank", np.arange(1, len(output) + 1))
    output["length"] = output["Sequence"].map(len)
    output["GAA_count"] = output["Sequence"].map(
        lambda sequence: count_motif(sequence, "GAA")
    )
    output["epsilon_lower_tertile_training"] = float(epsilon_lower)
    output["epsilon_upper_tertile_training"] = float(epsilon_upper)
    output["context_neutral_limit"] = 0.20
    output["target_delta_eps"] = output["design_cell"].map(
        lambda cell: targets[f"{cell.split('__')[0]}_eps"]
    )
    output["target_C_markov"] = output["design_cell"].map(
        lambda cell: targets[f"{cell.split('__')[1]}_context"]
    )
    output["random_pool_size"] = args.random_count
    output["genetic_pool_size"] = 0
    output["random_seed"] = None
    output["random_generator"] = "os-seeded"
    output["generation_mode"] = "random_only"
    output["GAA_or_gap_used_for_generation"] = False
    output["selection_is_label_blind"] = True
    output["fig4c_sequence_architecture_used"] = False
    output["fig4c_experimental_labels_used"] = False
    output["joint_architecture_diversity_selection"] = True
    output["design_cell_selection_rule"] = "top_6_training_occupancy"

    output_path = output_dir / "representative_candidates.csv"
    output.to_csv(output_path, index=False)
    print(f"Saved {len(pool_output)} retained candidates to {pool_path}")
    print(f"Saved {len(output)} representative candidates to {output_path}")
    print(output[["design_cell", "Sequence", "probability"]].to_string(index=False))


if __name__ == "__main__":
    main()
