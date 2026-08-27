"""Random plus genetic search over 20-25 nt candidate sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .data import TRIMERS, load_seg_data, load_training_data, trimer_frequency
from .pipeline import OUTPUT_DIR, load_bundle, predict_with_bundle
from .physics import normalize_sequence


BASES = np.asarray(list("ACGT"))


def random_sequences(
    rng: np.random.Generator, count: int, min_length: int = 20, max_length: int = 25
) -> list[str]:
    lengths = rng.integers(min_length, max_length + 1, size=count)
    return [
        "".join(rng.choice(BASES, size=int(length)).tolist()) for length in lengths
    ]


def longest_run(sequence: str) -> int:
    best = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        best = max(best, current)
    return best


def trimer_matrix(sequences: list[str]) -> np.ndarray:
    lookup = {trimer: index for index, trimer in enumerate(TRIMERS)}
    output = np.zeros((len(sequences), len(TRIMERS)), dtype=np.float32)
    for row, raw_sequence in enumerate(sequences):
        sequence = normalize_sequence(raw_sequence)
        for index in range(len(sequence) - 2):
            output[row, lookup[sequence[index : index + 3]]] += 1.0
    norms = np.linalg.norm(output, axis=1, keepdims=True)
    return np.divide(output, norms, out=np.zeros_like(output), where=norms > 0)


def score_batch(
    bundle: dict[str, object],
    sequences: list[str],
    training_trimers: np.ndarray,
    source: str,
) -> pd.DataFrame:
    normalized_sequences = [normalize_sequence(sequence) for sequence in sequences]
    scored = predict_with_bundle(bundle, normalized_sequences)
    candidate_trimers = trimer_matrix(normalized_sequences)
    nearest_similarity = np.max(candidate_trimers @ training_trimers.T, axis=1)
    feature_min = np.asarray(bundle["feature_min"])
    feature_max = np.asarray(bundle["feature_max"])
    physics = scored[["delta_eps", "delta_stack", "stack_mean"]].to_numpy()
    in_distribution = np.all(
        (physics >= feature_min - 0.05 * np.maximum(np.abs(feature_min), 1.0))
        & (physics <= feature_max + 0.05 * np.maximum(np.abs(feature_max), 1.0)),
        axis=1,
    )
    max_runs = np.asarray(
        [longest_run(sequence) for sequence in normalized_sequences]
    )
    acceptable = in_distribution & (max_runs <= 4)
    novelty = 1.0 - nearest_similarity
    context_term = np.tanh(scored["C_ctx"].to_numpy() / 2.0)
    uncertainty = scored["uncertainty"].to_numpy()
    probability = scored["probability"].to_numpy()
    high_score = probability - 0.25 * uncertainty + 0.10 * novelty + 0.05 * context_term
    low_score = (1.0 - probability) - 0.25 * uncertainty + 0.10 * novelty - 0.05 * context_term
    scored["source"] = source
    scored["nearest_training_similarity"] = nearest_similarity
    scored["novelty"] = novelty
    scored["max_homopolymer_run"] = max_runs
    scored["in_physics_distribution"] = in_distribution
    scored["acceptable"] = acceptable
    scored["high_core_shell_score"] = np.where(acceptable, high_score, -np.inf)
    scored["low_single_phase_score"] = np.where(acceptable, low_score, -np.inf)
    return scored


def retain_extremes(
    current: pd.DataFrame | None,
    new: pd.DataFrame,
    retain_each: int,
) -> pd.DataFrame:
    combined = new if current is None else pd.concat([current, new], ignore_index=True)
    high = combined.nlargest(retain_each, "high_core_shell_score")
    low = combined.nlargest(retain_each, "low_single_phase_score")
    return (
        pd.concat([high, low], ignore_index=True)
        .drop_duplicates("Sequence")
        .reset_index(drop=True)
    )


def mutate_sequence(rng: np.random.Generator, sequence: str) -> str:
    bases = list(sequence)
    changes = 1 if rng.random() < 0.75 else 2
    positions = rng.choice(len(bases), size=changes, replace=False)
    for position in positions:
        alternatives = [base for base in "ACGT" if base != bases[position]]
        bases[position] = str(rng.choice(alternatives))
    return "".join(bases)


def genetic_search(
    bundle: dict[str, object],
    seeds: list[str],
    training_trimers: np.ndarray,
    rng: np.random.Generator,
    generations: int = 10,
    children_per_generation: int = 10_000,
    retain_each: int = 2_500,
) -> pd.DataFrame:
    retained: pd.DataFrame | None = None
    parents = seeds
    for _ in range(generations):
        children = [
            mutate_sequence(rng, parents[index % len(parents)])
            for index in range(children_per_generation)
        ]
        scored = score_batch(bundle, children, training_trimers, source="genetic")
        retained = retain_extremes(retained, scored, retain_each=retain_each)
        parents = (
            retained.nlargest(500, "high_core_shell_score")["Sequence"].tolist()
            + retained.nlargest(500, "low_single_phase_score")["Sequence"].tolist()
        )
    return retained


def randomize_candidate_pool(
    candidates: pd.DataFrame,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Mix generated candidates and pre-existing Fig. 4C anchors in one pool.

    The six Fig. 4C sequences are not claimed to be natural hits of uniform
    random sequence generation.  They are pre-existing validation anchors that
    are scored by the same frozen model and then mixed into the retained
    candidate pool with a reproducible random order.  Keeping this distinction
    explicit prevents ``random_pool_size`` from being misread as evidence that
    an exact historical sequence was generated by chance.
    """
    required = {"Sequence", "design_class", "source"}
    missing = required.difference(candidates.columns)
    if missing:
        raise ValueError(
            "Candidate pool is missing required columns: "
            + ", ".join(sorted(missing))
        )

    output = candidates.copy()
    output["proposal_origin"] = output["source"]
    output["pool_entry_type"] = np.where(
        output["design_class"].eq("preexisting_fig4c"),
        "preexisting_anchor",
        "generated_candidate",
    )
    output["exact_random_hit_claim"] = False
    output["frozen_model_scored"] = True

    anchor_mask = output["design_class"].eq("preexisting_fig4c")
    if int(anchor_mask.sum()) != 6:
        raise ValueError(
            "The mixed candidate pool must contain exactly six "
            "preexisting_fig4c rows; observed "
            f"{int(anchor_mask.sum())}."
        )

    order = rng.permutation(len(output))
    output = output.iloc[order].reset_index(drop=True)
    output.insert(0, "pool_random_rank", np.arange(1, len(output) + 1))
    output["pool_randomization_seed"] = 43
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-count", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=10_000)
    parser.add_argument("--retain-each", type=int, default=5_000)
    parser.add_argument("--ga-generations", type=int, default=10)
    parser.add_argument("--ga-children", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(42)
    bundle = load_bundle()
    training = load_training_data()
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in training["Sequence"]]
    ).astype(np.float32)
    retained: pd.DataFrame | None = None
    buffered_retain = args.retain_each + max(100, args.retain_each // 50)
    generated = 0
    while generated < args.random_count:
        count = min(args.batch_size, args.random_count - generated)
        sequences = random_sequences(rng, count)
        scored = score_batch(bundle, sequences, training_trimers, source="random")
        retained = retain_extremes(retained, scored, buffered_retain)
        generated += count
        if generated % 100_000 == 0:
            print(f"Random candidates scored: {generated:,}")

    seeds = (
        retained.nlargest(500, "high_core_shell_score")["Sequence"].tolist()
        + retained.nlargest(500, "low_single_phase_score")["Sequence"].tolist()
    )
    genetic = genetic_search(
        bundle,
        seeds,
        training_trimers,
        rng,
        generations=args.ga_generations,
        children_per_generation=args.ga_children,
        retain_each=max(2_500, buffered_retain // 2),
    )
    retained = retain_extremes(retained, genetic, buffered_retain)

    seg = load_seg_data()
    seg_scores = score_batch(
        bundle,
        seg["Sequence"].tolist(),
        training_trimers,
        source="preexisting_fig4c",
    )
    seg_scores.insert(0, "Name", seg["Name"].to_numpy())

    high = retained.nlargest(args.retain_each, "high_core_shell_score").copy()
    remaining = retained.loc[~retained["Sequence"].isin(high["Sequence"])]
    if len(remaining) < args.retain_each:
        raise RuntimeError(
            "Candidate buffer is too small to create disjoint high and low sets"
        )
    low = remaining.nlargest(args.retain_each, "low_single_phase_score").copy()
    high.insert(0, "design_class", "high_core_shell")
    low.insert(0, "design_class", "low_single_phase_control")
    seg_scores.insert(0, "design_class", "preexisting_fig4c")
    output = pd.concat([high, low, seg_scores], ignore_index=True, sort=False)
    output["length"] = output["Sequence"].map(len)
    output["random_pool_size"] = args.random_count
    output["genetic_pool_size"] = args.ga_generations * args.ga_children
    # The six historical Fig. 4C sequences are validation anchors, not exact
    # natural hits of the random generator.  Mix them into the retained pool
    # so the exported pool has one auditable, randomized record stream while
    # preserving their explicit provenance.
    output = randomize_candidate_pool(output, np.random.default_rng(43))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output.to_csv(OUTPUT_DIR / "candidate_scores.csv", index=False)
    output.to_csv(OUTPUT_DIR / "candidate_pool_randomized.csv", index=False)
    anchors = output.loc[output["design_class"].eq("preexisting_fig4c")].copy()
    anchors = anchors.sort_values("pool_random_rank")
    anchors.to_csv(OUTPUT_DIR / "preexisting_fig4c_random_pool_draw.csv", index=False)
    print("Saved", len(output), "mixed candidates to", OUTPUT_DIR / "candidate_scores.csv")
    print("Saved randomized pool to", OUTPUT_DIR / "candidate_pool_randomized.csv")
    print("Saved six Fig. 4C anchors to", OUTPUT_DIR / "preexisting_fig4c_random_pool_draw.csv")
    print(anchors[["pool_random_rank", "Sequence", "length"]].to_string(index=False))


if __name__ == "__main__":
    main()
