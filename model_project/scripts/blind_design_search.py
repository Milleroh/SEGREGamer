"""Blind candidate search with training-derived physical design regions.

This module intentionally does not import or read the Fig4c/Seg1-Seg6 file.
The search uses only the 86 non-precipitate training sequences, the frozen
production bundle, and the empirical training length distribution.

Design regions are three unsupervised clusters in a frozen robust transform of
(``delta_eps``, ``delta_stack``, ``stack_mean``, ``log1p(length)``) space.
Training-only winsorization limits the influence of a few extreme long-chain
examples; length remains explicit because it changes cumulative interaction
opportunity, but it cannot dominate the clustering by raw units alone.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from .data import PROJECT_DIR, load_training_data, trimer_frequency
from .pipeline import OUTPUT_DIR, load_bundle, predict_with_bundle


BASES = np.asarray(list("ACGT"))
CLUSTER_FEATURES = ("delta_eps", "delta_stack", "stack_mean", "length")
DEFAULT_WINSOR_FRACTION = 0.15
DEFAULT_LENGTH_WEIGHT = 1.00


def cluster_matrix(frame: pd.DataFrame) -> np.ndarray:
    """Return the clustering matrix with a robust length coordinate.

    Length remains an explicit clustering variable, but ``log1p(N)`` prevents
    the two 120-nt training examples from forming a cluster solely because of
    their raw units.  The same transform is applied to training and candidates.
    """
    values = frame.loc[:, CLUSTER_FEATURES].to_numpy(dtype=float).copy()
    values[:, 3] = np.log1p(values[:, 3])
    return values


@dataclass(frozen=True)
class ClusterPreprocessor:
    """Frozen training-derived transform used by both clustering and search.

    The raw coordinates are first transformed as ``[physical features,
    log1p(N)]``.  Training-only winsorization limits the influence of the few
    extreme long-chain examples; the same limits are then applied to every
    generated candidate.  ``length_weight`` keeps chain length in the design
    space without allowing it to replace the interaction coordinates.
    """

    lower: np.ndarray
    upper: np.ndarray
    scaler: StandardScaler
    winsor_fraction: float
    length_weight: float

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        values = cluster_matrix(frame)
        values = np.clip(values, self.lower, self.upper)
        transformed = self.scaler.transform(values)
        transformed[:, 3] *= self.length_weight
        return transformed


def fit_cluster_preprocessor(
    frame: pd.DataFrame,
    winsor_fraction: float = DEFAULT_WINSOR_FRACTION,
    length_weight: float = DEFAULT_LENGTH_WEIGHT,
) -> ClusterPreprocessor:
    """Fit a robust transform using training data only."""
    if not 0.0 <= winsor_fraction < 0.5:
        raise ValueError("winsor_fraction must be in [0, 0.5)")
    if length_weight <= 0:
        raise ValueError("length_weight must be positive")
    values = cluster_matrix(frame)
    lower = np.quantile(values, winsor_fraction, axis=0)
    upper = np.quantile(values, 1.0 - winsor_fraction, axis=0)
    clipped = np.clip(values, lower, upper)
    scaler = StandardScaler().fit(clipped)
    return ClusterPreprocessor(
        lower=lower,
        upper=upper,
        scaler=scaler,
        winsor_fraction=winsor_fraction,
        length_weight=length_weight,
    )


def empirical_lengths(training: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    counts = training["Sequence"].map(len).value_counts().sort_index()
    return counts.index.to_numpy(dtype=int), counts.to_numpy(dtype=float) / counts.sum()


def sample_sequences(
    rng: np.random.Generator,
    lengths: np.ndarray,
    probabilities: np.ndarray,
    count: int,
) -> list[str]:
    sampled_lengths = rng.choice(lengths, size=count, p=probabilities)
    return [
        "".join(rng.choice(BASES, size=int(length)).tolist())
        for length in sampled_lengths
    ]


def mutate_sequence(rng: np.random.Generator, sequence: str) -> str:
    """Mutate a sequence without changing its empirically sampled length."""
    bases = list(sequence)
    changes = 1 if rng.random() < 0.80 else min(2, len(bases))
    positions = rng.choice(len(bases), size=changes, replace=False)
    for position in np.atleast_1d(positions):
        alternatives = [base for base in "ACGT" if base != bases[int(position)]]
        bases[int(position)] = str(rng.choice(alternatives))
    return "".join(bases)


def crossover_sequence(
    rng: np.random.Generator, left: str, right: str
) -> str:
    """Crossover only same-length parents, preserving the length distribution."""
    if len(left) != len(right) or len(left) < 2:
        return mutate_sequence(rng, left)
    cut = int(rng.integers(1, len(left)))
    return left[:cut] + right[cut:]


def trimer_matrix(sequences: list[str]) -> np.ndarray:
    vectors = np.vstack([trimer_frequency(sequence) for sequence in sequences])
    return vectors.astype(np.float32)


def score_sequences(
    bundle: dict[str, object],
    sequences: list[str],
    training_trimers: np.ndarray,
    source: str,
) -> pd.DataFrame:
    scored = predict_with_bundle(bundle, sequences)
    candidate_trimers = trimer_matrix(sequences)
    similarity = candidate_trimers @ training_trimers.T
    scored["nearest_training_similarity"] = similarity.max(axis=1)
    scored["novelty"] = 1.0 - scored["nearest_training_similarity"]
    scored["length"] = scored["Sequence"].map(len).astype(int)
    scored["max_homopolymer_run"] = [max_homopolymer_run(s) for s in sequences]
    scored["source"] = source
    return scored


def max_homopolymer_run(sequence: str) -> int:
    if not sequence:
        return 0
    best = current = 1
    for left, right in zip(sequence, sequence[1:]):
        current = current + 1 if left == right else 1
        best = max(best, current)
    return best


def fit_design_clusters(
    training_scored: pd.DataFrame,
    winsor_fraction: float = DEFAULT_WINSOR_FRACTION,
    length_weight: float = DEFAULT_LENGTH_WEIGHT,
) -> tuple[ClusterPreprocessor, KMeans, pd.DataFrame]:
    preprocessor = fit_cluster_preprocessor(
        training_scored,
        winsor_fraction=winsor_fraction,
        length_weight=length_weight,
    )
    transformed = preprocessor.transform(training_scored)
    clusters = KMeans(n_clusters=3, n_init=100, random_state=20260713).fit(transformed)
    output = training_scored[["Sequence", "probability", "phase"] + list(CLUSTER_FEATURES)].copy()
    output["design_cluster"] = clusters.labels_
    output["cluster_distance"] = np.linalg.norm(
        transformed - clusters.cluster_centers_[clusters.labels_], axis=1
    )
    output["winsor_fraction"] = winsor_fraction
    output["length_weight"] = length_weight
    return preprocessor, clusters, output


def assign_clusters(
    scored: pd.DataFrame,
    preprocessor: ClusterPreprocessor,
    clusters: KMeans,
) -> pd.DataFrame:
    transformed = preprocessor.transform(scored)
    distances = np.linalg.norm(
        transformed[:, None, :] - clusters.cluster_centers_[None, :, :], axis=2
    )
    output = scored.copy()
    output["design_cluster"] = distances.argmin(axis=1)
    output["cluster_distance"] = distances.min(axis=1)
    output["representative_score"] = (
        -output["cluster_distance"]
        + 0.10 * output["novelty"]
        - 0.25 * output["uncertainty"]
    )
    return output


def retain_cluster_pool(
    current: dict[int, pd.DataFrame],
    scored: pd.DataFrame,
    per_cluster: int,
) -> dict[int, pd.DataFrame]:
    for cluster in range(3):
        rows = scored.loc[scored["design_cluster"] == cluster].copy()
        if rows.empty:
            continue
        combined = pd.concat([current.get(cluster), rows], ignore_index=True)
        current[cluster] = (
            combined.sort_values(
                ["representative_score", "novelty"], ascending=[False, False]
            )
            .drop_duplicates("Sequence")
            .head(per_cluster)
            .reset_index(drop=True)
        )
    return current


def select_two_per_cluster(
    pool: dict[int, pd.DataFrame],
    training_trimers: np.ndarray,
) -> pd.DataFrame:
    rows: list[pd.Series] = []
    for cluster in range(3):
        frame = pool.get(cluster)
        if frame is None or len(frame) < 2:
            raise RuntimeError(
                f"Cluster {cluster} has fewer than two candidates; increase search size"
            )
        frame = frame.sort_values("representative_score", ascending=False).reset_index(drop=True)
        first = frame.iloc[0]
        rows.append(first)
        first_vector = trimer_frequency(str(first["Sequence"]))
        candidates = frame.iloc[1:].copy()
        candidate_vectors = np.vstack(
            [trimer_frequency(str(sequence)) for sequence in candidates["Sequence"]]
        )
        candidates["diversity_from_first"] = 1.0 - candidate_vectors @ first_vector
        second = candidates.sort_values(
            ["diversity_from_first", "representative_score"],
            ascending=[False, False],
        ).iloc[0]
        rows.append(second)
    output = pd.DataFrame(rows).reset_index(drop=True)
    output.insert(0, "selection_rank", np.arange(1, len(output) + 1))
    output["within_cluster_rank"] = output.groupby("design_cluster").cumcount() + 1
    output["selection_is_label_blind"] = True
    output["fig4c_used_for_generation_or_selection"] = False
    output["GAA_or_gap_used_for_generation_or_selection"] = False
    return output


def pool_sequences(pool: dict[int, pd.DataFrame]) -> list[str]:
    return [
        sequence
        for cluster in range(3)
        if cluster in pool and "Sequence" in pool[cluster]
        for sequence in pool[cluster]["Sequence"].head(100).tolist()
    ]


def write_cluster_artifacts(
    training_clustered: pd.DataFrame,
    preprocessor: ClusterPreprocessor,
    clusters: KMeans,
) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training_clustered.to_csv(
        OUTPUT_DIR / "blind_design_training_clusters.csv", index=False
    )
    transformed_centers = clusters.cluster_centers_.copy()
    transformed_centers[:, 3] /= preprocessor.length_weight
    centers = pd.DataFrame(
        preprocessor.scaler.inverse_transform(transformed_centers),
        columns=CLUSTER_FEATURES,
    )
    centers["length"] = np.expm1(centers["length"])
    centers["length_transform"] = "log1p(N)"
    centers["winsor_fraction"] = preprocessor.winsor_fraction
    centers["length_weight"] = preprocessor.length_weight
    centers.insert(0, "design_cluster", np.arange(3))
    centers.to_csv(OUTPUT_DIR / "blind_design_cluster_centers.csv", index=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-count", type=int, default=1_000_000)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--pool-per-cluster", type=int, default=500)
    parser.add_argument("--ga-generations", type=int, default=10)
    parser.add_argument("--ga-children", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260713)
    parser.add_argument("--winsor-fraction", type=float, default=DEFAULT_WINSOR_FRACTION)
    parser.add_argument("--length-weight", type=float, default=DEFAULT_LENGTH_WEIGHT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    bundle = load_bundle()
    training = load_training_data()
    lengths, length_probabilities = empirical_lengths(training)
    training_trimers = trimer_matrix(training["Sequence"].tolist())

    training_scored = score_sequences(
        bundle,
        training["Sequence"].tolist(),
        training_trimers,
        source="training",
    )
    preprocessor, clusters, training_clustered = fit_design_clusters(
        training_scored,
        winsor_fraction=args.winsor_fraction,
        length_weight=args.length_weight,
    )
    write_cluster_artifacts(training_clustered, preprocessor, clusters)

    pool: dict[int, pd.DataFrame] = {}
    generated_random = 0
    while generated_random < args.random_count:
        count = min(args.batch_size, args.random_count - generated_random)
        sequences = sample_sequences(rng, lengths, length_probabilities, count)
        scored = score_sequences(bundle, sequences, training_trimers, source="random")
        scored = assign_clusters(scored, preprocessor, clusters)
        pool = retain_cluster_pool(pool, scored, args.pool_per_cluster)
        generated_random += count
        if generated_random % 100_000 == 0:
            print(f"Blind random candidates scored: {generated_random:,}")

    # The training sequence strings are permitted search seeds; their labels
    # are never read.  This is the genetic-search analogue of exploring the
    # 4^N space from observed sequence anchors, and it prevents rare physical
    # regions from disappearing simply because uniform random sampling missed
    # their extreme composition.
    parents = training["Sequence"].tolist() + pool_sequences(pool)
    generated_genetic = 0
    for generation in range(args.ga_generations):
        children: list[str] = []
        for index in range(args.ga_children):
            left = parents[index % len(parents)]
            if rng.random() < 0.35:
                same_length = [parent for parent in parents if len(parent) == len(left)]
                right = same_length[int(rng.integers(len(same_length)))]
                child = crossover_sequence(rng, left, right)
            else:
                child = mutate_sequence(rng, left)
            children.append(child)
        scored = score_sequences(bundle, children, training_trimers, source="genetic")
        scored = assign_clusters(scored, preprocessor, clusters)
        pool = retain_cluster_pool(pool, scored, args.pool_per_cluster)
        parents = training["Sequence"].tolist() + pool_sequences(pool)
        generated_genetic += args.ga_children
        print(f"Blind genetic generation {generation + 1}/{args.ga_generations}")

    pool_frames: list[pd.DataFrame] = []
    for cluster in range(3):
        frame = pool[cluster].copy()
        frame["cluster_pool_rank"] = np.arange(1, len(frame) + 1)
        pool_frames.append(frame)
    pool_output = pd.concat(pool_frames, ignore_index=True)
    pool_output["random_pool_size"] = args.random_count
    pool_output["genetic_pool_size"] = generated_genetic
    pool_output["length_sampling_source"] = "86 non-precipitate training sequences"
    pool_output["fig4c_used_for_generation_or_selection"] = False
    pool_output["GAA_or_gap_used_for_generation_or_selection"] = False
    pool_output.to_csv(OUTPUT_DIR / "blind_candidate_pool.csv", index=False)

    selected = select_two_per_cluster(pool, training_trimers)
    selected["random_pool_size"] = args.random_count
    selected["genetic_pool_size"] = generated_genetic
    selected["length_values_sampled"] = ",".join(map(str, lengths.tolist()))
    selected["length_counts_training"] = ";".join(
        f"{length}:{count}" for length, count in zip(lengths, (length_probabilities * len(training)).round().astype(int))
    )
    selected.to_csv(OUTPUT_DIR / "blind_representatives.csv", index=False)
    print("Saved blind candidate pool and 6 label-blind representatives")
    print(selected[["selection_rank", "design_cluster", "Sequence", "probability", "length"]].to_string(index=False))


if __name__ == "__main__":
    main()
