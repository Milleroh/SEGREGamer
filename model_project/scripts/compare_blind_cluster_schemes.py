"""Compare label-free design-cluster transforms using training data only.

This script deliberately does not import ``load_seg_data`` and never opens the
Fig4c file.  It compares robust coordinate transforms before the blind search
is rerun.  The selected rule is based only on unsupervised cluster quality:
bootstrap stability, silhouette, and minimum cluster support.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .blind_design_search import (
    DEFAULT_LENGTH_WEIGHT,
    DEFAULT_WINSOR_FRACTION,
    fit_cluster_preprocessor,
    score_sequences,
    trimer_matrix,
)
from .data import load_training_data
from .pipeline import OUTPUT_DIR, load_bundle


SEED = 20260713
N_CLUSTERS = 3
BOOTSTRAP_REPEATS = 200


def normalized_entropy(counts: np.ndarray) -> float:
    probabilities = counts / counts.sum()
    entropy = -(probabilities * np.log(probabilities)).sum()
    return float(entropy / np.log(len(counts)))


def bootstrap_stability(
    transformed: np.ndarray,
    reference_labels: np.ndarray,
    repeats: int = BOOTSTRAP_REPEATS,
) -> tuple[float, float]:
    rng = np.random.default_rng(SEED)
    values: list[float] = []
    for repeat in range(repeats):
        indices = rng.integers(0, len(transformed), size=len(transformed))
        model = KMeans(
            n_clusters=N_CLUSTERS,
            n_init=50,
            random_state=SEED + repeat + 1,
        ).fit(transformed[indices])
        predicted = model.predict(transformed)
        values.append(adjusted_rand_score(reference_labels, predicted))
    return float(np.mean(values)), float(np.std(values, ddof=1))


def evaluate_scheme(
    training_scored: pd.DataFrame,
    name: str,
    winsor_fraction: float,
    length_weight: float,
) -> dict[str, object]:
    preprocessor = fit_cluster_preprocessor(
        training_scored,
        winsor_fraction=winsor_fraction,
        length_weight=length_weight,
    )
    transformed = preprocessor.transform(training_scored)
    model = KMeans(n_clusters=N_CLUSTERS, n_init=100, random_state=SEED).fit(
        transformed
    )
    labels = model.labels_
    counts = np.bincount(labels, minlength=N_CLUSTERS)
    stability, stability_sd = bootstrap_stability(transformed, labels)
    return {
        "scheme": name,
        "winsor_fraction": winsor_fraction,
        "length_weight": length_weight,
        "cluster_0_count": int(counts[0]),
        "cluster_1_count": int(counts[1]),
        "cluster_2_count": int(counts[2]),
        "min_cluster_count": int(counts.min()),
        "min_cluster_fraction": float(counts.min() / len(labels)),
        "cluster_entropy": normalized_entropy(counts),
        "silhouette": float(silhouette_score(transformed, labels)),
        "bootstrap_ari_mean": stability,
        "bootstrap_ari_sd": stability_sd,
        "label_free": True,
        "seg1_seg6_used": False,
    }


def select_scheme(results: pd.DataFrame) -> pd.Series:
    """Apply the pre-registered, label-free selection rule.

    A design region must have at least ten training examples and normalized
    cluster entropy >= 0.85.  Among eligible schemes, stability is primary.
    Stability values within 1% of the best eligible value are treated as
    equivalent; then the least aggressive coordinate transformation is chosen
    (lower winsorization, followed by a length weight closest to 1.0).  This
    prevents a marginal silhouette gain from justifying unnecessary clipping.
    """
    eligible = results.loc[
        (results["min_cluster_count"] >= 10)
        & (results["cluster_entropy"] >= 0.85)
    ].copy()
    if eligible.empty:
        raise RuntimeError("No cluster scheme meets the pre-registered support rules")
    best_stability = eligible["bootstrap_ari_mean"].max()
    stability_band = eligible.loc[
        eligible["bootstrap_ari_mean"] >= best_stability * 0.99
    ].copy()
    selected = stability_band.sort_values(
        ["winsor_fraction", "length_weight"],
        key=lambda values: (
            values
            if values.name == "winsor_fraction"
            else (values - 1.0).abs()
        ),
        ascending=[True, True],
    ).iloc[0]
    return selected


def main() -> None:
    bundle = load_bundle()
    training = load_training_data()
    training_trimers = trimer_matrix(training["Sequence"].tolist())
    training_scored = score_sequences(
        bundle,
        training["Sequence"].tolist(),
        training_trimers,
        source="training",
    )

    schemes = [
        ("current_log_length", 0.00, 1.00),
        ("winsor10_log_length", 0.10, 1.00),
        ("winsor15_log_length", 0.15, 1.00),
        ("winsor15_length_weight125", DEFAULT_WINSOR_FRACTION, DEFAULT_LENGTH_WEIGHT),
        ("winsor20_length_weight125", 0.20, 1.25),
    ]
    results = pd.DataFrame(
        evaluate_scheme(training_scored, name, winsor, weight)
        for name, winsor, weight in schemes
    )
    selected = select_scheme(results)
    results["eligible"] = (
        (results["min_cluster_count"] >= 10)
        & (results["cluster_entropy"] >= 0.85)
    )
    results["selected"] = results["scheme"].eq(selected["scheme"])
    results["selection_rule"] = (
        "min_cluster_count>=10; entropy>=0.85; maximize bootstrap ARI; "
        "within 1% choose least aggressive transform"
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / "blind_cluster_scheme_comparison.csv"
    results.to_csv(output_path, index=False)
    selected_path = OUTPUT_DIR / "blind_cluster_scheme_selection.csv"
    pd.DataFrame([selected]).assign(
        selected_by="training-only unsupervised metrics",
        seg1_seg6_used=False,
    ).to_csv(selected_path, index=False)

    print(results.to_string(index=False))
    print(f"\nSelected scheme: {selected['scheme']}")
    print(f"Saved {output_path}")
    print(f"Saved {selected_path}")


if __name__ == "__main__":
    main()
