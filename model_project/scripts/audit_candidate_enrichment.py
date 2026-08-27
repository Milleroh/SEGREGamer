"""Post-hoc audit of GAA and spacing enrichment in frozen candidate sets.

The motif and spacing fields in this module are calculated only after model
scoring and candidate selection. They are never passed to the RF, Markov
context model, random proposal generator, genetic mutation operator, or
representative-cell selector.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .design_candidates import random_sequences
from .pipeline import OUTPUT_DIR
from .sequence_architecture import architecture_features


CANDIDATE_PATH = OUTPUT_DIR / "candidate_scores.csv"
REPRESENTATIVE_PATH = OUTPUT_DIR / "representative_candidates.csv"


def architecture_frame(sequences: list[str], group: str) -> pd.DataFrame:
    output = pd.DataFrame(
        [architecture_features(sequence) for sequence in sequences]
    )
    output.insert(0, "Sequence", sequences)
    output.insert(0, "audit_group", group)
    output["has_GAA"] = output["GAA_count"] > 0
    output["has_repeated_GAA"] = output["GAA_count"] > 1
    output["motif_or_spacing_used_for_selection"] = False
    return output


def bootstrap_mean_ci(
    values: np.ndarray, rng: np.random.Generator, iterations: int
) -> tuple[float, float]:
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan
    estimates = np.empty(iterations, dtype=np.float64)
    for index in range(iterations):
        sample = rng.choice(values, size=len(values), replace=True)
        estimates[index] = sample.mean()
    return tuple(np.percentile(estimates, [2.5, 97.5]).tolist())


def enrichment_summary(
    frame: pd.DataFrame, bootstrap: int, seed: int
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    metrics = (
        "GAA_count",
        "GAA_coverage",
        "GAA_gap_mean",
        "GAA_gap_sd",
        "GAA_spacing_regularity",
        "best_repeat_identity",
    )
    rows: list[dict[str, object]] = []
    random_reference = frame.loc[
        frame["audit_group"] == "uniform_random_reference"
    ]
    reference_means = {
        metric: float(
            random_reference.loc[
                random_reference["has_repeated_GAA"]
                if metric.startswith("GAA_gap") or metric == "GAA_spacing_regularity"
                else np.ones(len(random_reference), dtype=bool),
                metric,
            ].dropna().mean()
        )
        for metric in metrics
    }
    for group, values in frame.groupby("audit_group", sort=False):
        for metric in metrics:
            metric_values = values.loc[
                values["has_repeated_GAA"]
                if metric.startswith("GAA_gap") or metric == "GAA_spacing_regularity"
                else np.ones(len(values), dtype=bool),
                metric,
            ]
            finite = metric_values.to_numpy(dtype=float)
            finite = finite[np.isfinite(finite)]
            low, high = bootstrap_mean_ci(finite, rng, bootstrap)
            mean = float(np.mean(finite)) if len(finite) else np.nan
            reference = reference_means[metric]
            rows.append(
                {
                    "audit_group": group,
                    "metric": metric,
                    "n_total": len(values),
                    "n_defined": len(finite),
                    "mean": mean,
                    "median": float(np.median(finite)) if len(finite) else np.nan,
                    "mean_ci_low": low,
                    "mean_ci_high": high,
                    "uniform_random_mean": reference,
                    "enrichment_ratio_vs_uniform": (
                        mean / reference
                        if np.isfinite(reference) and abs(reference) > 1e-12
                        else np.nan
                    ),
                    "motif_or_spacing_used_for_selection": False,
                }
            )
        for metric in ("has_GAA", "has_repeated_GAA"):
            proportion = float(values[metric].mean())
            reference = float(random_reference[metric].mean())
            rows.append(
                {
                    "audit_group": group,
                    "metric": metric,
                    "n_total": len(values),
                    "n_defined": len(values),
                    "mean": proportion,
                    "median": float(values[metric].median()),
                    "mean_ci_low": np.nan,
                    "mean_ci_high": np.nan,
                    "uniform_random_mean": reference,
                    "enrichment_ratio_vs_uniform": (
                        proportion / reference if reference > 0 else np.nan
                    ),
                    "motif_or_spacing_used_for_selection": False,
                }
            )
    return pd.DataFrame(rows)


def count_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    output = (
        frame.groupby(["audit_group", "GAA_count"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    totals = output.groupby("audit_group")["count"].transform("sum")
    output["fraction"] = output["count"] / totals
    output["motif_or_spacing_used_for_selection"] = False
    return output


def spacing_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        gaps = str(row["GAA_start_gaps"])
        if not gaps or gaps == "nan":
            continue
        for gap in gaps.split(";"):
            if gap:
                rows.append(
                    {
                        "audit_group": row["audit_group"],
                        "GAA_start_gap": int(gap),
                        "motif_or_spacing_used_for_selection": False,
                    }
                )
    output = pd.DataFrame(rows)
    if output.empty:
        return output
    counts = (
        output.groupby(["audit_group", "GAA_start_gap"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    totals = counts.groupby("audit_group")["count"].transform("sum")
    counts["fraction"] = counts["count"] / totals
    counts["motif_or_spacing_used_for_selection"] = False
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-reference", type=int, default=100_000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260712)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    candidates = pd.read_csv(CANDIDATE_PATH)
    representatives = pd.read_csv(REPRESENTATIVE_PATH)
    rng = np.random.default_rng(args.seed)
    random_reference = random_sequences(rng, args.random_reference)

    frames = [architecture_frame(random_reference, "uniform_random_reference")]
    for design_class in ("high_core_shell", "low_single_phase_control"):
        sequences = candidates.loc[
            candidates["design_class"] == design_class, "Sequence"
        ].astype(str).tolist()
        frames.append(architecture_frame(sequences, design_class))
    frames.append(
        architecture_frame(
            representatives["Sequence"].astype(str).tolist(),
            "six_training_supported_representatives",
        )
    )
    audit = pd.concat(frames, ignore_index=True, sort=False)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    enrichment_summary(audit, args.bootstrap, args.seed).to_csv(
        OUTPUT_DIR / "candidate_posthoc_enrichment_summary.csv", index=False
    )
    count_distribution(audit).to_csv(
        OUTPUT_DIR / "candidate_posthoc_gaa_count_distribution.csv", index=False
    )
    spacing_distribution(audit).to_csv(
        OUTPUT_DIR / "candidate_posthoc_spacing_distribution.csv", index=False
    )
    print(
        enrichment_summary(audit, min(args.bootstrap, 200), args.seed)
        .loc[lambda frame: frame["metric"].isin(["GAA_count", "has_GAA", "GAA_gap_mean"])]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
