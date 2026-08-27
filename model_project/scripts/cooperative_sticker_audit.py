"""Audit length dependence and stability of cooperative sticker models."""

from __future__ import annotations

import argparse
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .cooperative_sticker import (
    COOPERATIVE_FEATURE_NAMES,
    MULTIVALENCY_FEATURE_NAMES,
    cooperative_feature_matrix,
)
from .cooperative_sticker_test import (
    MODEL_FEATURES,
    aggregate_predictions,
    comparison_table,
    evaluate_models,
    make_rf,
    metric_values,
    outer_splits,
)
from .data import (
    PROJECT_DIR,
    load_training_data,
    sequence_family_groups,
)
from .physics import PHYSICS_NAMES, feature_matrix


OUTPUT_DIR = PROJECT_DIR / "outputs"
PRIMARY_EXPLORATORY_MODEL = (
    "physics_sticker_multivalency_state_markov_rf"
)
BENCHMARK_MODELS = (
    "physics_rf",
    "physics_nucleotide_markov_rf",
    "physics_sticker_multivalency_rf",
)


def length_audit_features(frame: pd.DataFrame) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    lengths = frame["Sequence"].str.len().to_numpy(dtype=float)
    dimer_counts = np.maximum(lengths - 1.0, 1.0)
    internal_counts = np.maximum(lengths - 2.0, 1.0)
    physics = feature_matrix(sequences)
    cooperative = cooperative_feature_matrix(sequences)

    values = pd.DataFrame(
        np.column_stack([physics, cooperative]),
        columns=[*PHYSICS_NAMES, *COOPERATIVE_FEATURE_NAMES],
    )
    values["delta_eps_per_base"] = values["delta_eps"] / lengths
    values["delta_stack_per_dimer"] = (
        values["delta_stack"] / dimer_counts
    )
    values["sticker_total_per_internal_site"] = (
        values["sticker_total"] / internal_counts
    )
    values["sticker_power_per_internal_site"] = (
        values["sticker_power"] / internal_counts
    )
    values["adjacent_cooperation_per_internal_pair"] = (
        values["adjacent_cooperation"]
        / np.maximum(lengths - 3.0, 1.0)
    )
    values["pair_contact_per_internal_site"] = (
        values["pair_contact"] / internal_counts
    )

    extensive = {
        "delta_eps",
        "delta_stack",
        "sticker_total",
        "sticker_power",
        "adjacent_cooperation",
        "pair_contact",
        "effective_sticker_count",
    }
    rows: list[dict[str, object]] = []
    for feature in values:
        pearson = float(np.corrcoef(lengths, values[feature])[0, 1])
        spearman = float(spearmanr(lengths, values[feature]).statistic)
        rows.append(
            {
                "feature": feature,
                "feature_role": (
                    "extensive_or_length_accumulating"
                    if feature in extensive
                    else "intensive_or_normalized"
                ),
                "pearson_r_with_length": pearson,
                "spearman_r_with_length": spearman,
            }
        )
    return pd.DataFrame(rows)


def length_model_inputs(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    sequences = frame["Sequence"].to_numpy()
    lengths = frame["Sequence"].str.len().to_numpy(dtype=float)
    dimer_counts = np.maximum(lengths - 1.0, 1.0)
    physics = feature_matrix(sequences)
    cooperative = cooperative_feature_matrix(sequences)
    cooperative_lookup = {
        name: cooperative[:, index]
        for index, name in enumerate(COOPERATIVE_FEATURE_NAMES)
    }
    multivalency = np.column_stack(
        [cooperative_lookup[name] for name in MULTIVALENCY_FEATURE_NAMES]
    )
    intensive = np.column_stack(
        [
            physics[:, 0] / lengths,
            physics[:, 1] / dimer_counts,
            physics[:, 2],
        ]
    )
    extensive = physics
    return {
        "length_only_audit": lengths[:, None],
        "intensive_physics_audit": intensive,
        "extensive_physics": extensive,
        "extensive_physics_plus_length_audit": np.column_stack(
            [extensive, lengths]
        ),
        "physics_multivalency": np.column_stack(
            [extensive, multivalency]
        ),
        "physics_multivalency_plus_length_audit": np.column_stack(
            [extensive, multivalency, lengths]
        ),
    }


def evaluate_length_models(
    frame: pd.DataFrame,
    repeats: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = frame["target"].to_numpy(dtype=int)
    groups = sequence_family_groups(frame["Sequence"].to_numpy())
    inputs = length_model_inputs(frame)
    rows: list[dict[str, object]] = []
    for repeat, fold, train, validation in outer_splits(
        labels,
        repeats,
        groups,
    ):
        for model_name, values in inputs.items():
            probability = make_rf().fit(
                values[train],
                labels[train],
            ).predict_proba(values[validation])[:, 1]
            for local_index, sample_index in enumerate(validation):
                rows.append(
                    {
                        "cv_scheme": "family_grouped",
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(sample_index),
                        "ID": frame.iloc[sample_index]["ID"],
                        "Name": frame.iloc[sample_index]["Name"],
                        "Sequence": frame.iloc[sample_index]["Sequence"],
                        "length": int(
                            len(frame.iloc[sample_index]["Sequence"])
                        ),
                        "label": int(labels[sample_index]),
                        "model": model_name,
                        "probability": float(probability[local_index]),
                    }
                )
    long = pd.DataFrame(rows)
    aggregated = (
        long.groupby(
            [
                "cv_scheme",
                "sample_index",
                "ID",
                "Name",
                "Sequence",
                "length",
                "label",
                "model",
            ],
            as_index=False,
        )
        .agg(
            probability=("probability", "mean"),
            probability_sd=("probability", "std"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["model", "sample_index"])
    )
    comparison_rows = []
    for model_name, group in aggregated.groupby("model"):
        comparison_rows.append(
            {
                "cv_scheme": "family_grouped",
                "model": model_name,
                "n_features": inputs[model_name].shape[1],
                **metric_values(
                    group["label"].to_numpy(dtype=int),
                    group["probability"].to_numpy(dtype=float),
                ),
            }
        )
    comparison = pd.DataFrame(comparison_rows).sort_values(
        "balanced_accuracy",
        ascending=False,
    )
    return aggregated, comparison


def repeat_metrics(long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model, repeat), group in long.groupby(
        ["cv_scheme", "model", "repeat"]
    ):
        per_sample = (
            group.groupby("sample_index", as_index=False)
            .agg(
                label=("label", "first"),
                probability=("probability", "mean"),
            )
        )
        rows.append(
            {
                "cv_scheme": scheme,
                "model": model,
                "repeat": int(repeat),
                **metric_values(
                    per_sample["label"].to_numpy(dtype=int),
                    per_sample["probability"].to_numpy(dtype=float),
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["cv_scheme", "model", "repeat"]
    )


def _metric_delta(
    labels: np.ndarray,
    candidate: np.ndarray,
    benchmark: np.ndarray,
) -> dict[str, float]:
    candidate_metrics = metric_values(labels, candidate)
    benchmark_metrics = metric_values(labels, benchmark)
    return {
        metric: candidate_metrics[metric] - benchmark_metrics[metric]
        for metric in ("balanced_accuracy", "roc_auc", "brier")
    }


def paired_cluster_bootstrap(
    aggregated: pd.DataFrame,
    iterations: int,
    seed: int = 42,
) -> pd.DataFrame:
    grouped = aggregated.loc[
        aggregated["cv_scheme"] == "family_grouped"
    ].copy()
    wide = grouped.pivot(
        index=[
            "sample_index",
            "ID",
            "Name",
            "Sequence",
            "label",
        ],
        columns="model",
        values="probability",
    ).reset_index()
    wide["family"] = sequence_family_groups(
        wide["Sequence"].to_numpy()
    )
    families = np.sort(wide["family"].unique())
    family_indices = {
        family: np.flatnonzero(wide["family"].to_numpy() == family)
        for family in families
    }
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []

    for benchmark_name in BENCHMARK_MODELS:
        observed = _metric_delta(
            wide["label"].to_numpy(dtype=int),
            wide[PRIMARY_EXPLORATORY_MODEL].to_numpy(dtype=float),
            wide[benchmark_name].to_numpy(dtype=float),
        )
        samples: dict[str, list[float]] = defaultdict(list)
        for _ in range(iterations):
            selected = rng.choice(families, size=len(families), replace=True)
            indices = np.concatenate(
                [family_indices[int(family)] for family in selected]
            )
            labels = wide.iloc[indices]["label"].to_numpy(dtype=int)
            if len(np.unique(labels)) < 2:
                continue
            delta = _metric_delta(
                labels,
                wide.iloc[indices][
                    PRIMARY_EXPLORATORY_MODEL
                ].to_numpy(dtype=float),
                wide.iloc[indices][benchmark_name].to_numpy(dtype=float),
            )
            for metric, value in delta.items():
                samples[metric].append(value)
        for metric, values in samples.items():
            array = np.asarray(values, dtype=float)
            rows.append(
                {
                    "resampling_unit": "sequence_family",
                    "candidate_model": PRIMARY_EXPLORATORY_MODEL,
                    "benchmark_model": benchmark_name,
                    "metric": metric,
                    "observed_delta_candidate_minus_benchmark": observed[
                        metric
                    ],
                    "ci_low": float(np.percentile(array, 2.5)),
                    "ci_high": float(np.percentile(array, 97.5)),
                    "probability_delta_gt_zero": float(
                        np.mean(array > 0.0)
                    ),
                    "bootstrap_iterations_retained": int(len(array)),
                }
            )
    return pd.DataFrame(rows)


def family_influence_audit(aggregated: pd.DataFrame) -> pd.DataFrame:
    grouped = aggregated.loc[
        aggregated["cv_scheme"] == "family_grouped"
    ].copy()
    wide = grouped.pivot(
        index=[
            "sample_index",
            "ID",
            "Name",
            "Sequence",
            "label",
        ],
        columns="model",
        values="probability",
    ).reset_index()
    wide["family"] = sequence_family_groups(
        wide["Sequence"].to_numpy()
    )
    rows: list[dict[str, object]] = []
    for benchmark_name in BENCHMARK_MODELS:
        for family in sorted(wide["family"].unique()):
            kept = wide.loc[wide["family"] != family]
            removed = wide.loc[wide["family"] == family]
            delta = _metric_delta(
                kept["label"].to_numpy(dtype=int),
                kept[PRIMARY_EXPLORATORY_MODEL].to_numpy(dtype=float),
                kept[benchmark_name].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "candidate_model": PRIMARY_EXPLORATORY_MODEL,
                    "benchmark_model": benchmark_name,
                    "removed_family": int(family),
                    "removed_n": int(len(removed)),
                    "removed_names": ";".join(
                        removed["Name"].astype(str).tolist()
                    ),
                    **{
                        f"delta_{metric}_after_removal": value
                        for metric, value in delta.items()
                    },
                }
            )
    return pd.DataFrame(rows)


def misclassification_audit(
    aggregated: pd.DataFrame,
    frame: pd.DataFrame,
) -> pd.DataFrame:
    grouped = aggregated.loc[
        aggregated["cv_scheme"] == "family_grouped"
    ].copy()
    models = [
        "physics_rf",
        "physics_nucleotide_markov_rf",
        PRIMARY_EXPLORATORY_MODEL,
    ]
    wide = grouped.loc[grouped["model"].isin(models)].pivot(
        index=[
            "sample_index",
            "ID",
            "Name",
            "Sequence",
            "label",
        ],
        columns="model",
        values="probability",
    ).reset_index()
    lengths = frame["Sequence"].str.len().to_numpy(dtype=int)
    physics = feature_matrix(frame["Sequence"].to_numpy())
    cooperative = cooperative_feature_matrix(frame["Sequence"].to_numpy())
    feature_frame = pd.DataFrame(
        np.column_stack([physics, cooperative]),
        columns=[*PHYSICS_NAMES, *COOPERATIVE_FEATURE_NAMES],
    )
    feature_frame["length"] = lengths
    feature_frame["sample_index"] = np.arange(len(frame))
    wide = wide.merge(feature_frame, on="sample_index", how="left")
    for model in models:
        wide[f"{model}_prediction"] = (
            wide[model] >= 0.50
        ).astype(int)
        wide[f"{model}_correct"] = (
            wide[f"{model}_prediction"] == wide["label"]
        )
    wide["family"] = sequence_family_groups(
        wide["Sequence"].to_numpy()
    )
    return wide.sort_values(
        [
            f"{PRIMARY_EXPLORATORY_MODEL}_correct",
            "label",
            PRIMARY_EXPLORATORY_MODEL,
        ]
    )


def chain_length_oof_predictions(
    aggregated: pd.DataFrame,
) -> pd.DataFrame:
    names = [
        "[TTAGAA]1",
        "[TTAGAA]2",
        "[TTAGAA]4",
        "[TTAGAA]8",
        "[TTAGAA]16",
    ]
    models = [
        "physics_rf",
        "physics_sticker_multivalency_rf",
        PRIMARY_EXPLORATORY_MODEL,
    ]
    selected = aggregated.loc[
        (aggregated["cv_scheme"] == "family_grouped")
        & aggregated["Name"].isin(names)
        & aggregated["model"].isin(models)
    ]
    output = selected.pivot(
        index=["ID", "Name", "Sequence", "label"],
        columns="model",
        values="probability",
    ).reset_index()
    output["repeat_count"] = output["Name"].str.extract(
        r"\](\d+)$"
    ).astype(int)
    output["sequence_length"] = output["Sequence"].str.len()
    return output.sort_values("repeat_count")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()

    length_audit_features(training).to_csv(
        OUTPUT_DIR / "cooperative_length_feature_audit.csv",
        index=False,
    )
    length_predictions, length_comparison = evaluate_length_models(
        training,
        args.repeats,
    )
    length_predictions.to_csv(
        OUTPUT_DIR / "cooperative_length_model_predictions.csv",
        index=False,
    )
    length_comparison.to_csv(
        OUTPUT_DIR / "cooperative_length_model_comparison.csv",
        index=False,
    )

    fixed_length = training.loc[
        training["Sequence"].str.len() == 24
    ].reset_index(drop=True)
    fixed_long = evaluate_models(
        fixed_length,
        args.repeats,
        grouped=True,
    )
    fixed_long.to_csv(
        OUTPUT_DIR / "cooperative_fixed_length_24_predictions_long.csv",
        index=False,
    )
    fixed_aggregated = aggregate_predictions(fixed_long)
    fixed_aggregated.to_csv(
        OUTPUT_DIR / "cooperative_fixed_length_24_predictions.csv",
        index=False,
    )
    comparison_table(
        fixed_aggregated,
        args.bootstrap,
    ).to_csv(
        OUTPUT_DIR / "cooperative_fixed_length_24_model_comparison.csv",
        index=False,
    )

    long = pd.read_csv(
        OUTPUT_DIR / "cooperative_cv_predictions_long.csv"
    )
    aggregated = pd.read_csv(
        OUTPUT_DIR / "cooperative_cv_predictions.csv"
    )
    repeat_metrics(long).to_csv(
        OUTPUT_DIR / "cooperative_repeat_stability.csv",
        index=False,
    )
    paired_cluster_bootstrap(
        aggregated,
        args.bootstrap,
    ).to_csv(
        OUTPUT_DIR / "cooperative_paired_family_bootstrap.csv",
        index=False,
    )
    family_influence_audit(aggregated).to_csv(
        OUTPUT_DIR / "cooperative_family_influence.csv",
        index=False,
    )
    misclassification_audit(aggregated, training).to_csv(
        OUTPUT_DIR / "cooperative_misclassification_audit.csv",
        index=False,
    )
    chain_length_oof_predictions(aggregated).to_csv(
        OUTPUT_DIR / "cooperative_chain_length_oof_predictions.csv",
        index=False,
    )

    print("Length audit:")
    print(length_comparison.to_string(index=False))
    print("\nFixed 24-nt subset:")
    fixed_table = pd.read_csv(
        OUTPUT_DIR / "cooperative_fixed_length_24_model_comparison.csv"
    )
    print(
        fixed_table[
            ["model", "balanced_accuracy", "roc_auc"]
        ]
        .sort_values("balanced_accuracy", ascending=False)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
