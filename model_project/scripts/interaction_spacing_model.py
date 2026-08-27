"""Strict CV comparison for physical interaction-code and spacing features.

This script keeps the 86-row non-precipitate training set fixed and scores
Seg1-Seg6 only after the model is fitted on all training rows.  The new
``C_interaction`` and ``C_spacing`` descriptors are label-independent; only
the second-order Markov feature is cross-fitted inside each outer fold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, sequence_family_groups
from .interaction_spacing import (
    interaction_spacing_features,
    interaction_spacing_feature_matrix,
)
from .markov import fit_second_order_markov
from .physics import feature_matrix
from .pipeline import (
    OUTPUT_DIR,
    _crossfit_markov,
    _inner_splits,
    _outer_splits,
    aggregate_oof,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


MODEL_NAMES = (
    "physics_rf",
    "physics_markov_rf",
    "physics_interaction_rf",
    "physics_spacing_rf",
    "physics_interaction_spacing_rf",
)


def _inputs(
    physics: np.ndarray,
    markov: np.ndarray,
    interaction: np.ndarray,
    spacing: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "physics_rf": physics,
        "physics_markov_rf": np.column_stack([physics, markov]),
        "physics_interaction_rf": np.column_stack([physics, interaction]),
        "physics_spacing_rf": np.column_stack([physics, spacing]),
        "physics_interaction_spacing_rf": np.column_stack(
            [physics, interaction, spacing]
        ),
    }


def evaluate_models(
    frame: pd.DataFrame,
    repeats: int,
    grouped: bool,
) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    interaction_spacing = interaction_spacing_feature_matrix(sequences)
    interaction = interaction_spacing[:, 0]
    spacing = interaction_spacing[:, 1]
    groups = sequence_family_groups(sequences) if grouped else None
    scheme = "family_grouped" if grouped else "repeated_stratified"
    rows: list[dict[str, object]] = []

    for repeat, fold, outer_train, outer_validation in _outer_splits(
        labels, repeats, groups
    ):
        train_sequences = sequences[outer_train]
        validation_sequences = sequences[outer_validation]
        train_labels = labels[outer_train]
        train_physics = physics[outer_train]
        validation_physics = physics[outer_validation]
        train_interaction = interaction[outer_train]
        validation_interaction = interaction[outer_validation]
        train_spacing = spacing[outer_train]
        validation_spacing = spacing[outer_validation]
        train_groups = groups[outer_train] if groups is not None else None
        inner = _inner_splits(
            train_labels,
            seed=10_000 + repeat * 100 + fold,
            groups=train_groups,
        )
        train_markov, validation_markov, _ = _crossfit_markov(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
        )
        train_inputs = _inputs(
            train_physics,
            train_markov,
            train_interaction,
            train_spacing,
        )
        validation_inputs = _inputs(
            validation_physics,
            validation_markov,
            validation_interaction,
            validation_spacing,
        )
        for model_name in MODEL_NAMES:
            model = make_rf().fit(train_inputs[model_name], train_labels)
            probabilities = model.predict_proba(
                validation_inputs[model_name]
            )[:, 1]
            for local_index, sample_index in enumerate(outer_validation):
                rows.append(
                    {
                        "cv_scheme": scheme,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(sample_index),
                        "ID": frame.iloc[sample_index]["ID"],
                        "Name": frame.iloc[sample_index]["Name"],
                        "Sequence": sequences[sample_index],
                        "label": int(labels[sample_index]),
                        "model": model_name,
                        "probability": float(probabilities[local_index]),
                        "delta_eps": float(physics[sample_index, 0]),
                        "delta_stack": float(physics[sample_index, 1]),
                        "stack_mean": float(physics[sample_index, 2]),
                        "C_ctx": np.nan,
                        "C_markov": (
                            float(validation_markov[local_index])
                            if model_name == "physics_markov_rf"
                            else np.nan
                        ),
                        "C_interaction": float(interaction[sample_index]),
                        "C_spacing": float(spacing[sample_index]),
                    }
                )
    return pd.DataFrame(rows)


def build_comparison(
    aggregated: pd.DataFrame,
    bootstrap_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in aggregated.groupby(
        ["cv_scheme", "model"]
    ):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        values = metric_values(labels, probabilities)
        intervals = bootstrap_metrics(
            labels,
            probabilities,
            iterations=bootstrap_iterations,
            seed=42,
        )
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model_name,
            **values,
        }
        for metric_name, (lower, upper) in intervals.items():
            row[f"{metric_name}_ci_low"] = lower
            row[f"{metric_name}_ci_high"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def _frozen_predictions(
    training: pd.DataFrame,
    seg: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    train_sequences = training["Sequence"].to_numpy()
    seg_sequences = seg["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    train_physics = feature_matrix(train_sequences)
    seg_physics = feature_matrix(seg_sequences)
    train_is = interaction_spacing_feature_matrix(train_sequences)
    seg_is = interaction_spacing_feature_matrix(seg_sequences)

    markov = fit_second_order_markov(train_sequences, labels)
    train_markov = markov.score_many(train_sequences)
    seg_markov = markov.score_many(seg_sequences)
    train_inputs = _inputs(
        train_physics,
        train_markov,
        train_is[:, 0],
        train_is[:, 1],
    )
    seg_inputs = _inputs(
        seg_physics,
        seg_markov,
        seg_is[:, 0],
        seg_is[:, 1],
    )

    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    output["delta_eps"] = seg_physics[:, 0]
    output["delta_stack"] = seg_physics[:, 1]
    output["stack_mean"] = seg_physics[:, 2]
    output["C_markov"] = seg_markov
    output["C_interaction"] = seg_is[:, 0]
    output["C_spacing"] = seg_is[:, 1]
    for model_name in MODEL_NAMES:
        model = make_rf().fit(train_inputs[model_name], labels)
        probabilities = model.predict_proba(seg_inputs[model_name])[:, 1]
        output[f"{model_name}_probability"] = probabilities
        output[f"{model_name}_phase"] = np.where(
            probabilities >= 0.50, "core-shell", "single-phase"
        )

    feature_rows: list[dict[str, object]] = []
    for source, frame, physics, is_values, markov_values in (
        ("training", training, train_physics, train_is, train_markov),
        ("seg", seg, seg_physics, seg_is, seg_markov),
    ):
        for index, row in frame.reset_index(drop=True).iterrows():
            details = interaction_spacing_features(row["Sequence"]).as_dict()
            feature_rows.append(
                {
                    "source": source,
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "Sequence": row["Sequence"],
                    "Label": row["Label"],
                    "target": row["target"],
                    "delta_eps": physics[index, 0],
                    "delta_stack": physics[index, 1],
                    "stack_mean": physics[index, 2],
                    "C_markov": markov_values[index],
                    **details,
                }
            )
    return output, pd.DataFrame(feature_rows)


def _mutagenesis(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    substitutions = {
        "GAA": ("GAC", "GAG", "GAT", "CAA", "AAA", "TAA"),
    }
    for _, row in frame.iterrows():
        sequence = row["Sequence"]
        for motif, replacements in substitutions.items():
            for start in range(len(sequence) - len(motif) + 1):
                if sequence[start : start + len(motif)] != motif:
                    continue
                baseline = interaction_spacing_features(sequence)
                for replacement in replacements:
                    mutant = sequence[:start] + replacement + sequence[start + 3 :]
                    changed = interaction_spacing_features(mutant)
                    rows.append(
                        {
                            "Name": row["Name"],
                            "source": "seg" if str(row["Name"]).startswith("Seg") else "training",
                            "start_1based": start + 1,
                            "wild_type": motif,
                            "replacement": replacement,
                            "sequence": sequence,
                            "mutant_sequence": mutant,
                            "delta_C_interaction": changed.C_interaction - baseline.C_interaction,
                            "delta_C_spacing": changed.C_spacing - baseline.C_spacing,
                        }
                    )
    return pd.DataFrame(rows)


def _reorder_controls(
    frame: pd.DataFrame,
    samples_per_sequence: int = 100,
    keep_per_sequence: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    """Select composition-preserving shuffles nearest in 3-physics space."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    scale = np.asarray([10.0, 10.0, 1.0])
    for _, row in frame.iterrows():
        sequence = row["Sequence"]
        baseline_physics = feature_matrix([sequence])[0]
        baseline_is = interaction_spacing_features(sequence)
        candidates: list[tuple[float, str]] = []
        chars = np.asarray(list(sequence))
        for _ in range(samples_per_sequence):
            shuffled = "".join(rng.permutation(chars))
            if shuffled == sequence:
                continue
            values = feature_matrix([shuffled])[0]
            distance = float(np.linalg.norm((values - baseline_physics) / scale))
            candidates.append((distance, shuffled))
        candidates.sort(key=lambda item: item[0])
        seen: set[str] = set()
        for distance, shuffled in candidates:
            if shuffled in seen:
                continue
            seen.add(shuffled)
            values = feature_matrix([shuffled])[0]
            is_values = interaction_spacing_features(shuffled)
            rows.append(
                {
                    "Name": row["Name"],
                    "original_sequence": sequence,
                    "control_sequence": shuffled,
                    "physics_distance_scaled": distance,
                    "delta_eps_original": baseline_physics[0],
                    "delta_stack_original": baseline_physics[1],
                    "stack_mean_original": baseline_physics[2],
                    "delta_eps_control": values[0],
                    "delta_stack_control": values[1],
                    "stack_mean_control": values[2],
                    "C_interaction_original": baseline_is.C_interaction,
                    "C_spacing_original": baseline_is.C_spacing,
                    "C_interaction_control": is_values.C_interaction,
                    "C_spacing_control": is_values.C_spacing,
                }
            )
            if len(seen) >= keep_per_sequence:
                break
    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--reorder-samples", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    seg = load_seg_data()

    predictions = pd.concat(
        [
            evaluate_models(training, args.repeats, grouped=False),
            evaluate_models(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    predictions.to_csv(
        OUTPUT_DIR / "interaction_spacing_cv_predictions_long.csv", index=False
    )
    aggregated = aggregate_oof(predictions)
    aggregated.to_csv(
        OUTPUT_DIR / "interaction_spacing_cv_predictions.csv", index=False
    )
    comparison = build_comparison(aggregated, args.bootstrap)
    comparison.to_csv(
        OUTPUT_DIR / "interaction_spacing_model_comparison.csv", index=False
    )

    seg_output, feature_output = _frozen_predictions(training, seg)
    seg_output.to_csv(
        OUTPUT_DIR / "interaction_spacing_seg_predictions.csv", index=False
    )
    feature_output.to_csv(
        OUTPUT_DIR / "interaction_spacing_features.csv", index=False
    )
    pd.concat([training, seg], ignore_index=True).pipe(_mutagenesis).to_csv(
        OUTPUT_DIR / "interaction_spacing_mutagenesis.csv", index=False
    )
    pd.concat([training, seg], ignore_index=True).pipe(
        _reorder_controls, samples_per_sequence=args.reorder_samples
    ).to_csv(
        OUTPUT_DIR / "interaction_spacing_reorder_controls.csv", index=False
    )

    selection = {
        "baseline_model": "physics_markov_rf",
        "candidate_models": [
            "physics_interaction_rf",
            "physics_spacing_rf",
            "physics_interaction_spacing_rf",
        ],
        "selection_rule": "grouped balanced_accuracy or roc_auc gain >= 0.02 with the other metric non-decreasing",
        "training_rows": int(len(training)),
        "training_label_counts": training["target"].value_counts().to_dict(),
        "seg_rows": int(len(seg)),
        "seg_is_external_only": True,
    }
    with (OUTPUT_DIR / "interaction_spacing_selection.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(selection, handle, ensure_ascii=False, indent=2)

    print(comparison[[
        "cv_scheme", "model", "accuracy", "balanced_accuracy",
        "f1", "roc_auc", "pr_auc", "brier",
    ]].to_string(index=False))
    print("\nSeg1-Seg6 frozen predictions:")
    print(seg_output[[
        "Name", "Label", "C_interaction", "C_spacing",
        "physics_markov_rf_probability",
        "physics_interaction_rf_probability",
        "physics_spacing_rf_probability",
        "physics_interaction_spacing_rf_probability",
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
