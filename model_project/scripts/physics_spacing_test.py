"""Evaluate a physical local-sticker and contour-spacing context encoder."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, sequence_family_groups
from .neural import (
    PhysicsSpacingContext,
    TrainingConfig,
    spacing_context_scores,
    train_physics_spacing_context,
)
from .physics import feature_matrix, normalize_sequence
from .pipeline import (
    OUTPUT_DIR,
    _crossfit_markov,
    _inner_splits,
    _outer_splits,
    _physics_oof,
    aggregate_oof,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


MODEL_NAMES = (
    "physics_markov_rf",
    "physics_spacing_context_rf",
    "physics_markov_spacing_rf",
)


def _crossfit_spacing_context(
    sequences: np.ndarray,
    labels: np.ndarray,
    physics: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    seed: int,
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray | None, list[PhysicsSpacingContext]]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    models: list[PhysicsSpacingContext] = []
    for fold, (train, validation) in enumerate(splits):
        sub_splits = _inner_splits(
            labels[train],
            seed=seed + 1_000 + fold,
        )
        train_physics_oof = _physics_oof(
            physics[train],
            labels[train],
            sub_splits,
        )
        model = train_physics_spacing_context(
            sequences[train],
            labels[train],
            train_physics_oof,
            seed=seed + fold,
            config=config,
        )
        oof[validation] = spacing_context_scores(model, sequences[validation])
        if external_sequences is not None:
            external_scores.append(
                spacing_context_scores(model, external_sequences)
            )
        models.append(model)
    external_mean = (
        np.mean(external_scores, axis=0) if external_scores else None
    )
    return oof, external_mean, models


def _inputs(
    physics: np.ndarray,
    markov: np.ndarray,
    spacing: np.ndarray,
) -> dict[str, np.ndarray]:
    return {
        "physics_markov_rf": np.column_stack([physics, markov]),
        "physics_spacing_context_rf": np.column_stack([physics, spacing]),
        "physics_markov_spacing_rf": np.column_stack(
            [physics, markov, spacing]
        ),
    }


def evaluate_models(
    frame: pd.DataFrame,
    repeats: int,
    grouped: bool,
    config: TrainingConfig,
) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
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
        train_groups = groups[outer_train] if groups is not None else None
        inner = _inner_splits(
            train_labels,
            seed=10_000 + repeat * 100 + fold,
            groups=train_groups,
        )
        markov_oof, validation_markov, _ = _crossfit_markov(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
        )
        spacing_oof, validation_spacing, _ = _crossfit_spacing_context(
            train_sequences,
            train_labels,
            train_physics,
            inner,
            validation_sequences,
            seed=60_000 + repeat * 100 + fold * 10,
            config=config,
        )
        train_inputs = _inputs(train_physics, markov_oof, spacing_oof)
        validation_inputs = _inputs(
            validation_physics, validation_markov, validation_spacing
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
                        "C_ctx": float(validation_spacing[local_index]),
                        "C_markov": float(validation_markov[local_index]),
                    }
                )
    return pd.DataFrame(rows)


def build_comparison(
    aggregated: pd.DataFrame,
    bootstrap_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in aggregated.groupby(["cv_scheme", "model"]):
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


def select_model(comparison: pd.DataFrame) -> dict[str, object]:
    grouped = comparison.loc[
        comparison["cv_scheme"] == "family_grouped"
    ].set_index("model")
    baseline = grouped.loc["physics_markov_rf"]
    diagnostics = []
    for model_name in (
        "physics_spacing_context_rf",
        "physics_markov_spacing_rf",
    ):
        candidate = grouped.loc[model_name]
        ba_gain = float(
            candidate["balanced_accuracy"] - baseline["balanced_accuracy"]
        )
        auc_gain = float(candidate["roc_auc"] - baseline["roc_auc"])
        passes = (ba_gain >= 0.02 and auc_gain >= 0.0) or (
            auc_gain >= 0.02 and ba_gain >= 0.0
        )
        diagnostics.append(
            {
                "model": model_name,
                "grouped_balanced_accuracy_gain": ba_gain,
                "grouped_roc_auc_gain": auc_gain,
                "passes_predeclared_rule": bool(passes),
            }
        )
    passing = [item for item in diagnostics if item["passes_predeclared_rule"]]
    selected = (
        max(
            passing,
            key=lambda item: (
                item["grouped_balanced_accuracy_gain"]
                + item["grouped_roc_auc_gain"]
            ),
        )["model"]
        if passing
        else "physics_markov_rf"
    )
    return {
        "selection_basis": "family_grouped_cv",
        "baseline_model": "physics_markov_rf",
        "selected_model": selected,
        "candidate_diagnostics": diagnostics,
        "seg1_seg6_labels_used_for_selection": False,
    }


def fit_frozen_experiment(
    training: pd.DataFrame,
    external_sequences: np.ndarray,
    config: TrainingConfig,
) -> dict[str, object]:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external_sequences)
    inner = _inner_splits(labels, seed=70_001)
    markov_oof, external_markov, markov_models = _crossfit_markov(
        sequences,
        labels,
        inner,
        external_sequences,
    )
    spacing_oof, external_spacing, spacing_models = _crossfit_spacing_context(
        sequences,
        labels,
        physics,
        inner,
        external_sequences,
        seed=71_001,
        config=config,
    )
    train_inputs = _inputs(physics, markov_oof, spacing_oof)
    external_inputs = _inputs(
        external_physics, external_markov, external_spacing
    )
    models = {
        name: make_rf().fit(train_inputs[name], labels) for name in MODEL_NAMES
    }
    probabilities = {
        name: models[name].predict_proba(external_inputs[name])[:, 1]
        for name in MODEL_NAMES
    }
    return {
        "probabilities": probabilities,
        "markov": external_markov,
        "spacing": external_spacing,
        "markov_models": markov_models,
        "spacing_models": spacing_models,
    }


def _average_spacing_score(
    models: list[PhysicsSpacingContext],
    sequences: list[str],
) -> np.ndarray:
    normalized = np.asarray([normalize_sequence(sequence) for sequence in sequences])
    return np.mean(
        [spacing_context_scores(model, normalized) for model in models],
        axis=0,
    )


def motif_probe(models: list[PhysicsSpacingContext]) -> pd.DataFrame:
    motifs = ["GAA", "AGA", "AAG", "CGA", "TGA", "GAG", "GGA", "AAA"]
    sequences = ["TTTTTT" + motif + "TTTTTTTTTTTTTTT" for motif in motifs]
    scores = _average_spacing_score(models, sequences)
    return pd.DataFrame(
        {
            "motif": motifs,
            "controlled_sequence": sequences,
            "C_spacing": scores,
        }
    ).sort_values("C_spacing", ascending=False)


def spacing_probe(models: list[PhysicsSpacingContext]) -> pd.DataFrame:
    rows = []
    length = 25
    first_start = 3
    for start_gap in range(3, 13):
        sequence = ["T"] * length
        for start in (first_start, first_start + start_gap):
            sequence[start : start + 3] = list("GAA")
        joined = "".join(sequence)
        rows.append(
            {
                "GAA_start_gap": start_gap,
                "spacer_length": start_gap - 3,
                "controlled_sequence": joined,
            }
        )
    output = pd.DataFrame(rows)
    output["C_spacing"] = _average_spacing_score(
        models, output["controlled_sequence"].tolist()
    )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        max_epochs=args.max_epochs,
        patience=args.patience,
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    seg = load_seg_data()

    predictions = pd.concat(
        [
            evaluate_models(training, args.repeats, grouped=False, config=config),
            evaluate_models(training, args.repeats, grouped=True, config=config),
        ],
        ignore_index=True,
    )
    predictions.to_csv(
        OUTPUT_DIR / "physics_spacing_cv_predictions_long.csv", index=False
    )
    aggregated = aggregate_oof(predictions)
    aggregated.to_csv(
        OUTPUT_DIR / "physics_spacing_cv_predictions.csv", index=False
    )
    comparison = build_comparison(aggregated, args.bootstrap)
    comparison.to_csv(
        OUTPUT_DIR / "physics_spacing_model_comparison.csv", index=False
    )
    decision = select_model(comparison)
    with (OUTPUT_DIR / "physics_spacing_selection.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(decision, handle, ensure_ascii=False, indent=2)

    frozen = fit_frozen_experiment(
        training, seg["Sequence"].to_numpy(), config
    )
    seg_output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    seg_output["C_markov"] = frozen["markov"]
    seg_output["C_spacing"] = frozen["spacing"]
    for model_name, probabilities in frozen["probabilities"].items():
        seg_output[f"{model_name}_probability"] = probabilities
        seg_output[f"{model_name}_phase"] = np.where(
            probabilities >= 0.50, "core-shell", "single-phase"
        )
    seg_output.to_csv(
        OUTPUT_DIR / "physics_spacing_seg_predictions.csv", index=False
    )
    motif_probe(frozen["spacing_models"]).to_csv(
        OUTPUT_DIR / "physics_spacing_motif_probe.csv", index=False
    )
    spacing_probe(frozen["spacing_models"]).to_csv(
        OUTPUT_DIR / "physics_spacing_gap_probe.csv", index=False
    )

    print(
        comparison[
            [
                "cv_scheme",
                "model",
                "accuracy",
                "balanced_accuracy",
                "roc_auc",
                "f1",
            ]
        ].to_string(index=False)
    )
    print()
    print("Selected model:", decision["selected_model"])
    print(
        seg_output[
            [
                "Name",
                "Label",
                "C_spacing",
                "physics_markov_rf_probability",
                "physics_spacing_context_rf_probability",
                "physics_markov_spacing_rf_probability",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
