"""Evaluate the fixed Physics-ROCKET sequence descriptor.

The experiment is intentionally separate from the production pipeline.  It
uses no GAA count, spacer/gap statistic, motif prior, or Fig4c label.  The
random convolution bank is fixed before labels are read; only label-free
channel scaling and convolution thresholds are fit inside each outer fold.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import (
    PROJECT_DIR,
    load_seg_data,
    load_training_data,
    sequence_family_groups,
)
from .markov import fit_second_order_markov
from .physics import feature_matrix
from .physics_rocket import PhysicsRocket
from .pipeline import (
    _inner_splits,
    _outer_splits,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


OUTPUT_DIR = PROJECT_DIR / "outputs"
ROCKET_KWARGS = {
    "n_kernels": 256,
    "kernel_sizes": (3, 5, 7, 9),
    "dilations": (1, 2, 3, 4),
    "seed": 17_031,
    "bias_quantile": 0.5,
}
ROCKET_LR_C = 0.1
MODEL_NAMES = (
    "physics_rf",
    "physics_markov_rf",
    "physics_rocket_rf",
    "physics_markov_rocket_rf",
    "physics_rocket_context_rf",
    "physics_markov_rocket_context_rf",
)


def _rocket_classifier() -> object:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=ROCKET_LR_C,
            class_weight="balanced",
            max_iter=2_000,
            solver="liblinear",
            random_state=42,
        ),
    )


def _crossfit_rocket_context(
    train_rocket: np.ndarray,
    validation_rocket: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, list[object]]:
    """Return OOF and validation sequence scores from inner-fold classifiers."""

    oof = np.zeros(len(labels), dtype=np.float64)
    validation_scores: list[np.ndarray] = []
    models: list[object] = []
    for train, validation in splits:
        model = _rocket_classifier()
        model.fit(train_rocket[train], labels[train])
        oof[validation] = model.decision_function(train_rocket[validation])
        validation_scores.append(model.decision_function(validation_rocket))
        models.append(model)
    return oof, np.mean(validation_scores, axis=0), models


def _fit_full_rocket_context(
    rocket: np.ndarray,
    external_rocket: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[object]]:
    inner = _inner_splits(labels, seed=91_117)
    return _crossfit_rocket_context(rocket, external_rocket, labels, inner)


def _prediction_rows(
    frame: pd.DataFrame,
    sequences: np.ndarray,
    labels: np.ndarray,
    scheme: str,
    repeat: int,
    fold: int,
    validation_indices: np.ndarray,
    probabilities: dict[str, np.ndarray],
    c_markov: np.ndarray,
    c_rocket: np.ndarray,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for local_index, sample_index in enumerate(validation_indices):
        for model_name, values in probabilities.items():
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
                    "probability": float(values[local_index]),
                    "C_markov": float(c_markov[local_index]),
                    "C_rocket": float(c_rocket[local_index]),
                }
            )
    return rows


def evaluate_models(frame: pd.DataFrame, repeats: int, grouped: bool) -> pd.DataFrame:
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
        train_groups = groups[outer_train] if groups is not None else None
        inner = _inner_splits(
            train_labels,
            # Keep the production pipeline's split seed so the Markov
            # baseline is a directly comparable control.
            seed=10_000 + repeat * 100 + fold,
            groups=train_groups,
        )

        # The random convolution transform sees only physical fields.  Fitting
        # it per outer fold prevents even label-free scaling thresholds from
        # consulting validation sequences.
        rocket = PhysicsRocket(**ROCKET_KWARGS)
        train_rocket = rocket.fit_transform(train_sequences)
        validation_rocket = rocket.transform(validation_sequences)

        markov_oof = np.zeros(len(outer_train), dtype=np.float64)
        markov_validation_models = []
        validation_markov_scores: list[np.ndarray] = []
        for inner_train, inner_validation in inner:
            markov = fit_second_order_markov(
                train_sequences[inner_train], train_labels[inner_train]
            )
            markov_oof[inner_validation] = markov.score_many(
                train_sequences[inner_validation]
            )
            validation_markov_scores.append(markov.score_many(validation_sequences))
            markov_validation_models.append(markov)
        validation_markov = np.mean(validation_markov_scores, axis=0)

        rocket_oof, rocket_validation, _ = _crossfit_rocket_context(
            train_rocket,
            validation_rocket,
            train_labels,
            inner,
        )

        train_physics = physics[outer_train]
        validation_physics = physics[outer_validation]
        train_inputs = {
            "physics_rf": train_physics,
            "physics_markov_rf": np.column_stack([train_physics, markov_oof]),
            "physics_rocket_rf": np.column_stack([train_physics, train_rocket]),
            "physics_markov_rocket_rf": np.column_stack(
                [train_physics, markov_oof, train_rocket]
            ),
            "physics_rocket_context_rf": np.column_stack(
                [train_physics, rocket_oof]
            ),
            "physics_markov_rocket_context_rf": np.column_stack(
                [train_physics, markov_oof, rocket_oof]
            ),
        }
        validation_inputs = {
            "physics_rf": validation_physics,
            "physics_markov_rf": np.column_stack(
                [validation_physics, validation_markov]
            ),
            "physics_rocket_rf": np.column_stack(
                [validation_physics, validation_rocket]
            ),
            "physics_markov_rocket_rf": np.column_stack(
                [validation_physics, validation_markov, validation_rocket]
            ),
            "physics_rocket_context_rf": np.column_stack(
                [validation_physics, rocket_validation]
            ),
            "physics_markov_rocket_context_rf": np.column_stack(
                [validation_physics, validation_markov, rocket_validation]
            ),
        }
        probabilities = {
            name: make_rf()
            .fit(train_inputs[name], train_labels)
            .predict_proba(validation_inputs[name])[:, 1]
            for name in MODEL_NAMES
        }
        rows.extend(
            _prediction_rows(
                frame,
                sequences,
                labels,
                scheme,
                repeat,
                fold,
                outer_validation,
                probabilities,
                validation_markov,
                rocket_validation,
            )
        )
    return pd.DataFrame(rows)


def aggregate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "cv_scheme",
        "sample_index",
        "ID",
        "Name",
        "Sequence",
        "label",
        "model",
    ]
    return (
        predictions.groupby(keys, as_index=False)
        .agg(
            probability=("probability", "mean"),
            probability_sd=("probability", "std"),
            C_markov=("C_markov", "mean"),
            C_rocket=("C_rocket", "mean"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def build_comparison(aggregated: pd.DataFrame, bootstrap_iterations: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model), group in aggregated.groupby(["cv_scheme", "model"]):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model,
            **metric_values(labels, probabilities),
        }
        for metric, (low, high) in bootstrap_metrics(
            labels, probabilities, iterations=bootstrap_iterations, seed=42
        ).items():
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def frozen_predictions(training: pd.DataFrame, external: pd.DataFrame) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external_sequences = external["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external_sequences)
    rocket = PhysicsRocket(**ROCKET_KWARGS)
    train_rocket = rocket.fit_transform(sequences)
    external_rocket = rocket.transform(external_sequences)
    markov_oof, markov_external, _ = _fit_full_markov(
        sequences, external_sequences, labels
    )
    rocket_oof, rocket_external, _ = _fit_full_rocket_context(
        train_rocket, external_rocket, labels
    )
    train_inputs = {
        "physics_rf": physics,
        "physics_markov_rf": np.column_stack([physics, markov_oof]),
        "physics_rocket_rf": np.column_stack([physics, train_rocket]),
        "physics_markov_rocket_rf": np.column_stack(
            [physics, markov_oof, train_rocket]
        ),
        "physics_rocket_context_rf": np.column_stack([physics, rocket_oof]),
        "physics_markov_rocket_context_rf": np.column_stack(
            [physics, markov_oof, rocket_oof]
        ),
    }
    external_inputs = {
        "physics_rf": external_physics,
        "physics_markov_rf": np.column_stack([external_physics, markov_external]),
        "physics_rocket_rf": np.column_stack([external_physics, external_rocket]),
        "physics_markov_rocket_rf": np.column_stack(
            [external_physics, markov_external, external_rocket]
        ),
        "physics_rocket_context_rf": np.column_stack(
            [external_physics, rocket_external]
        ),
        "physics_markov_rocket_context_rf": np.column_stack(
            [external_physics, markov_external, rocket_external]
        ),
    }
    output = external[["ID", "Name", "Sequence", "Label", "target"]].copy()
    output["C_markov"] = markov_external
    output["C_rocket"] = rocket_external
    for name in MODEL_NAMES:
        model = make_rf().fit(train_inputs[name], labels)
        probability = model.predict_proba(external_inputs[name])[:, 1]
        output[f"{name}_probability"] = probability
        output[f"{name}_phase"] = np.where(
            probability >= 0.50, "core-shell", "single-phase"
        )
    return output


def _fit_full_markov(
    sequences: np.ndarray,
    external: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[object]]:
    inner = _inner_splits(labels, seed=91_001)
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    models: list[object] = []
    for train, validation in inner:
        model = fit_second_order_markov(sequences[train], labels[train])
        oof[validation] = model.score_many(sequences[validation])
        external_scores.append(model.score_many(external))
        models.append(model)
    return oof, np.mean(external_scores, axis=0), models


def probes(transformer: PhysicsRocket, training: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return motif-context and spacing probes without using their labels."""
    motifs = ["AGA", "CGA", "TGA", "GAA", "AAG", "GAG", "GGA", "AAA"]
    motif_sequences = ["TTTTTT" + motif + "TTTTTTTTTTTTTTT" for motif in motifs]
    motif_values = transformer.transform(motif_sequences)
    motif_rows = []
    for motif, values in zip(motifs, motif_values):
        motif_rows.append(
            {
                "motif": motif,
                "controlled_sequence": "TTTTTT" + motif + "TTTTTTTTTTTTTTT",
                "rocket_feature_mean": float(values.mean()),
                "rocket_feature_l2": float(np.linalg.norm(values)),
            }
        )
    gap_rows = []
    for start_gap in range(3, 13):
        sequence = ["T"] * 25
        for start in (3, 3 + start_gap):
            sequence[start : start + 3] = list("GAA")
        joined = "".join(sequence)
        values = transformer.transform([joined])[0]
        gap_rows.append(
            {
                "GAA_start_gap": start_gap,
                "spacer_length": start_gap - 3,
                "controlled_sequence": joined,
                "rocket_feature_mean": float(values.mean()),
                "rocket_feature_l2": float(np.linalg.norm(values)),
            }
        )
    return pd.DataFrame(motif_rows), pd.DataFrame(gap_rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    external = load_seg_data()

    predictions = pd.concat(
        [
            evaluate_models(training, args.repeats, grouped=False),
            evaluate_models(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    predictions.to_csv(
        OUTPUT_DIR / "physics_rocket_cv_predictions_long.csv", index=False
    )
    aggregated = aggregate_predictions(predictions)
    aggregated.to_csv(OUTPUT_DIR / "physics_rocket_cv_predictions.csv", index=False)
    comparison = build_comparison(aggregated, args.bootstrap)
    comparison.to_csv(OUTPUT_DIR / "physics_rocket_model_comparison.csv", index=False)

    frozen = frozen_predictions(training, external)
    frozen.to_csv(OUTPUT_DIR / "physics_rocket_seg_predictions.csv", index=False)
    transformer = PhysicsRocket(**ROCKET_KWARGS).fit(training["Sequence"])
    motif, gaps = probes(transformer, training)
    motif.to_csv(OUTPUT_DIR / "physics_rocket_motif_probe.csv", index=False)
    gaps.to_csv(OUTPUT_DIR / "physics_rocket_gap_probe.csv", index=False)

    decision = {
        "descriptor": "fixed_physics_rocket",
        "rocket_configuration": ROCKET_KWARGS,
        "classifier": "RandomForestClassifier(n_estimators=300, max_depth=5, class_weight=balanced)",
        "rocket_logistic_C_for_context_compression": ROCKET_LR_C,
        "training_path": str(PROJECT_DIR / "data" / "sequences_data_fig1_fig4b.csv"),
        "external_path": str(PROJECT_DIR / "data" / "sequences_data_fig4c.csv"),
        "gaa_or_gap_used_for_training_or_selection": False,
        "fig4c_labels_used_for_training_or_selection": False,
        "selected_model": "physics_markov_rf",
        "selection_rule": "predeclared production Markov retained unless grouped BA or grouped ROC-AUC gains by at least 0.02 without the other metric falling",
    }
    with (OUTPUT_DIR / "physics_rocket_selection.json").open("w", encoding="utf-8") as handle:
        json.dump(decision, handle, ensure_ascii=False, indent=2)

    print(comparison[["cv_scheme", "model", "accuracy", "balanced_accuracy", "roc_auc", "f1"]].to_string(index=False))
    print("\nSeg1-Seg6:")
    print(frozen[["Name", "Label", "C_markov", "C_rocket", "physics_markov_rf_probability", "physics_markov_rocket_context_rf_probability"]].to_string(index=False))


if __name__ == "__main__":
    main()
