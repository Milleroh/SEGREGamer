"""Evaluate motif-blind physical-state grammars against current baselines."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, sequence_family_groups
from .physical_state_markov import (
    PhysicalStateMap,
    PhysicalStateMarkovContext,
    build_physical_state_map,
    fit_physical_state_markov,
)
from .physical_window_context import (
    PhysicalWindowContext,
    fit_physical_window_context,
)
from .physics import feature_matrix
from .pipeline import (
    OUTPUT_DIR,
    _crossfit_markov,
    _inner_splits,
    _outer_splits,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


MODEL_SPECS = (
    ("physics_rf", None, None),
    ("physics_nucleotide_markov_rf", "nucleotide", 2),
    ("physics_state3_order1_rf", 3, 1),
    ("physics_state3_order2_rf", 3, 2),
    ("physics_state6_order1_rf", 6, 1),
    ("physics_window_order1_rf", "window", 1),
    ("physics_window_order2_rf", "window", 2),
)


def _crossfit_physical_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    state_map: PhysicalStateMap,
    order: int,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    list[PhysicalStateMarkovContext],
]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    models: list[PhysicalStateMarkovContext] = []
    for train, validation in splits:
        model = fit_physical_state_markov(
            sequences[train],
            labels[train],
            state_map=state_map,
            order=order,
        )
        oof[validation] = model.score_many(sequences[validation])
        if external_sequences is not None:
            external_scores.append(model.score_many(external_sequences))
        models.append(model)
    external_mean = np.mean(external_scores, axis=0) if external_scores else None
    return oof, external_mean, models


def _crossfit_physical_window(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    order: int,
) -> tuple[np.ndarray, np.ndarray | None, list[PhysicalWindowContext]]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    models: list[PhysicalWindowContext] = []
    for train, validation in splits:
        model = fit_physical_window_context(
            sequences[train],
            labels[train],
            order=order,
        )
        oof[validation] = model.score_many(sequences[validation])
        if external_sequences is not None:
            external_scores.append(model.score_many(external_sequences))
        models.append(model)
    external_mean = np.mean(external_scores, axis=0) if external_scores else None
    return oof, external_mean, models


def evaluate(
    frame: pd.DataFrame,
    repeats: int,
    grouped: bool,
) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences) if grouped else None
    scheme = "family_grouped" if grouped else "repeated_stratified"
    state_maps = {
        n_states: build_physical_state_map(n_states)
        for n_states in (3, 6)
    }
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
            seed=80_000 + repeat * 100 + fold,
            groups=train_groups,
        )

        features: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
            "physics_rf": (
                train_physics,
                validation_physics,
                np.zeros(len(outer_validation), dtype=np.float64),
            )
        }
        nucleotide_oof, nucleotide_validation, _ = _crossfit_markov(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
        )
        features["physics_nucleotide_markov_rf"] = (
            np.column_stack([train_physics, nucleotide_oof]),
            np.column_stack([validation_physics, nucleotide_validation]),
            nucleotide_validation,
        )
        for model_name, n_states, order in MODEL_SPECS[2:]:
            if n_states == "window":
                window_oof, window_validation, _ = _crossfit_physical_window(
                    train_sequences,
                    train_labels,
                    inner,
                    validation_sequences,
                    order=int(order),
                )
                features[model_name] = (
                    np.column_stack([train_physics, window_oof]),
                    np.column_stack([validation_physics, window_validation]),
                    window_validation,
                )
                continue
            state_oof, state_validation, _ = _crossfit_physical_markov(
                train_sequences,
                train_labels,
                inner,
                validation_sequences,
                state_map=state_maps[int(n_states)],
                order=int(order),
            )
            features[model_name] = (
                np.column_stack([train_physics, state_oof]),
                np.column_stack([validation_physics, state_validation]),
                state_validation,
            )

        for model_name, _, _ in MODEL_SPECS:
            train_input, validation_input, context = features[model_name]
            model = make_rf().fit(train_input, train_labels)
            probabilities = model.predict_proba(validation_input)[:, 1]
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
                        "C_sequence": float(context[local_index]),
                    }
                )
    return pd.DataFrame(rows)


def comparison_table(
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
        for metric, (lower, upper) in intervals.items():
            row[f"{metric}_ci_low"] = lower
            row[f"{metric}_ci_high"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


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
            C_sequence=("C_sequence", "mean"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def frozen_seg_predictions(
    training: pd.DataFrame,
    seg: pd.DataFrame,
) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external = seg["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external)
    inner = _inner_splits(labels, seed=91_001)
    state_maps = {
        n_states: build_physical_state_map(n_states)
        for n_states in (3, 6)
    }
    inputs: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {
        "physics_rf": (
            physics,
            external_physics,
            np.zeros(len(external), dtype=np.float64),
        )
    }
    nucleotide_oof, nucleotide_external, _ = _crossfit_markov(
        sequences,
        labels,
        inner,
        external,
    )
    inputs["physics_nucleotide_markov_rf"] = (
        np.column_stack([physics, nucleotide_oof]),
        np.column_stack([external_physics, nucleotide_external]),
        nucleotide_external,
    )
    for model_name, n_states, order in MODEL_SPECS[2:]:
        if n_states == "window":
            window_oof, window_external, _ = _crossfit_physical_window(
                sequences,
                labels,
                inner,
                external,
                order=int(order),
            )
            inputs[model_name] = (
                np.column_stack([physics, window_oof]),
                np.column_stack([external_physics, window_external]),
                window_external,
            )
            continue
        state_oof, state_external, _ = _crossfit_physical_markov(
            sequences,
            labels,
            inner,
            external,
            state_map=state_maps[int(n_states)],
            order=int(order),
        )
        inputs[model_name] = (
            np.column_stack([physics, state_oof]),
            np.column_stack([external_physics, state_external]),
            state_external,
        )

    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    for model_name, _, _ in MODEL_SPECS:
        train_input, external_input, context = inputs[model_name]
        model = make_rf().fit(train_input, labels)
        probabilities = model.predict_proba(external_input)[:, 1]
        output[f"{model_name}_probability"] = probabilities
        output[f"{model_name}_phase"] = np.where(
            probabilities >= 0.5,
            "core-shell",
            "single-phase",
        )
        if model_name != "physics_rf":
            output[f"{model_name}_C"] = context
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    seg = load_seg_data()
    long = pd.concat(
        [
            evaluate(training, repeats=args.repeats, grouped=False),
            evaluate(training, repeats=args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    long.to_csv(
        OUTPUT_DIR / "physical_state_markov_cv_predictions_long.csv",
        index=False,
    )
    aggregated = aggregate_predictions(long)
    aggregated.to_csv(
        OUTPUT_DIR / "physical_state_markov_cv_predictions.csv",
        index=False,
    )
    comparison = comparison_table(aggregated, args.bootstrap)
    comparison.to_csv(
        OUTPUT_DIR / "physical_state_markov_model_comparison.csv",
        index=False,
    )
    frozen = frozen_seg_predictions(training, seg)
    frozen.to_csv(
        OUTPUT_DIR / "physical_state_markov_seg_predictions.csv",
        index=False,
    )

    for n_states in (3, 6):
        state_map = build_physical_state_map(n_states)
        pd.DataFrame(state_map.state_table()).to_csv(
            OUTPUT_DIR / f"physical_state_map_k{n_states}.csv",
            index=False,
        )
        for order in (1, 2):
            if n_states == 6 and order == 2:
                continue
            model = fit_physical_state_markov(
                training["Sequence"],
                training["target"].to_numpy(dtype=int),
                state_map=state_map,
                order=order,
            )
            pd.DataFrame(model.transition_table()).to_csv(
                OUTPUT_DIR
                / f"physical_state_transitions_k{n_states}_order{order}.csv",
                index=False,
            )

    print(comparison.to_string(index=False))
    print()
    print(frozen.to_string(index=False))


if __name__ == "__main__":
    main()
