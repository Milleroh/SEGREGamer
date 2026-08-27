"""Leakage-safe sensitivity test of a two-drive mechanistic gate.

This experiment is intentionally separate from production-model selection.
Seg1-Seg6 are scored only after all feature definitions and CV comparisons are
fixed. Their labels never enter model fitting or hyperparameter selection.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
)

from .data import load_seg_data, load_training_data, sequence_family_groups
from .markov import fit_second_order_markov
from .mechanistic_gate import GATE_NAMES, gate_features_from_physics
from .physics import PHYSICS_NAMES, feature_matrix
from .pipeline import OUTPUT_DIR


MODEL_FEATURES = {
    "physics_rf": (*PHYSICS_NAMES,),
    "mechanistic_gate_rf": (*GATE_NAMES, "stack_mean"),
    "physics_plus_gate_rf": (*PHYSICS_NAMES, *GATE_NAMES),
    "physics_markov_rf": (*PHYSICS_NAMES, "C_markov"),
    "physics_markov_gate_rf": (*PHYSICS_NAMES, "C_markov", *GATE_NAMES),
}


def make_rf(seed: int = 42) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _outer_splits(labels: np.ndarray, repeats: int, groups: np.ndarray | None):
    if groups is None:
        splitter = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=repeats, random_state=42
        )
        for split_index, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels)
        ):
            yield split_index // 5, split_index % 5, train, validation
        return
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        for fold, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            yield repeat, fold, train, validation


def _inner_splits(labels: np.ndarray, seed: int, groups: np.ndarray | None):
    if groups is None:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def _crossfit_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores = []
    for train, validation in splits:
        model = fit_second_order_markov(sequences[train], labels[train], alpha=1.0)
        oof[validation] = model.score_many(sequences[validation])
        external_scores.append(model.score_many(external))
    return oof, np.mean(external_scores, axis=0)


def _feature_sets(
    physics: np.ndarray,
    markov: np.ndarray,
) -> dict[str, np.ndarray]:
    gate = gate_features_from_physics(physics)
    return {
        "physics_rf": physics,
        "mechanistic_gate_rf": np.column_stack([gate, physics[:, 2]]),
        "physics_plus_gate_rf": np.column_stack([physics, gate]),
        "physics_markov_rf": np.column_stack([physics, markov]),
        "physics_markov_gate_rf": np.column_stack([physics, markov, gate]),
    }


def evaluate_scheme(frame: pd.DataFrame, repeats: int, grouped: bool) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences) if grouped else None
    scheme = "family_grouped" if grouped else "repeated_stratified"
    rows: list[dict[str, object]] = []

    for repeat, fold, train, validation in _outer_splits(labels, repeats, groups):
        train_groups = groups[train] if groups is not None else None
        inner = _inner_splits(
            labels[train], seed=10_000 + repeat * 100 + fold, groups=train_groups
        )
        markov_oof, validation_markov = _crossfit_markov(
            sequences[train], labels[train], inner, sequences[validation]
        )
        train_sets = _feature_sets(physics[train], markov_oof)
        validation_sets = _feature_sets(physics[validation], validation_markov)
        for model_name in MODEL_FEATURES:
            model = make_rf().fit(train_sets[model_name], labels[train])
            probabilities = model.predict_proba(validation_sets[model_name])[:, 1]
            for local_index, sample_index in enumerate(validation):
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
                    }
                )
    return pd.DataFrame(rows)


def aggregate_oof(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["cv_scheme", "sample_index", "ID", "Name", "Sequence", "label", "model"]
    return (
        predictions.groupby(keys, as_index=False)
        .agg(
            probability=("probability", "mean"),
            probability_sd=("probability", "std"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def comparison_table(
    aggregated: pd.DataFrame, bootstrap_iterations: int
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for (scheme, model_name), group in aggregated.groupby(["cv_scheme", "model"]):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        metrics = metric_values(labels, probabilities)
        bootstrap: dict[str, list[float]] = defaultdict(list)
        for _ in range(bootstrap_iterations):
            indices = rng.integers(0, len(labels), len(labels))
            if len(np.unique(labels[indices])) < 2:
                continue
            values = metric_values(labels[indices], probabilities[indices])
            for name in (
                "accuracy",
                "balanced_accuracy",
                "f1",
                "roc_auc",
                "pr_auc",
                "brier",
            ):
                bootstrap[name].append(values[name])
        row = {"cv_scheme": scheme, "model": model_name, **metrics}
        for name, values in bootstrap.items():
            row[f"{name}_ci_low"] = float(np.percentile(values, 2.5))
            row[f"{name}_ci_high"] = float(np.percentile(values, 97.5))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def frozen_seg_predictions(training: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    train_sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    seg_sequences = seg["Sequence"].to_numpy()
    train_physics = feature_matrix(train_sequences)
    seg_physics = feature_matrix(seg_sequences)
    splits = _inner_splits(labels, seed=91_001, groups=None)
    markov_oof, _ = _crossfit_markov(
        train_sequences, labels, splits, seg_sequences
    )
    full_markov = fit_second_order_markov(train_sequences, labels, alpha=1.0)
    seg_markov = full_markov.score_many(seg_sequences)
    train_sets = _feature_sets(train_physics, markov_oof)
    seg_sets = _feature_sets(seg_physics, seg_markov)
    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    gate = gate_features_from_physics(seg_physics)
    output["delta_eps"] = seg_physics[:, 0]
    output["delta_stack"] = seg_physics[:, 1]
    output["stack_mean"] = seg_physics[:, 2]
    output["harmonic_drive"] = gate[:, 0]
    output["drive_balance"] = gate[:, 1]
    output["C_markov"] = seg_markov

    for model_name in MODEL_FEATURES:
        model = make_rf().fit(train_sets[model_name], labels)
        probability = model.predict_proba(seg_sets[model_name])[:, 1]
        fold_probabilities = []
        for fold, (train, _) in enumerate(splits):
            fold_markov = fit_second_order_markov(
                train_sequences[train], labels[train], alpha=1.0
            ).score_many(seg_sequences)
            fold_sets = _feature_sets(seg_physics, fold_markov)
            fold_model = make_rf(seed=42 + fold).fit(
                train_sets[model_name][train], labels[train]
            )
            fold_probabilities.append(
                fold_model.predict_proba(fold_sets[model_name])[:, 1]
            )
        output[f"{model_name}_probability"] = probability
        output[f"{model_name}_uncertainty"] = np.std(fold_probabilities, axis=0)
        output[f"{model_name}_phase"] = np.where(
            probability >= 0.50, "core-shell", "single-phase"
        )
        output[f"{model_name}_correct"] = (
            (probability >= 0.50).astype(int) == output["target"].to_numpy()
        )
    return output


def seg6_counterfactual(
    training: pd.DataFrame,
    seg_predictions: pd.DataFrame,
    points: int = 201,
) -> pd.DataFrame:
    """Scan Seg6 across one frozen feature axis at a time.

    The RF and Markov model are fitted exactly as in the production bundle:
    training rows use cross-fitted ``C_markov`` while the external sequence is
    scored by a Markov model fitted on all 86 training sequences. Seg labels do
    not enter either fit. The observed Seg6 label is retained only as metadata.
    """
    train_sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    train_physics = feature_matrix(train_sequences)
    splits = _inner_splits(labels, seed=91_001, groups=None)
    markov_oof, _ = _crossfit_markov(
        train_sequences, labels, splits, np.asarray(["A"])
    )
    model = make_rf().fit(np.column_stack([train_physics, markov_oof]), labels)

    seg6 = seg_predictions.loc[seg_predictions["Name"] == "Seg6"].iloc[0]
    observed = np.asarray(
        [
            float(seg6["delta_eps"]),
            float(seg6["delta_stack"]),
            float(seg6["stack_mean"]),
            float(seg6["C_markov"]),
        ],
        dtype=np.float64,
    )
    ranges = {
        "delta_stack": (train_physics[:, 1], 1),
        "C_markov": (markov_oof, 3),
    }
    rows: list[dict[str, object]] = []
    for feature, (training_values, column) in ranges.items():
        q25, q75 = np.quantile(training_values, [0.25, 0.75])
        half_width = max(1.5 * float(q75 - q25), 1e-6)
        lower = max(float(training_values.min()), observed[column] - half_width)
        upper = min(float(training_values.max()), observed[column] + half_width)
        values = np.unique(
            np.append(np.linspace(lower, upper, points), observed[column])
        )
        matrix = np.repeat(observed.reshape(1, -1), len(values), axis=0)
        matrix[:, column] = values
        probabilities = model.predict_proba(matrix)[:, 1]
        for value, probability in zip(values, probabilities):
            rows.append(
                {
                    "sequence_name": "Seg6",
                    "scan_feature": feature,
                    "scan_value": float(value),
                    "scan_delta_from_observed": float(value - observed[column]),
                    "probability": float(probability),
                    "predicted_phase": (
                        "core-shell" if probability >= 0.50 else "single-phase"
                    ),
                    "observed_delta_eps": observed[0],
                    "observed_delta_stack": observed[1],
                    "observed_stack_mean": observed[2],
                    "observed_C_markov": observed[3],
                    "other_features_held_at_observed_seg6": True,
                    "seg_label_used_for_fit_or_scan": False,
                }
            )
    return pd.DataFrame(rows)


def seg6_counterfactual_surface(
    training: pd.DataFrame,
    seg_predictions: pd.DataFrame,
    points: int = 61,
) -> pd.DataFrame:
    """Return a local ``delta_stack`` by ``C_markov`` probability surface."""
    train_sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    train_physics = feature_matrix(train_sequences)
    splits = _inner_splits(labels, seed=91_001, groups=None)
    markov_oof, _ = _crossfit_markov(
        train_sequences, labels, splits, np.asarray(["A"])
    )
    model = make_rf().fit(np.column_stack([train_physics, markov_oof]), labels)
    seg6 = seg_predictions.loc[seg_predictions["Name"] == "Seg6"].iloc[0]
    observed = np.asarray(
        [
            float(seg6["delta_eps"]),
            float(seg6["delta_stack"]),
            float(seg6["stack_mean"]),
            float(seg6["C_markov"]),
        ]
    )

    def axis(training_values: np.ndarray, center: float) -> np.ndarray:
        q25, q75 = np.quantile(training_values, [0.25, 0.75])
        half_width = max(1.5 * float(q75 - q25), 1e-6)
        lower = max(float(training_values.min()), center - half_width)
        upper = min(float(training_values.max()), center + half_width)
        return np.unique(np.append(np.linspace(lower, upper, points), center))

    stack_axis = axis(train_physics[:, 1], observed[1])
    markov_axis = axis(markov_oof, observed[3])
    stack_grid, markov_grid = np.meshgrid(stack_axis, markov_axis, indexing="ij")
    matrix = np.column_stack(
        [
            np.full(stack_grid.size, observed[0]),
            stack_grid.ravel(),
            np.full(stack_grid.size, observed[2]),
            markov_grid.ravel(),
        ]
    )
    probabilities = model.predict_proba(matrix)[:, 1]
    return pd.DataFrame(
        {
            "sequence_name": "Seg6",
            "delta_stack": stack_grid.ravel(),
            "C_markov": markov_grid.ravel(),
            "probability": probabilities,
            "predicted_phase": np.where(
                probabilities >= 0.50, "core-shell", "single-phase"
            ),
            "delta_eps_held": observed[0],
            "stack_mean_held": observed[2],
            "observed_delta_stack": observed[1],
            "observed_C_markov": observed[3],
            "seg_label_used_for_fit_or_scan": False,
        }
    )


def _gaa_diagnostic(sequence: str) -> tuple[str, str]:
    starts = [
        index + 1
        for index in range(len(sequence) - 2)
        if sequence[index : index + 3] == "GAA"
    ]
    gaps = [right - left for left, right in zip(starts, starts[1:])]
    return ";".join(map(str, starts)), ";".join(map(str, gaps))


def seg4_seg6_pair(seg_predictions: pd.DataFrame) -> pd.DataFrame:
    output = seg_predictions.loc[
        seg_predictions["Name"].isin(["Seg4", "Seg6"])
    ].copy()
    diagnostics = output["Sequence"].map(_gaa_diagnostic)
    output["GAA_positions_1based_posthoc"] = [item[0] for item in diagnostics]
    output["GAA_start_gaps_posthoc"] = [item[1] for item in diagnostics]
    output["GAA_or_gap_used_for_training"] = False
    output["Fig4c_label_used_for_model_selection"] = False
    return output


def selection_audit(comparison: pd.DataFrame) -> dict[str, object]:
    indexed = comparison.set_index(["cv_scheme", "model"])
    baseline = indexed.loc[("family_grouped", "physics_markov_rf")]
    candidate = indexed.loc[("family_grouped", "mechanistic_gate_rf")]
    repeated_baseline = indexed.loc[("repeated_stratified", "physics_markov_rf")]
    repeated_candidate = indexed.loc[("repeated_stratified", "mechanistic_gate_rf")]
    grouped_ba_gain = float(
        candidate["balanced_accuracy"] - baseline["balanced_accuracy"]
    )
    grouped_auc_gain = float(candidate["roc_auc"] - baseline["roc_auc"])
    repeated_ba_gain = float(
        repeated_candidate["balanced_accuracy"]
        - repeated_baseline["balanced_accuracy"]
    )
    repeated_auc_gain = float(
        repeated_candidate["roc_auc"] - repeated_baseline["roc_auc"]
    )
    adopted = bool(
        grouped_ba_gain >= 0.02
        and grouped_auc_gain >= 0.02
        and repeated_ba_gain >= 0.0
        and repeated_auc_gain >= 0.0
    )
    return {
        "candidate_model": "mechanistic_gate_rf",
        "reference_model": "physics_markov_rf",
        "adopted_as_production": adopted,
        "selected_model": "mechanistic_gate_rf" if adopted else "physics_markov_rf",
        "selection_uses_fig4c_labels": False,
        "grouped_balanced_accuracy_gain": grouped_ba_gain,
        "grouped_roc_auc_gain": grouped_auc_gain,
        "repeated_balanced_accuracy_gain": repeated_ba_gain,
        "repeated_roc_auc_gain": repeated_auc_gain,
        "interpretation": (
            "predeclared CV criteria satisfied"
            if adopted
            else "mechanism sensitivity analysis only"
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    training = load_training_data()
    seg = load_seg_data()
    predictions = pd.concat(
        [
            evaluate_scheme(training, args.repeats, grouped=False),
            evaluate_scheme(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    aggregated = aggregate_oof(predictions)
    comparison = comparison_table(aggregated, args.bootstrap)
    seg_predictions = frozen_seg_predictions(training, seg)
    pair = seg4_seg6_pair(seg_predictions)
    counterfactual = seg6_counterfactual(training, seg_predictions)
    counterfactual_surface = seg6_counterfactual_surface(training, seg_predictions)
    audit = selection_audit(comparison)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        OUTPUT_DIR / "mechanistic_gate_cv_predictions_long.csv", index=False
    )
    aggregated.to_csv(OUTPUT_DIR / "mechanistic_gate_cv_predictions.csv", index=False)
    comparison.to_csv(
        OUTPUT_DIR / "mechanistic_gate_model_comparison.csv", index=False
    )
    seg_predictions.to_csv(
        OUTPUT_DIR / "mechanistic_gate_seg_predictions.csv", index=False
    )
    pair.to_csv(OUTPUT_DIR / "seg4_seg6_mechanism_pair.csv", index=False)
    counterfactual.to_csv(OUTPUT_DIR / "seg6_counterfactual.csv", index=False)
    counterfactual_surface.to_csv(
        OUTPUT_DIR / "seg6_counterfactual_surface.csv", index=False
    )
    with (OUTPUT_DIR / "mechanistic_gate_selection.json").open("w") as handle:
        json.dump(audit, handle, indent=2)

    print(comparison.to_string(index=False))
    print("\nSelection audit:")
    print(json.dumps(audit, indent=2))
    print("\nSeg1-Seg6:")
    columns = ["Name"] + [f"{name}_probability" for name in MODEL_FEATURES]
    print(seg_predictions[columns].to_string(index=False))


if __name__ == "__main__":
    main()
