"""Evaluate physically derived sticker multivalency and cooperation features."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Iterator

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

from .cooperative_sticker import (
    COOPERATIVE_FEATURE_NAMES,
    MULTIVALENCY_FEATURE_NAMES,
    cooperative_feature_matrix,
    cooperative_sticker_features,
    dimer_physics_rows,
    local_sticker_profile,
)
from .data import (
    PROJECT_DIR,
    SEG_PATH,
    TRAIN_PATH,
    load_seg_data,
    load_training_data,
    sequence_family_groups,
)
from .markov import fit_second_order_markov
from .physical_state_markov import (
    PhysicalStateMap,
    build_physical_state_map,
    fit_physical_state_markov,
)
from .physics import (
    PHYSICS_NAMES,
    feature_matrix,
    normalize_sequence,
)


OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_FEATURES = {
    "physics_rf": list(PHYSICS_NAMES),
    "physics_contact_enrichment_rf": [
        *PHYSICS_NAMES,
        "contact_enrichment",
    ],
    "physics_effective_sticker_count_rf": [
        *PHYSICS_NAMES,
        "effective_sticker_count",
    ],
    "physics_contact_per_sticker_rf": [
        *PHYSICS_NAMES,
        "contact_per_sticker",
    ],
    "physics_sticker_additive_rf": [
        *PHYSICS_NAMES,
        "sticker_total",
    ],
    "physics_sticker_local_coop_rf": [
        *PHYSICS_NAMES,
        "sticker_power",
        "adjacent_cooperation",
    ],
    "physics_sticker_pair_rf": [
        *PHYSICS_NAMES,
        "pair_contact",
    ],
    "physics_sticker_multivalency_rf": [
        *PHYSICS_NAMES,
        *MULTIVALENCY_FEATURE_NAMES,
    ],
    "physics_sticker_full_rf": [
        *PHYSICS_NAMES,
        *COOPERATIVE_FEATURE_NAMES,
    ],
    "physics_state_markov_rf": [
        *PHYSICS_NAMES,
        "C_physical_state",
    ],
    "physics_nucleotide_markov_rf": [
        *PHYSICS_NAMES,
        "C_nucleotide_markov",
    ],
    "physics_contact_enrichment_nucleotide_markov_rf": [
        *PHYSICS_NAMES,
        "contact_enrichment",
        "C_nucleotide_markov",
    ],
    "physics_sticker_multivalency_state_markov_rf": [
        *PHYSICS_NAMES,
        *MULTIVALENCY_FEATURE_NAMES,
        "C_physical_state",
    ],
    "physics_sticker_multivalency_nucleotide_markov_rf": [
        *PHYSICS_NAMES,
        *MULTIVALENCY_FEATURE_NAMES,
        "C_nucleotide_markov",
    ],
}


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def inner_splits(
    labels: np.ndarray,
    seed: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if groups is None:
        splitter = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        return list(splitter.split(np.zeros(len(labels)), labels))
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def outer_splits(
    labels: np.ndarray,
    repeats: int,
    groups: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    if groups is None:
        splitter = RepeatedStratifiedKFold(
            n_splits=5,
            n_repeats=repeats,
            random_state=42,
        )
        for split_index, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels)
        ):
            yield split_index // 5, split_index % 5, train, validation
        return
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=42 + repeat,
        )
        for fold, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            yield repeat, fold, train, validation


def metric_values(
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> dict[str, float]:
    predictions = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def bootstrap_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    iterations: int,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    values: dict[str, list[float]] = defaultdict(list)
    for _ in range(iterations):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) < 2:
            continue
        metrics = metric_values(labels[indices], probabilities[indices])
        for name in (
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier",
        ):
            values[name].append(metrics[name])
    return {
        name: (
            float(np.percentile(samples, 2.5)),
            float(np.percentile(samples, 97.5)),
        )
        for name, samples in values.items()
    }


def _cooperative_indices(names: tuple[str, ...]) -> list[int]:
    return [COOPERATIVE_FEATURE_NAMES.index(name) for name in names]


def static_model_inputs(
    physics: np.ndarray,
    cooperative: np.ndarray,
) -> dict[str, np.ndarray]:
    multivalency = cooperative[
        :,
        _cooperative_indices(MULTIVALENCY_FEATURE_NAMES),
    ]
    return {
        "physics_rf": physics,
        "physics_contact_enrichment_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(("contact_enrichment",)),
                ],
            ]
        ),
        "physics_effective_sticker_count_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(("effective_sticker_count",)),
                ],
            ]
        ),
        "physics_contact_per_sticker_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(("contact_per_sticker",)),
                ],
            ]
        ),
        "physics_sticker_additive_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(("sticker_total",)),
                ],
            ]
        ),
        "physics_sticker_local_coop_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(
                        ("sticker_power", "adjacent_cooperation")
                    ),
                ],
            ]
        ),
        "physics_sticker_pair_rf": np.column_stack(
            [
                physics,
                cooperative[
                    :,
                    _cooperative_indices(("pair_contact",)),
                ],
            ]
        ),
        "physics_sticker_multivalency_rf": np.column_stack(
            [physics, multivalency]
        ),
        "physics_sticker_full_rf": np.column_stack(
            [physics, cooperative]
        ),
    }


def crossfit_nucleotide_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    for train, validation in splits:
        model = fit_second_order_markov(
            sequences[train],
            labels[train],
        )
        oof[validation] = model.score_many(sequences[validation])
        external_scores.append(model.score_many(external_sequences))
    return oof, np.mean(external_scores, axis=0)


def crossfit_physical_state_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray,
    state_map: PhysicalStateMap,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    for train, validation in splits:
        model = fit_physical_state_markov(
            sequences[train],
            labels[train],
            state_map=state_map,
            order=1,
        )
        oof[validation] = model.score_many(sequences[validation])
        external_scores.append(model.score_many(external_sequences))
    return oof, np.mean(external_scores, axis=0)


def context_model_inputs(
    static: dict[str, np.ndarray],
    physical_state: np.ndarray,
    nucleotide_markov: np.ndarray,
) -> dict[str, np.ndarray]:
    multivalency = static["physics_sticker_multivalency_rf"]
    return {
        "physics_state_markov_rf": np.column_stack(
            [static["physics_rf"], physical_state]
        ),
        "physics_nucleotide_markov_rf": np.column_stack(
            [static["physics_rf"], nucleotide_markov]
        ),
        "physics_contact_enrichment_nucleotide_markov_rf": np.column_stack(
            [
                static["physics_contact_enrichment_rf"],
                nucleotide_markov,
            ]
        ),
        "physics_sticker_multivalency_state_markov_rf": np.column_stack(
            [multivalency, physical_state]
        ),
        "physics_sticker_multivalency_nucleotide_markov_rf": np.column_stack(
            [multivalency, nucleotide_markov]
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
    cooperative = cooperative_feature_matrix(sequences)
    static = static_model_inputs(physics, cooperative)
    groups = sequence_family_groups(sequences) if grouped else None
    state_map = build_physical_state_map(3)
    scheme = "family_grouped" if grouped else "repeated_stratified"
    rows: list[dict[str, object]] = []

    for repeat, fold, outer_train, outer_validation in outer_splits(
        labels,
        repeats,
        groups,
    ):
        train_sequences = sequences[outer_train]
        validation_sequences = sequences[outer_validation]
        train_labels = labels[outer_train]
        train_groups = groups[outer_train] if groups is not None else None
        inner = inner_splits(
            train_labels,
            seed=10_000 + repeat * 100 + fold,
            groups=train_groups,
        )
        nucleotide_oof, nucleotide_validation = (
            crossfit_nucleotide_markov(
                train_sequences,
                train_labels,
                inner,
                validation_sequences,
            )
        )
        state_oof, state_validation = crossfit_physical_state_markov(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
            state_map,
        )

        train_inputs = {
            name: values[outer_train] for name, values in static.items()
        }
        validation_inputs = {
            name: values[outer_validation] for name, values in static.items()
        }
        train_inputs.update(
            context_model_inputs(
                train_inputs,
                state_oof,
                nucleotide_oof,
            )
        )
        validation_inputs.update(
            context_model_inputs(
                validation_inputs,
                state_validation,
                nucleotide_validation,
            )
        )

        for model_name in MODEL_FEATURES:
            probability = make_rf().fit(
                train_inputs[model_name],
                train_labels,
            ).predict_proba(validation_inputs[model_name])[:, 1]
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
                        "probability": float(probability[local_index]),
                        "C_physical_state": (
                            float(state_validation[local_index])
                            if "state_markov" in model_name
                            else np.nan
                        ),
                        "C_nucleotide_markov": (
                            float(nucleotide_validation[local_index])
                            if "nucleotide_markov" in model_name
                            else np.nan
                        ),
                    }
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
            C_physical_state=("C_physical_state", "mean"),
            C_nucleotide_markov=("C_nucleotide_markov", "mean"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def comparison_table(
    aggregated: pd.DataFrame,
    bootstrap_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in aggregated.groupby(
        ["cv_scheme", "model"]
    ):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model_name,
            "n_features": len(MODEL_FEATURES[model_name]),
            "features": ";".join(MODEL_FEATURES[model_name]),
            **metric_values(labels, probabilities),
        }
        intervals = bootstrap_metrics(
            labels,
            probabilities,
            iterations=bootstrap_iterations,
        )
        for metric, (lower, upper) in intervals.items():
            row[f"{metric}_ci_low"] = lower
            row[f"{metric}_ci_high"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def frozen_seg_predictions(
    training: pd.DataFrame,
    seg: pd.DataFrame,
) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external = seg["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    cooperative = cooperative_feature_matrix(sequences)
    external_physics = feature_matrix(external)
    external_cooperative = cooperative_feature_matrix(external)
    static = static_model_inputs(physics, cooperative)
    external_static = static_model_inputs(
        external_physics,
        external_cooperative,
    )
    inner = inner_splits(labels, seed=91_001)
    state_map = build_physical_state_map(3)

    nucleotide_oof, _ = crossfit_nucleotide_markov(
        sequences,
        labels,
        inner,
        external,
    )
    full_nucleotide = fit_second_order_markov(sequences, labels)
    external_nucleotide = full_nucleotide.score_many(external)

    state_oof, _ = crossfit_physical_state_markov(
        sequences,
        labels,
        inner,
        external,
        state_map,
    )
    full_state = fit_physical_state_markov(
        sequences,
        labels,
        state_map=state_map,
        order=1,
    )
    external_state = full_state.score_many(external)

    train_inputs = dict(static)
    train_inputs.update(
        context_model_inputs(
            static,
            state_oof,
            nucleotide_oof,
        )
    )
    external_inputs = dict(external_static)
    external_inputs.update(
        context_model_inputs(
            external_static,
            external_state,
            external_nucleotide,
        )
    )

    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    for index, name in enumerate(PHYSICS_NAMES):
        output[name] = external_physics[:, index]
    for index, name in enumerate(COOPERATIVE_FEATURE_NAMES):
        output[name] = external_cooperative[:, index]
    output["C_physical_state"] = external_state
    output["C_nucleotide_markov"] = external_nucleotide

    for model_name in MODEL_FEATURES:
        probability = make_rf().fit(
            train_inputs[model_name],
            labels,
        ).predict_proba(external_inputs[model_name])[:, 1]
        output[f"{model_name}_probability"] = probability
        output[f"{model_name}_phase"] = np.where(
            probability >= 0.50,
            "core-shell",
            "single-phase",
        )
    return output


def sequence_feature_table() -> pd.DataFrame:
    raw = pd.read_csv(TRAIN_PATH).copy()
    raw["Sequence"] = raw["Sequence"].map(normalize_sequence)
    raw["source"] = np.where(
        raw["Label"] == "Precipitates",
        "fig1_fig4b_precipitate_descriptive",
        "fig1_fig4b_training",
    )
    seg = pd.read_csv(SEG_PATH).copy()
    seg["Sequence"] = seg["Sequence"].map(normalize_sequence)
    seg["source"] = "fig4c_heldout"
    frame = pd.concat([raw, seg], ignore_index=True)
    physics = feature_matrix(frame["Sequence"].to_numpy())
    cooperative = cooperative_feature_matrix(frame["Sequence"].to_numpy())
    for index, name in enumerate(PHYSICS_NAMES):
        frame[name] = physics[:, index]
    for index, name in enumerate(COOPERATIVE_FEATURE_NAMES):
        frame[name] = cooperative[:, index]
    frame["sequence_length_audit_only"] = frame["Sequence"].str.len()
    frame["explicit_length_used_as_model_feature"] = False
    frame["nonzero_sticker_sites"] = [
        int(np.count_nonzero(local_sticker_profile(sequence)))
        for sequence in frame["Sequence"]
    ]
    frame["max_local_sticker"] = [
        float(local_sticker_profile(sequence).max())
        if len(local_sticker_profile(sequence))
        else 0.0
        for sequence in frame["Sequence"]
    ]
    return frame


def phase_summary(features: pd.DataFrame) -> pd.DataFrame:
    columns = [
        *PHYSICS_NAMES,
        *COOPERATIVE_FEATURE_NAMES,
        "sequence_length_audit_only",
        "nonzero_sticker_sites",
    ]
    rows: list[dict[str, object]] = []
    for (source, label), group in features.groupby(["source", "Label"]):
        row: dict[str, object] = {
            "source": source,
            "Label": label,
            "n_sequences": len(group),
        }
        for column in columns:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_median"] = float(group[column].median())
            row[f"{column}_std"] = float(group[column].std())
        rows.append(row)
    return pd.DataFrame(rows)


def representative_examples(features: pd.DataFrame) -> pd.DataFrame:
    names = [
        "[TTAGAA]1",
        "[TTAGAA]2",
        "[TTAGAA]4",
        "[TTAGAA]8",
        "[TTAGAA]16",
        "[AAG]8",
        "[AGA]8",
        "[GAA]8",
        "[AAT]8",
        "[ATA]8",
        "[TAA]8",
        "[AAC]8",
        "[ACA]8",
        "[CAA]8",
        "[CAGAA]5",
        "[TCTGAA]4",
        "[TGCGAA]4",
        "[ACTGAA]4",
        "Seg1",
        "Seg2",
        "Seg3",
        "Seg4",
        "Seg5",
        "Seg6",
    ]
    order = {name: index for index, name in enumerate(names)}
    output = features.loc[features["Name"].isin(names)].copy()
    output["representative_order"] = output["Name"].map(order)
    return output.sort_values("representative_order").drop(
        columns="representative_order"
    )


def chain_length_series(features: pd.DataFrame) -> pd.DataFrame:
    repeat_map = {
        "[TTAGAA]1": 1,
        "[TTAGAA]2": 2,
        "[TTAGAA]4": 4,
        "[TTAGAA]8": 8,
        "[TTAGAA]16": 16,
    }
    output = features.loc[features["Name"].isin(repeat_map)].copy()
    output["repeat_count"] = output["Name"].map(repeat_map)
    columns = [
        "ID",
        "Name",
        "Sequence",
        "Label",
        "repeat_count",
        "sequence_length_audit_only",
        *PHYSICS_NAMES,
        *COOPERATIVE_FEATURE_NAMES,
        "nonzero_sticker_sites",
    ]
    return output[columns].sort_values("repeat_count")


def correlation_table(training: pd.DataFrame) -> pd.DataFrame:
    physics = feature_matrix(training["Sequence"].to_numpy())
    cooperative = cooperative_feature_matrix(
        training["Sequence"].to_numpy()
    )
    values = pd.DataFrame(
        np.column_stack([physics, cooperative]),
        columns=[*PHYSICS_NAMES, *COOPERATIVE_FEATURE_NAMES],
    )
    return values.corr(method="pearson")


def selection_summary(comparison: pd.DataFrame) -> dict[str, object]:
    grouped = comparison.loc[
        comparison["cv_scheme"] == "family_grouped"
    ].set_index("model")
    physics = grouped.loc["physics_rf"]
    markov = grouped.loc["physics_nucleotide_markov_rf"]
    contact_enrichment = grouped.loc["physics_contact_enrichment_rf"]
    contact_enrichment_markov = grouped.loc[
        "physics_contact_enrichment_nucleotide_markov_rf"
    ]
    candidate = grouped.loc["physics_sticker_multivalency_rf"]
    full = grouped.loc["physics_sticker_full_rf"]
    combined = grouped.loc[
        "physics_sticker_multivalency_state_markov_rf"
    ]
    best_balanced_accuracy_model = str(
        grouped["balanced_accuracy"].idxmax()
    )
    best_roc_auc_model = str(grouped["roc_auc"].idxmax())

    def gains(
        model: pd.Series,
        baseline: pd.Series,
    ) -> dict[str, float | bool]:
        ba_gain = float(
            model["balanced_accuracy"] - baseline["balanced_accuracy"]
        )
        auc_gain = float(model["roc_auc"] - baseline["roc_auc"])
        return {
            "balanced_accuracy_gain": ba_gain,
            "roc_auc_gain": auc_gain,
            "passes_two_point_rule": bool(
                (ba_gain >= 0.02 and auc_gain >= 0.0)
                or (auc_gain >= 0.02 and ba_gain >= 0.0)
            ),
        }

    return {
        "selection_basis": "family_grouped_cv",
        "seg1_seg6_labels_used_for_feature_definition_or_selection": False,
        "contact_exponent_fixed_from_ideal_chain_scaling": 1.5,
        "explicit_sequence_length_feature_used": False,
        "primary_physical_candidate": "physics_sticker_multivalency_rf",
        "primary_candidate_features": MODEL_FEATURES[
            "physics_sticker_multivalency_rf"
        ],
        "exploratory_best_balanced_accuracy_model": (
            best_balanced_accuracy_model
        ),
        "exploratory_best_balanced_accuracy_features": MODEL_FEATURES[
            best_balanced_accuracy_model
        ],
        "best_roc_auc_model": best_roc_auc_model,
        "best_roc_auc_features": MODEL_FEATURES[best_roc_auc_model],
        "candidate_vs_physics": gains(candidate, physics),
        "candidate_vs_current_nucleotide_markov": gains(candidate, markov),
        "contact_enrichment_vs_physics": gains(
            contact_enrichment,
            physics,
        ),
        "contact_enrichment_markov_vs_current_nucleotide_markov": gains(
            contact_enrichment_markov,
            markov,
        ),
        "full_physical_model_vs_current_nucleotide_markov": gains(full, markov),
        "multivalency_state_markov_vs_physics": gains(combined, physics),
        "multivalency_state_markov_vs_current_nucleotide_markov": gains(
            combined,
            markov,
        ),
        "multivalency_state_markov_vs_multivalency": gains(
            combined,
            candidate,
        ),
        "replacement_rule_passed": gains(candidate, markov)[
            "passes_two_point_rule"
        ],
        "interpretation": (
            "Contact enrichment is the least redundant physical arrangement "
            "descriptor. It improves ranking and calibration when combined "
            "with nucleotide Markov context, but not enough to pass the "
            "predeclared two-point replacement rule. Physical multivalency "
            "and contact arrangement add signal beyond the three global "
            "physical features. Adding a physical-state grammar gives the "
            "highest grouped-CV balanced accuracy, while multivalency alone "
            "gives the highest ROC-AUC. Neither provides the predeclared "
            "two-point improvement over the current nucleotide-Markov "
            "benchmark, so the combined models remain exploratory rather "
            "than frozen replacements."
        ),
    }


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
            evaluate_models(training, args.repeats, grouped=False),
            evaluate_models(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    long.to_csv(
        OUTPUT_DIR / "cooperative_cv_predictions_long.csv",
        index=False,
    )
    aggregated = aggregate_predictions(long)
    aggregated.to_csv(
        OUTPUT_DIR / "cooperative_cv_predictions.csv",
        index=False,
    )
    comparison = comparison_table(aggregated, args.bootstrap)
    comparison.to_csv(
        OUTPUT_DIR / "cooperative_model_comparison.csv",
        index=False,
    )

    pd.DataFrame(dimer_physics_rows()).to_csv(
        OUTPUT_DIR / "cooperative_dimer_physics.csv",
        index=False,
    )
    features = sequence_feature_table()
    features.to_csv(
        OUTPUT_DIR / "cooperative_sequence_features.csv",
        index=False,
    )
    representative_examples(features).to_csv(
        OUTPUT_DIR / "cooperative_representative_examples.csv",
        index=False,
    )
    chain_length_series(features).to_csv(
        OUTPUT_DIR / "cooperative_chain_length_series.csv",
        index=False,
    )
    phase_summary(features).to_csv(
        OUTPUT_DIR / "cooperative_phase_summary.csv",
        index=False,
    )
    correlation_table(training).to_csv(
        OUTPUT_DIR / "cooperative_feature_correlations.csv",
    )
    frozen_seg_predictions(training, seg).to_csv(
        OUTPUT_DIR / "cooperative_seg_predictions.csv",
        index=False,
    )
    (OUTPUT_DIR / "cooperative_selection.json").write_text(
        json.dumps(selection_summary(comparison), indent=2),
        encoding="utf-8",
    )

    grouped = comparison.loc[
        comparison["cv_scheme"] == "family_grouped",
        [
            "model",
            "accuracy",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc",
            "brier",
        ],
    ].sort_values("balanced_accuracy", ascending=False)
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()
