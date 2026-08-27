"""Evaluate motif-blind physical contact-correlation descriptors."""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, sequence_family_groups
from .markov import fit_second_order_markov
from .physics import (
    CONTACT_LAGS,
    feature_matrix,
    local_physical_hotspots,
    physical_contact_profile,
    physical_contact_score,
)
from .pipeline import (
    OUTPUT_DIR,
    _crossfit_markov,
    _inner_splits,
    _outer_splits,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


MODEL_NAMES = (
    "physics_rf",
    "physics_markov_rf",
    "physics_contact_score_rf",
    "physics_contact_lags_rf",
    "physics_markov_contact_rf",
)


def contact_matrix(sequences: np.ndarray) -> np.ndarray:
    return np.vstack(
        [physical_contact_profile(sequence) for sequence in sequences]
    )


def contact_scores(sequences: np.ndarray) -> np.ndarray:
    return np.asarray(
        [physical_contact_score(sequence) for sequence in sequences],
        dtype=np.float64,
    )


def model_inputs(
    physics: np.ndarray,
    markov: np.ndarray,
    contact: np.ndarray,
    contact_score_values: np.ndarray,
) -> dict[str, np.ndarray]:
    score_column = contact_score_values.reshape(-1, 1)
    return {
        "physics_rf": physics,
        "physics_markov_rf": np.column_stack([physics, markov]),
        "physics_contact_score_rf": np.column_stack([physics, score_column]),
        "physics_contact_lags_rf": np.column_stack([physics, contact]),
        "physics_markov_contact_rf": np.column_stack(
            [physics, markov, score_column]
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
    contact = contact_matrix(sequences)
    score_values = contact_scores(sequences)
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
            seed=80_000 + repeat * 100 + fold,
            groups=train_groups,
        )
        markov_oof, _, _ = _crossfit_markov(
            train_sequences,
            train_labels,
            inner,
            external_sequences=None,
        )
        full_markov = fit_second_order_markov(
            train_sequences,
            train_labels,
        )
        validation_markov = full_markov.score_many(validation_sequences)

        train_inputs = model_inputs(
            physics[outer_train],
            markov_oof,
            contact[outer_train],
            score_values[outer_train],
        )
        validation_inputs = model_inputs(
            physics[outer_validation],
            validation_markov,
            contact[outer_validation],
            score_values[outer_validation],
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
                        "C_markov": float(validation_markov[local_index]),
                        "C_contact": float(score_values[sample_index]),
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
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model_name,
            **metric_values(labels, probabilities),
        }
        for metric, interval in bootstrap_metrics(
            labels,
            probabilities,
            iterations=bootstrap_iterations,
            seed=42,
        ).items():
            row[f"{metric}_ci_low"], row[f"{metric}_ci_high"] = interval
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
            C_markov=("C_markov", "mean"),
            C_contact=("C_contact", "mean"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def select_model(comparison: pd.DataFrame) -> dict[str, object]:
    grouped = comparison.loc[
        comparison["cv_scheme"] == "family_grouped"
    ].set_index("model")
    baseline = grouped.loc["physics_markov_rf"]
    diagnostics = []
    for model_name in (
        "physics_contact_score_rf",
        "physics_contact_lags_rf",
        "physics_markov_contact_rf",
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


def fit_external_predictions(
    training: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external_sequences = external["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external_sequences)
    contact = contact_matrix(sequences)
    external_contact = contact_matrix(external_sequences)
    score_values = contact_scores(sequences)
    external_score_values = contact_scores(external_sequences)
    # Match the frozen production bundle so external probabilities are
    # directly comparable to predict_with_bundle().
    inner = _inner_splits(labels, seed=91_001)
    markov_oof, _, _ = _crossfit_markov(
        sequences,
        labels,
        inner,
        external_sequences=None,
    )
    full_markov = fit_second_order_markov(sequences, labels)
    external_markov = full_markov.score_many(external_sequences)
    train_inputs = model_inputs(
        physics,
        markov_oof,
        contact,
        score_values,
    )
    external_inputs = model_inputs(
        external_physics,
        external_markov,
        external_contact,
        external_score_values,
    )
    output = external[["ID", "Name", "Sequence", "Label", "target"]].copy()
    output["C_markov"] = external_markov
    output["C_contact"] = external_score_values
    for model_name in MODEL_NAMES:
        model = make_rf().fit(train_inputs[model_name], labels)
        probability = model.predict_proba(external_inputs[model_name])[:, 1]
        output[f"{model_name}_probability"] = probability
        output[f"{model_name}_phase"] = np.where(
            probability >= 0.50, "core-shell", "single-phase"
        )
    return output


def sequence_feature_output(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame[
        ["ID", "Name", "Sequence", "Label", "target"]
    ].copy()
    output["C_contact"] = contact_scores(frame["Sequence"].to_numpy())
    profiles = contact_matrix(frame["Sequence"].to_numpy())
    for index, lag in enumerate(CONTACT_LAGS):
        output[f"contact_lag_{lag}"] = profiles[:, index]
    return output


def trimer_probe() -> pd.DataFrame:
    rows = []
    flank = "TTTTTTTTTTT"
    for left in "ACGT":
        for middle in "ACGT":
            for right in "ACGT":
                trimer = left + middle + right
                sequence = flank + trimer + flank
                rows.append(
                    {
                        "trimer": trimer,
                        "controlled_sequence": sequence,
                        "local_hotspot_mean": float(
                            np.mean(local_physical_hotspots(trimer))
                        ),
                        "C_contact": physical_contact_score(sequence),
                    }
                )
    return pd.DataFrame(rows).sort_values(
        ["C_contact", "local_hotspot_mean"],
        ascending=False,
    )


def lag_probe() -> pd.DataFrame:
    rows = []
    length = 25
    hotspot = "GAA"
    for start_gap in range(3, 13):
        sequence = ["T"] * length
        for start in (3, 3 + start_gap):
            sequence[start : start + len(hotspot)] = list(hotspot)
        joined = "".join(sequence)
        profile = physical_contact_profile(joined)
        row: dict[str, object] = {
            "probe_pattern": hotspot,
            "start_gap": start_gap,
            "controlled_sequence": joined,
            "C_contact": physical_contact_score(joined),
        }
        for index, lag in enumerate(CONTACT_LAGS):
            row[f"contact_lag_{lag}"] = profile[index]
        rows.append(row)
    return pd.DataFrame(rows)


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

    predictions = pd.concat(
        [
            evaluate_models(training, args.repeats, grouped=False),
            evaluate_models(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    predictions.to_csv(
        OUTPUT_DIR / "physical_contact_cv_predictions_long.csv",
        index=False,
    )
    aggregated = aggregate_predictions(predictions)
    aggregated.to_csv(
        OUTPUT_DIR / "physical_contact_cv_predictions.csv",
        index=False,
    )
    comparison = build_comparison(aggregated, args.bootstrap)
    comparison.to_csv(
        OUTPUT_DIR / "physical_contact_model_comparison.csv",
        index=False,
    )
    decision = select_model(comparison)
    with (OUTPUT_DIR / "physical_contact_selection.json").open(
        "w", encoding="utf-8"
    ) as handle:
        json.dump(decision, handle, ensure_ascii=False, indent=2)

    sequence_feature_output(training).to_csv(
        OUTPUT_DIR / "physical_contact_sequence_features.csv",
        index=False,
    )
    fit_external_predictions(training, seg).to_csv(
        OUTPUT_DIR / "physical_contact_seg_predictions.csv",
        index=False,
    )
    trimer_probe().to_csv(
        OUTPUT_DIR / "physical_contact_trimer_probe.csv",
        index=False,
    )
    lag_probe().to_csv(
        OUTPUT_DIR / "physical_contact_lag_probe.csv",
        index=False,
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


if __name__ == "__main__":
    main()
