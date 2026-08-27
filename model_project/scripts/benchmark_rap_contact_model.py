"""Benchmark the position-dependent RAP/Rouse physical model.

The model keeps the three frozen global physics features and tests whether a
small number of label-independent contact descriptors can explain the local
context that is missing from those global sums.  The training set is exactly
the 86 non-precipitate rows from ``sequences_data_fig1_fig4b.csv``.  Seg1-Seg6
are scored only after model selection and never enter cross-validation.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
)

from .data import PROJECT_DIR, load_seg_data, load_training_data, sequence_family_groups
from .physical_contact_features import rap_contact_features
from .physics import feature_matrix


OUTPUT_DIR = PROJECT_DIR / "outputs"
MODEL_DIR = PROJECT_DIR / "artifacts"
THRESHOLD = 0.50
RF_KWARGS = {
    "n_estimators": 300,
    "max_depth": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
}

RAP_NAMES = (
    "contact_h",
    "contact_b",
    "contact_contrast",
    "contact_balance",
)


def rap_frame(sequences: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        [rap_contact_features(sequence).as_dict() for sequence in sequences]
    )


def feature_sets(
    physics: np.ndarray,
    rap: pd.DataFrame,
) -> dict[str, np.ndarray]:
    """Return the predeclared, small candidate feature sets."""

    return {
        "physics_rf": physics,
        "physics_rap_h_rf": np.column_stack(
            [physics, rap["contact_h"].to_numpy()]
        ),
        "physics_rap_b_rf": np.column_stack(
            [physics, rap["contact_b"].to_numpy()]
        ),
        "physics_rap_contrast_rf": np.column_stack(
            [physics, rap["contact_contrast"].to_numpy()]
        ),
        "physics_rap_balance_rf": np.column_stack(
            [physics, rap["contact_balance"].to_numpy()]
        ),
        "physics_rap_all_rf": np.column_stack(
            [physics, rap[list(RAP_NAMES)].to_numpy()]
        ),
    }


def make_rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(random_state=seed, **RF_KWARGS)


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= THRESHOLD).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
    }


def bootstrap_ci(
    labels: np.ndarray,
    probabilities: np.ndarray,
    iterations: int,
    seed: int,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {
        name: []
        for name in (
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
            "pr_auc",
            "brier",
        )
    }
    for _ in range(iterations):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) < 2:
            continue
        values = metric_values(labels[indices], probabilities[indices])
        for name in samples:
            samples[name].append(values[name])
    return {
        name: (
            float(np.percentile(values, 2.5)),
            float(np.percentile(values, 97.5)),
        )
        for name, values in samples.items()
    }


def split_iterator(
    labels: np.ndarray,
    repeats: int,
    grouped: bool,
    groups: np.ndarray,
):
    if grouped:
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
        return
    splitter = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=repeats,
        random_state=20260713,
    )
    for split_index, (train, validation) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        yield split_index // 5, split_index % 5, train, validation


def evaluate_scheme(
    frame: pd.DataFrame,
    feature_map: dict[str, np.ndarray],
    repeats: int,
    grouped: bool,
) -> pd.DataFrame:
    labels = frame["target"].to_numpy(dtype=int)
    groups = sequence_family_groups(frame["Sequence"].to_numpy())
    rows: list[dict[str, object]] = []
    scheme = "family_grouped" if grouped else "repeated_stratified"
    for split_index, (repeat, fold, train, validation) in enumerate(
        split_iterator(
        labels, repeats, grouped, groups
        )
    ):
        for model_index, (model_name, values) in enumerate(feature_map.items()):
            # Keep the physics baseline identical to the earlier benchmark:
            # one deterministic seed per outer split.  Model comparisons then
            # differ only by their input descriptors, not by seed policy.
            seed = 1000 + split_index
            model = make_rf(seed=seed)
            model.fit(values[train], labels[train])
            probabilities = model.predict_proba(values[validation])[:, 1]
            for local_index, sample_index in enumerate(validation):
                row = frame.iloc[sample_index]
                rows.append(
                    {
                        "cv_scheme": scheme,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(sample_index),
                        "ID": row["ID"],
                        "Name": row["Name"],
                        "Sequence": row["Sequence"],
                        "label": int(labels[sample_index]),
                        "model": model_name,
                        "probability": float(probabilities[local_index]),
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
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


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
        metrics = metric_values(labels, probabilities)
        intervals = bootstrap_ci(
            labels,
            probabilities,
            iterations=bootstrap_iterations,
            seed=20260713,
        )
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model_name,
            **metrics,
        }
        for name, (lower, upper) in intervals.items():
            row[f"{name}_ci_low"] = lower
            row[f"{name}_ci_high"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def select_model(comparison: pd.DataFrame) -> dict[str, object]:
    """Select without looking at Seg labels.

    A new RAP model must improve repeated-stratified balanced accuracy by at
    least two percentage points, retain ROC-AUC, and avoid a more-than-two
    point loss in the family-grouped diagnostic.  Otherwise the frozen
    three-feature physics model remains the selected model.
    """

    standard = comparison.loc[
        comparison["cv_scheme"] == "repeated_stratified"
    ].set_index("model")
    grouped = comparison.loc[
        comparison["cv_scheme"] == "family_grouped"
    ].set_index("model")
    baseline = standard.loc["physics_rf"]
    candidates = [name for name in standard.index if name != "physics_rf"]
    eligible: list[tuple[float, str]] = []
    diagnostics: dict[str, dict[str, float | bool]] = {}
    for name in candidates:
        candidate = standard.loc[name]
        grouped_candidate = grouped.loc[name]
        ba_gain = float(candidate["balanced_accuracy"] - baseline["balanced_accuracy"])
        auc_gain = float(candidate["roc_auc"] - baseline["roc_auc"])
        grouped_ba_drop = float(
            candidate["balanced_accuracy"] - grouped_candidate["balanced_accuracy"]
        )
        grouped_auc_drop = float(
            candidate["roc_auc"] - grouped_candidate["roc_auc"]
        )
        passes = (
            ba_gain >= 0.02
            and auc_gain >= 0.0
            and grouped_ba_drop <= 0.02
            and grouped_auc_drop <= 0.02
        )
        diagnostics[name] = {
            "balanced_accuracy_gain": ba_gain,
            "roc_auc_gain": auc_gain,
            "grouped_balanced_accuracy_drop": grouped_ba_drop,
            "grouped_roc_auc_drop": grouped_auc_drop,
            "passes_predeclared_rule": bool(passes),
        }
        if passes:
            eligible.append((float(candidate["balanced_accuracy"]), name))
    selected = max(eligible)[1] if eligible else "physics_rf"
    return {
        "selected_model": selected,
        "selection_rule": {
            "balanced_accuracy_gain_min": 0.02,
            "roc_auc_gain_min": 0.0,
            "grouped_metric_drop_max": 0.02,
            "seg_labels_used": False,
        },
        "diagnostics": diagnostics,
    }


def fit_external(
    train: pd.DataFrame,
    seg: pd.DataFrame,
    feature_map: dict[str, np.ndarray],
    selected_model: str,
    rap_train: pd.DataFrame,
    rap_seg: pd.DataFrame,
) -> pd.DataFrame:
    labels = train["target"].to_numpy(dtype=int)
    physics_seg = feature_matrix(seg["Sequence"].to_numpy())
    seg_features = feature_sets(physics_seg, rap_seg)
    model = make_rf(seed=20260713).fit(feature_map[selected_model], labels)
    probabilities = model.predict_proba(seg_features[selected_model])[:, 1]
    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    output["selected_model"] = selected_model
    output["probability"] = probabilities
    output["phase"] = np.where(
        probabilities >= THRESHOLD, "Core-shell", "Single-phase"
    )
    physics_values = physics_seg
    for index, name in enumerate(("delta_eps", "delta_stack", "stack_mean")):
        output[name] = physics_values[:, index]
    for column in rap_seg.columns:
        output[column] = rap_seg[column].to_numpy()
    return output


def write_feature_table(
    train: pd.DataFrame,
    seg: pd.DataFrame,
    train_rap: pd.DataFrame,
    seg_rap: pd.DataFrame,
) -> None:
    rows = []
    for frame, rap, split in (
        (train, train_rap, "train_86"),
        (seg, seg_rap, "external_seg1_seg6"),
    ):
        physics = feature_matrix(frame["Sequence"].to_numpy())
        output = frame[["ID", "Name", "Sequence", "Label", "target"]].copy()
        output["split"] = split
        output["delta_eps"] = physics[:, 0]
        output["delta_stack"] = physics[:, 1]
        output["stack_mean"] = physics[:, 2]
        for column in rap.columns:
            output[column] = rap[column].to_numpy()
        rows.append(output)
    pd.concat(rows, ignore_index=True).to_csv(
        OUTPUT_DIR / "rap_contact_sequence_features.csv",
        index=False,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train = load_training_data()
    seg = load_seg_data()
    train_sequences = train["Sequence"].to_numpy()
    seg_sequences = seg["Sequence"].to_numpy()
    train_physics = feature_matrix(train_sequences)
    seg_physics = feature_matrix(seg_sequences)
    train_rap = rap_frame(train_sequences)
    seg_rap = rap_frame(seg_sequences)
    feature_map = feature_sets(train_physics, train_rap)

    predictions = pd.concat(
        [
            evaluate_scheme(train, feature_map, args.repeats, grouped=False),
            evaluate_scheme(train, feature_map, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    aggregated = aggregate_predictions(predictions)
    comparison = build_comparison(aggregated, args.bootstrap)
    decision = select_model(comparison)
    selected = str(decision["selected_model"])
    seg_predictions = fit_external(
        train,
        seg,
        feature_map,
        selected,
        train_rap,
        seg_rap,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(
        OUTPUT_DIR / "rap_contact_cv_predictions_long.csv", index=False
    )
    aggregated.to_csv(
        OUTPUT_DIR / "rap_contact_cv_predictions.csv", index=False
    )
    comparison.to_csv(
        OUTPUT_DIR / "rap_contact_model_comparison.csv", index=False
    )
    seg_predictions.to_csv(
        OUTPUT_DIR / "rap_contact_seg_predictions.csv", index=False
    )
    write_feature_table(train, seg, train_rap, seg_rap)
    (OUTPUT_DIR / "rap_contact_selection.json").write_text(
        json.dumps(decision, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("=== Model comparison ===")
    print(
        comparison[
            [
                "cv_scheme",
                "model",
                "accuracy",
                "balanced_accuracy",
                "f1",
                "roc_auc",
                "pr_auc",
                "brier",
            ]
        ].to_string(index=False)
    )
    print(f"\nSelected model without Seg labels: {selected}")
    print("\n=== Frozen Seg1-Seg6 predictions ===")
    print(
        seg_predictions[
            ["Name", "probability", "phase", "delta_eps", "delta_stack", "stack_mean", *RAP_NAMES]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
