"""Leakage-safe local physical-context candidate model.

This experiment keeps the three frozen global physics descriptors and adds one
label-derived but motif-blind descriptor, ``C_local_phys``.  The descriptor is
the class-conditional log-density ratio of overlapping local PMF/stacking
windows.  It is generated out-of-fold for every training row, so the row's
own phase label is never used to construct its training feature.

The module is exploratory: model selection is based only on the 86-row
training table.  NARS mutation examples and Seg1-Seg6 are scored only after
the model is frozen.
"""

from __future__ import annotations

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
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

from .data import (
    PROJECT_DIR,
    load_seg_data,
    load_training_data,
    sequence_family_groups,
)
from .physical_window_context import fit_physical_window_context
from .physics import feature_matrix


OUTPUT_DIR = PROJECT_DIR / "outputs"
RF_KWARGS = {
    "n_estimators": 300,
    "max_depth": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
}
CONTEXT_ORDER = 1
THRESHOLD = 0.50


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= THRESHOLD).astype(int)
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


def _split_iterator(
    labels: np.ndarray,
    groups: np.ndarray,
    scheme: str,
    repeats: int,
    seed: int,
):
    if scheme == "family_grouped":
        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(
                n_splits=5,
                shuffle=True,
                random_state=seed + repeat,
            )
            for fold, (train, validation) in enumerate(
                splitter.split(np.zeros(len(labels)), labels, groups)
            ):
                yield repeat, fold, train, validation
        return
    if scheme != "repeated_stratified":
        raise ValueError(f"unknown CV scheme: {scheme}")
    splitter = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=repeats,
        random_state=seed,
    )
    for split_index, (train, validation) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        yield split_index // 5, split_index % 5, train, validation


def _inner_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    scheme: str,
    seed: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if scheme == "family_grouped":
        splitter = StratifiedGroupKFold(
            n_splits=5,
            shuffle=True,
            random_state=seed,
        )
        return list(splitter.split(np.zeros(len(labels)), labels, groups))
    splitter = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=1,
        random_state=seed,
    )
    return list(splitter.split(np.zeros(len(labels)), labels))


def _oof_context_scores(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    """Generate context scores where every row is held out from its fit."""
    scores = np.zeros(len(sequences), dtype=np.float64)
    seen = np.zeros(len(sequences), dtype=bool)
    for train, validation in splits:
        context = fit_physical_window_context(
            sequences[train],
            labels[train],
            order=CONTEXT_ORDER,
        )
        scores[validation] = context.score_many(sequences[validation])
        seen[validation] = True
    if not np.all(seen):
        raise RuntimeError("OOF context scores do not cover every training row")
    return scores


def _feature_matrix(physics: np.ndarray, context_scores: np.ndarray) -> np.ndarray:
    context_scores = np.asarray(context_scores, dtype=np.float64).reshape(-1, 1)
    return np.column_stack([physics, context_scores])


def evaluate_cv(
    frame: pd.DataFrame,
    scheme: str,
    repeats: int = 5,
) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, object]] = []

    for repeat, fold, train, validation in _split_iterator(
        labels, groups, scheme, repeats, seed=42
    ):
        local_sequences = sequences[train]
        local_labels = labels[train]
        local_groups = sequence_family_groups(local_sequences)
        inner = _inner_splits(
            local_labels,
            local_groups,
            scheme,
            seed=1000 + repeat * 5 + fold,
        )
        context_train = _oof_context_scores(
            local_sequences,
            local_labels,
            inner,
        )
        fitted_context = fit_physical_window_context(
            local_sequences,
            local_labels,
            order=CONTEXT_ORDER,
        )
        context_validation = fitted_context.score_many(sequences[validation])

        train_inputs = {
            "physics_rf": physics[train],
            "physics_local_context_rf": _feature_matrix(
                physics[train], context_train
            ),
        }
        validation_inputs = {
            "physics_rf": physics[validation],
            "physics_local_context_rf": _feature_matrix(
                physics[validation], context_validation
            ),
        }
        for model_index, model_name in enumerate(train_inputs):
            model = RandomForestClassifier(
                random_state=1000 + repeat * 5 + fold + model_index,
                **RF_KWARGS,
            )
            model.fit(train_inputs[model_name], local_labels)
            probabilities = model.predict_proba(validation_inputs[model_name])[:, 1]
            for local_validation_index, (row_index, probability) in enumerate(
                zip(validation, probabilities)
            ):
                row = frame.iloc[row_index]
                rows.append(
                    {
                        "cv_scheme": scheme,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(row_index),
                        "ID": row["ID"],
                        "Name": row["Name"],
                        "Sequence": row["Sequence"],
                        "label": int(labels[row_index]),
                        "model": model_name,
                        "probability": float(probability),
                        "C_local_phys": float(
                            context_validation[local_validation_index]
                        ),
                    }
                )
    return pd.DataFrame(rows)


def _comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in predictions.groupby(
        ["cv_scheme", "model"], sort=False
    ):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        rows.append(
            {
                "cv_scheme": scheme,
                "model": model_name,
                **_metrics(labels, probabilities),
                "n_predictions": int(len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def _external_records(seg: pd.DataFrame) -> pd.DataFrame:
    known = pd.DataFrame(
        [
            {
                "ID": "external-nars-m2",
                "Name": "NARS_M2",
                "Sequence": "GAAAGAAGCGAATCTGAA",
                "experimental_label": "No",
            },
            {
                "ID": "external-nars-m2-mut",
                "Name": "NARS_M2_mut",
                "Sequence": "AGAAAAGAAGCGAATCTGAAA",
                "experimental_label": "Yes",
            },
            {
                "ID": "external-nars-m2-mut2",
                "Name": "NARS_M2_mut2",
                "Sequence": "GAAAAGAAGCGAATCTGAAAA",
                "experimental_label": "No",
            },
            {
                "ID": "external-gaa7",
                "Name": "[GAA]7",
                "Sequence": "GAAGAAGAAGAAGAAGAAGAA",
                "experimental_label": "Yes",
            },
        ]
    )
    seg_output = seg[["ID", "Name", "Sequence"]].copy()
    seg_output["experimental_label"] = seg["Label"].to_numpy()
    return pd.concat([known, seg_output], ignore_index=True)


def fit_frozen_and_score(
    frame: pd.DataFrame,
    external: pd.DataFrame,
) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    full_splits = _inner_splits(labels, groups, "family_grouped", seed=42)
    context_oof = _oof_context_scores(sequences, labels, full_splits)
    context = fit_physical_window_context(
        sequences,
        labels,
        order=CONTEXT_ORDER,
    )
    external_sequences = external["Sequence"].to_numpy()
    external_physics = feature_matrix(external_sequences)
    external_context = context.score_many(external_sequences)

    rows = []
    for model_name, train_x, external_x in (
        (
            "physics_rf",
            physics,
            external_physics,
        ),
        (
            "physics_local_context_rf",
            _feature_matrix(physics, context_oof),
            _feature_matrix(external_physics, external_context),
        ),
    ):
        model = RandomForestClassifier(
            n_estimators=RF_KWARGS["n_estimators"],
            max_depth=RF_KWARGS["max_depth"],
            class_weight=RF_KWARGS["class_weight"],
            n_jobs=RF_KWARGS["n_jobs"],
            random_state=20260713,
        )
        model.fit(train_x, labels)
        probabilities = model.predict_proba(external_x)[:, 1]
        for index, probability in enumerate(probabilities):
            rows.append(
                {
                    "model": model_name,
                    "ID": external.iloc[index]["ID"],
                    "Name": external.iloc[index]["Name"],
                    "Sequence": external.iloc[index]["Sequence"],
                    "experimental_label": external.iloc[index][
                        "experimental_label"
                    ],
                    "probability": float(probability),
                    "phase": (
                        "core-shell" if probability >= THRESHOLD else "single-phase"
                    ),
                    "delta_eps": float(external_physics[index, 0]),
                    "delta_stack": float(external_physics[index, 1]),
                    "stack_mean": float(external_physics[index, 2]),
                    "C_local_phys": float(external_context[index]),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    training = load_training_data()
    seg = load_seg_data()
    cv = pd.concat(
        [
            evaluate_cv(training, "family_grouped", repeats=5),
            evaluate_cv(training, "repeated_stratified", repeats=5),
        ],
        ignore_index=True,
    )
    comparison = _comparison(cv)
    external = fit_frozen_and_score(training, _external_records(seg))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUTPUT_DIR / "physical_context_cv_predictions.csv", index=False)
    comparison.to_csv(
        OUTPUT_DIR / "physical_context_model_comparison.csv", index=False
    )
    external.to_csv(
        OUTPUT_DIR / "physical_context_external_predictions.csv", index=False
    )
    selection = {
        "selected_by_training_cv": "physics_local_context_rf"
        if (
            comparison.loc[
                (comparison["cv_scheme"] == "family_grouped")
                & (comparison["model"] == "physics_local_context_rf"),
                "balanced_accuracy",
            ].iloc[0]
            > comparison.loc[
                (comparison["cv_scheme"] == "family_grouped")
                & (comparison["model"] == "physics_rf"),
                "balanced_accuracy",
            ].iloc[0]
        )
        else "physics_rf",
        "seg_labels_used": False,
        "nars_labels_used": False,
        "context_definition": "class-conditional Gaussian log-density ratio over physical three-base windows",
        "context_order": CONTEXT_ORDER,
    }
    (OUTPUT_DIR / "physical_context_selection.json").write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )
    print("=== Model comparison ===")
    print(comparison.to_string(index=False))
    print("\n=== Frozen external predictions ===")
    print(external.to_string(index=False))


if __name__ == "__main__":
    main()
