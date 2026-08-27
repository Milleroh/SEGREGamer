"""Sequence-dependent physical-field correction experiment.

This module turns each sequence into a local field made only from the
literature-derived interaction terms already used by the project:

* local PLL RNA-vs-DNA preference;
* local DNA stacking magnitude;
* local RNA-minus-DNA stacking contrast.

The field is deliberately motif-blind.  It does not receive GAA counts,
trimer identities, or hand-written gap descriptors.  Two sequence-level
descriptors are then calculated from the field:

``Phi_adj``
    Mean product of neighboring local fields.  Positive values indicate
    neighboring interactions with the same sign and therefore local
    physical continuity; negative values indicate alternating local drive.

``Phi_conflict``
    Length-normalized total of negative local-field contributions.  It is a
    diagnostic for how much of a sequence is locally opposed to the positive
    physical direction represented by the standardized field.

The script evaluates the descriptors with repeated stratified CV and with
family-grouped CV.  Seg1-Seg6 are loaded only after all CV work is complete.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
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
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import PROJECT_DIR, load_seg_data, load_training_data, sequence_family_groups
from .physics import EPS, STACK, feature_matrix, normalize_sequence


OUTPUT_DIR = PROJECT_DIR / "outputs"
RF_KWARGS = {
    "n_estimators": 300,
    "max_depth": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
}
THRESHOLD = 0.50
MODEL_NAMES = (
    "physics_rf",
    "physics_local_field_rf",
    "physics_local_field_logistic",
)


def _base_delta_eps(base: str) -> float:
    return (EPS[base]["DNA"] - EPS[base]["RNA"]) / 2.0


def _is_middle_of_homopolymer(seq: str, index: int) -> bool:
    return (
        0 < index < len(seq) - 1
        and seq[index - 1] == seq[index] == seq[index + 1]
    )


def _dimer_in_homopolymer_run(seq: str, index: int) -> bool:
    left, right = seq[index], seq[index + 1]
    if left != right:
        return False
    return (
        (index > 0 and seq[index - 1] == left)
        or (index + 2 < len(seq) and seq[index + 2] == left)
    )


def local_physical_components(sequence: str) -> np.ndarray:
    """Return one raw three-component physical vector per dimer.

    The first component is the mean PLL differential of the two bases in the
    dimer.  The second and third components are the DNA stacking magnitude and
    RNA-minus-DNA stacking contrast of that dimer.  The same fixed
    homopolymer multipliers as the canonical global features are retained.
    """

    seq = normalize_sequence(sequence)
    if len(seq) < 2:
        return np.zeros((0, 3), dtype=np.float64)

    rows: list[list[float]] = []
    for index in range(len(seq) - 1):
        left, right = seq[index], seq[index + 1]
        dimer = seq[index : index + 2]
        left_multiplier = 1.75 if _is_middle_of_homopolymer(seq, index) else 1.0
        right_multiplier = (
            1.75 if _is_middle_of_homopolymer(seq, index + 1) else 1.0
        )
        stack_multiplier = 1.50 if _dimer_in_homopolymer_run(seq, index) else 1.0
        pll = 0.5 * (
            _base_delta_eps(left) * left_multiplier
            + _base_delta_eps(right) * right_multiplier
        )
        dna_stack = abs(STACK[dimer]["DNA"]) * stack_multiplier
        stack_contrast = (
            STACK[dimer]["RNA"] - STACK[dimer]["DNA"]
        ) * stack_multiplier
        rows.append([pll, dna_stack, stack_contrast])
    return np.asarray(rows, dtype=np.float64)


@dataclass(frozen=True)
class LocalPhysicalField:
    """Training-fold standardization for the local physical field."""

    location: np.ndarray
    scale: np.ndarray

    def local_field(self, sequence: str) -> np.ndarray:
        raw = local_physical_components(sequence)
        if len(raw) == 0:
            return np.zeros(0, dtype=np.float64)
        standardized = (raw - self.location) / self.scale
        # Equal weights are intentional: all three terms are literature-based
        # physical coordinates, and no label-derived motif weight is injected.
        return standardized.mean(axis=1)

    def descriptors(self, sequence: str) -> dict[str, float]:
        field = self.local_field(sequence)
        if len(field) == 0:
            return {
                "Phi_adj": 0.0,
                "Phi_conflict": 0.0,
                "field_mean": 0.0,
                "field_sd": 0.0,
                "field_min": 0.0,
                "negative_field_fraction": 0.0,
            }
        return {
            "Phi_adj": float(np.mean(field[:-1] * field[1:]))
            if len(field) > 1
            else 0.0,
            "Phi_conflict": float(
                np.sum(np.maximum(-field, 0.0)) / np.sqrt(len(field))
            ),
            "field_mean": float(np.mean(field)),
            "field_sd": float(np.std(field)),
            "field_min": float(np.min(field)),
            "negative_field_fraction": float(np.mean(field < 0.0)),
        }

    def descriptor_matrix(self, sequences: np.ndarray) -> np.ndarray:
        return np.asarray(
            [
                [item["Phi_adj"], item["Phi_conflict"]]
                for item in (self.descriptors(sequence) for sequence in sequences)
            ],
            dtype=np.float64,
        )


def fit_local_physical_field(sequences: np.ndarray) -> LocalPhysicalField:
    """Fit only the unsupervised physical scaling on a training split."""

    components = [local_physical_components(sequence) for sequence in sequences]
    nonempty = [item for item in components if len(item)]
    if not nonempty:
        raise ValueError("No non-empty sequences supplied")
    values = np.vstack(nonempty)
    location = values.mean(axis=0)
    scale = values.std(axis=0)
    scale = np.where(scale > 1.0e-12, scale, 1.0)
    return LocalPhysicalField(location=location, scale=scale)


def _split_iterator(labels: np.ndarray, groups: np.ndarray, scheme: str):
    if scheme == "family_grouped":
        for repeat in range(5):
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
        n_repeats=5,
        random_state=42,
    )
    for split_index, (train, validation) in enumerate(
        splitter.split(np.zeros(len(labels)), labels)
    ):
        yield split_index // 5, split_index % 5, train, validation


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


def _fit_probability(model_name: str, train_x: np.ndarray, labels: np.ndarray):
    if model_name == "physics_local_field_logistic":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=2000,
                random_state=20260714,
            ),
        ).fit(train_x, labels)
    return RandomForestClassifier(
        random_state=20260714,
        **RF_KWARGS,
    ).fit(train_x, labels)


def evaluate_cv(frame: pd.DataFrame, scheme: str) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, object]] = []

    for repeat, fold, train, validation in _split_iterator(labels, groups, scheme):
        field = fit_local_physical_field(sequences[train])
        train_context = field.descriptor_matrix(sequences[train])
        validation_context = field.descriptor_matrix(sequences[validation])
        train_inputs = {
            "physics_rf": physics[train],
            "physics_local_field_rf": np.column_stack(
                [physics[train], train_context]
            ),
            "physics_local_field_logistic": np.column_stack(
                [physics[train], train_context]
            ),
        }
        validation_inputs = {
            "physics_rf": physics[validation],
            "physics_local_field_rf": np.column_stack(
                [physics[validation], validation_context]
            ),
            "physics_local_field_logistic": np.column_stack(
                [physics[validation], validation_context]
            ),
        }
        for model_index, model_name in enumerate(MODEL_NAMES):
            model = _fit_probability(model_name, train_inputs[model_name], labels[train])
            probabilities = model.predict_proba(validation_inputs[model_name])[:, 1]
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
                        "Phi_adj": float(validation_context[local_index, 0]),
                        "Phi_conflict": float(validation_context[local_index, 1]),
                    }
                )
    return pd.DataFrame(rows)


def build_comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in predictions.groupby(
        ["cv_scheme", "model"], sort=False
    ):
        rows.append(
            {
                "cv_scheme": scheme,
                "model": model_name,
                **_metrics(
                    group["label"].to_numpy(dtype=int),
                    group["probability"].to_numpy(dtype=float),
                ),
                "n_predictions": int(len(group)),
            }
        )
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def frozen_external_predictions(
    training: pd.DataFrame,
    external: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external_sequences = external["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external_sequences)
    field = fit_local_physical_field(sequences)
    context = field.descriptor_matrix(sequences)
    external_context = field.descriptor_matrix(external_sequences)
    rows: list[dict[str, object]] = []
    for model_name in MODEL_NAMES:
        train_x = (
            physics
            if model_name == "physics_rf"
            else np.column_stack([physics, context])
        )
        external_x = (
            external_physics
            if model_name == "physics_rf"
            else np.column_stack([external_physics, external_context])
        )
        model = _fit_probability(model_name, train_x, labels)
        probabilities = model.predict_proba(external_x)[:, 1]
        for index, probability in enumerate(probabilities):
            row = external.iloc[index]
            descriptor = field.descriptors(row["Sequence"])
            rows.append(
                {
                    "model": model_name,
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "Sequence": row["Sequence"],
                    "experimental_label": row["Label"],
                    "probability": float(probability),
                    "phase": (
                        "core-shell" if probability >= THRESHOLD else "single-phase"
                    ),
                    "delta_eps": float(external_physics[index, 0]),
                    "delta_stack": float(external_physics[index, 1]),
                    "stack_mean": float(external_physics[index, 2]),
                    **descriptor,
                }
            )
    profile_rows: list[dict[str, object]] = []
    for _, row in external.iterrows():
        field_values = field.local_field(row["Sequence"])
        raw_values = local_physical_components(row["Sequence"])
        for index, (raw, value) in enumerate(zip(raw_values, field_values)):
            profile_rows.append(
                {
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "Sequence": row["Sequence"],
                    "window_index": index,
                    "trimer_window": row["Sequence"][index : index + 3],
                    "dimer": row["Sequence"][index : index + 2],
                    "pll_local": float(raw[0]),
                    "dna_stack_local": float(raw[1]),
                    "rna_minus_dna_stack_local": float(raw[2]),
                    "u_local": float(value),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(profile_rows)


def main() -> None:
    training = load_training_data()
    cv = pd.concat(
        [
            evaluate_cv(training, "family_grouped"),
            evaluate_cv(training, "repeated_stratified"),
        ],
        ignore_index=True,
    )
    comparison = build_comparison(cv)
    external = load_seg_data()
    external_predictions, external_profiles = frozen_external_predictions(
        training, external
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUTPUT_DIR / "physical_field_cv_predictions.csv", index=False)
    comparison.to_csv(OUTPUT_DIR / "physical_field_model_comparison.csv", index=False)
    external_predictions.to_csv(
        OUTPUT_DIR / "physical_field_external_predictions.csv", index=False
    )
    external_profiles.to_csv(
        OUTPUT_DIR / "physical_field_external_profiles.csv", index=False
    )

    grouped = comparison.loc[comparison["cv_scheme"] == "family_grouped"].set_index(
        "model"
    )
    baseline = grouped.loc["physics_rf"]
    candidates = {}
    for model_name in MODEL_NAMES[1:]:
        candidate = grouped.loc[model_name]
        candidates[model_name] = {
            "balanced_accuracy_gain": float(
                candidate["balanced_accuracy"] - baseline["balanced_accuracy"]
            ),
            "roc_auc_gain": float(candidate["roc_auc"] - baseline["roc_auc"]),
        }
    selection = {
        "selection_basis": "family_grouped_cv_only",
        "baseline": "physics_rf",
        "seg1_seg6_used_for_selection": False,
        "candidate_diagnostics": candidates,
        "interpretation": (
            "Phi_adj and Phi_conflict are sequence-dependent physical-field "
            "descriptors; they are not motif counts or direct trimer features."
        ),
    }
    (OUTPUT_DIR / "physical_field_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )

    print("=== Physical-field model comparison ===")
    print(comparison.to_string(index=False))
    print("\n=== Frozen Seg1-Seg6 predictions ===")
    print(external_predictions.to_string(index=False))


if __name__ == "__main__":
    main()
