"""Low-degree, physically constrained GAM/logistic candidates.

The model is intentionally small.  It keeps the three frozen sequence-level
physics descriptors and replaces a free-form tree response with an explicit
single-peaked interaction window:

    f_drive(H) = H * (2 * H0 - H)

where ``H`` is the harmonic combination of heterotypic and homotypic drives.
The coefficient of this term is constrained to be non-negative, so the
response is highest near ``H0`` and decreases again when the total drive is
too large.  ``C_local_phys`` is an optional signed residual term generated
out-of-fold from local physical windows.

The script uses only the canonical 86-row non-precipitate training table for
model selection.  Seg1-Seg6 and the NARS/GAA examples are scored only after
the model is frozen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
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

from .data import PROJECT_DIR, load_seg_data, load_training_data, sequence_family_groups
from .physical_window import window_features_from_physics
from .physical_window_context import fit_physical_window_context
from .physics import feature_matrix


OUTPUT_DIR = PROJECT_DIR / "outputs"
THRESHOLD = 0.50
H0_QUANTILE = 0.75
CONTEXT_ORDER = 1
RF_KWARGS = {
    "n_estimators": 300,
    "max_depth": 5,
    "class_weight": "balanced",
    "n_jobs": -1,
}


def _balanced_weights(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2).astype(float)
    weights = np.ones(len(labels), dtype=float)
    for cls in (0, 1):
        if counts[cls] > 0:
            weights[labels == cls] = len(labels) / (2.0 * counts[cls])
    return weights


def _harmonic_drive(physics: np.ndarray) -> np.ndarray:
    values = np.asarray(physics, dtype=float)
    heterotypic = np.maximum(values[:, 0], 0.0)
    homotypic = np.maximum(-values[:, 1], 0.0)
    denominator = heterotypic + homotypic
    return np.divide(
        2.0 * heterotypic * homotypic,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )


def h0_from_training(physics: np.ndarray) -> float:
    """Set the window center to the training-set upper quartile of H."""
    return float(np.quantile(_harmonic_drive(physics), H0_QUANTILE))


def gam_features(
    physics: np.ndarray,
    h0: float,
    context: np.ndarray | None = None,
) -> np.ndarray:
    """Return interpretable GAM basis terms.

    ``window_drive`` is an inverted quadratic in the harmonic drive.  It is
    positive around ``h0`` and becomes smaller, or negative, for excessively
    strong drive.  The other two terms retain their original physical labels.
    """
    values = np.asarray(physics, dtype=float)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] < 3:
        raise ValueError("physics must contain delta_eps, delta_stack, stack_mean")
    harmonic = _harmonic_drive(values)
    window_drive = harmonic * (2.0 * float(h0) - harmonic)
    balance = window_features_from_physics(values, h0)[:, 1]
    base = np.column_stack([window_drive, balance, values[:, 2]])
    if context is None:
        return base
    context = np.asarray(context, dtype=float).reshape(-1, 1)
    if len(context) != len(base):
        raise ValueError("context must have one value per sequence")
    return np.column_stack([base, context[:, 0]])


@dataclass
class PhysicalWindowGAM:
    """A low-degree additive model with a non-monotonic drive term."""

    h0: float
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    intercept: float
    regularization: float = 0.05
    has_context: bool = False

    @classmethod
    def fit(
        cls,
        physics: np.ndarray,
        labels: np.ndarray,
        h0: float,
        context: np.ndarray | None = None,
        regularization: float = 0.05,
    ) -> "PhysicalWindowGAM":
        raw = gam_features(physics, h0, context)
        means = raw.mean(axis=0)
        scales = raw.std(axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        design = (raw - means) / scales
        labels = np.asarray(labels, dtype=float)
        if set(np.unique(labels.astype(int))) - {0, 1}:
            raise ValueError("labels must be binary")
        weights = _balanced_weights(labels.astype(int))

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            intercept = parameters[0]
            coefficients = parameters[1:]
            probabilities = expit(intercept + design @ coefficients)
            loss = -np.sum(
                weights
                * (
                    labels * np.log(np.clip(probabilities, 1e-12, 1.0))
                    + (1.0 - labels)
                    * np.log(np.clip(1.0 - probabilities, 1e-12, 1.0))
                )
            ) / len(labels)
            loss += regularization * np.sum(coefficients**2)
            residual = weights * (probabilities - labels) / len(labels)
            gradient = np.concatenate(
                [
                    [np.sum(residual)],
                    design.T @ residual + 2.0 * regularization * coefficients,
                ]
            )
            return float(loss), gradient

        # window_drive, balance, and stack_mean are positive physical drives.
        # The optional local context term is deliberately signed: it may either
        # promote or suppress core-shell formation.
        bounds = [(None, None), (0.0, None), (0.0, None), (0.0, None)]
        if context is not None:
            bounds.append((None, None))
        initial = np.zeros(1 + design.shape[1], dtype=float)
        initial[0] = float(np.log(labels.mean() / (1.0 - labels.mean())))
        result = minimize(
            lambda params: objective(params)[0],
            initial,
            jac=lambda params: objective(params)[1],
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-8},
        )
        if not result.success:
            raise RuntimeError(f"GAM optimization failed: {result.message}")
        return cls(
            h0=float(h0),
            means=means.astype(float),
            scales=scales.astype(float),
            coefficients=result.x[1:].astype(float),
            intercept=float(result.x[0]),
            regularization=float(regularization),
            has_context=context is not None,
        )

    def transform(
        self,
        physics: np.ndarray,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        if self.has_context and context is None:
            raise ValueError("this model requires context scores")
        if not self.has_context and context is not None:
            raise ValueError("this model was fitted without context")
        raw = gam_features(physics, self.h0, context)
        return (raw - self.means) / self.scales

    def predict_proba(
        self,
        physics: np.ndarray,
        context: np.ndarray | None = None,
    ) -> np.ndarray:
        design = self.transform(physics, context)
        return expit(self.intercept + design @ self.coefficients)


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


def _outer_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    scheme: str,
    repeats: int,
):
    for repeat in range(repeats):
        if scheme == "family_grouped":
            splitter = StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=42 + repeat
            )
            iterator = splitter.split(np.zeros(len(labels)), labels, groups)
        elif scheme == "repeated_stratified":
            splitter = RepeatedStratifiedKFold(
                n_splits=5, n_repeats=1, random_state=42 + repeat
            )
            iterator = splitter.split(np.zeros(len(labels)), labels)
        else:
            raise ValueError(f"unknown CV scheme: {scheme}")
        yield repeat, iterator


def _inner_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    scheme: str,
    seed: int,
):
    if scheme == "family_grouped":
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels, groups))
    splitter = RepeatedStratifiedKFold(n_splits=5, n_repeats=1, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels))


def _oof_context(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    scores = np.zeros(len(sequences), dtype=float)
    seen = np.zeros(len(sequences), dtype=bool)
    for train, validation in splits:
        context = fit_physical_window_context(
            sequences[train], labels[train], order=CONTEXT_ORDER
        )
        scores[validation] = context.score_many(sequences[validation])
        seen[validation] = True
    if not np.all(seen):
        raise RuntimeError("context OOF scores do not cover every training row")
    return scores


def evaluate_cv(frame: pd.DataFrame, scheme: str, repeats: int = 5) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, object]] = []

    for repeat, iterator in _outer_splits(labels, groups, scheme, repeats):
        for fold, (train, validation) in enumerate(iterator):
            local_sequences = sequences[train]
            local_labels = labels[train]
            local_physics = physics[train]
            local_groups = sequence_family_groups(local_sequences)
            inner = _inner_splits(
                local_labels,
                local_groups,
                scheme,
                seed=1000 + repeat * 5 + fold,
            )
            h0 = h0_from_training(local_physics)
            context_train = _oof_context(local_sequences, local_labels, inner)
            fitted_context = fit_physical_window_context(
                local_sequences, local_labels, order=CONTEXT_ORDER
            )
            context_validation = fitted_context.score_many(sequences[validation])

            train_inputs = {
                "physics_window_gam": (local_physics, None),
                "physics_window_gam_context": (local_physics, context_train),
                "physics_rf": (local_physics, None),
                "physics_local_context_rf": (local_physics, context_train),
            }
            validation_inputs = {
                "physics_window_gam": (physics[validation], None),
                "physics_window_gam_context": (physics[validation], context_validation),
                "physics_rf": (physics[validation], None),
                "physics_local_context_rf": (physics[validation], context_validation),
            }
            for model_index, model_name in enumerate(train_inputs):
                train_physics, train_context = train_inputs[model_name]
                val_physics, val_context = validation_inputs[model_name]
                if model_name.startswith("physics_window_gam"):
                    model = PhysicalWindowGAM.fit(
                        train_physics,
                        local_labels,
                        h0=h0,
                        context=train_context,
                    )
                    probabilities = model.predict_proba(val_physics, val_context)
                else:
                    train_x = train_physics
                    val_x = val_physics
                    if train_context is not None:
                        train_x = np.column_stack([train_x, train_context])
                        val_x = np.column_stack([val_x, val_context])
                    model = RandomForestClassifier(
                        random_state=2000 + repeat * 5 + fold + model_index,
                        **RF_KWARGS,
                    )
                    model.fit(train_x, local_labels)
                    probabilities = model.predict_proba(val_x)[:, 1]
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
                            "h0": float(h0),
                            "C_local_phys": float(
                                context_validation[local_validation_index]
                            ),
                        }
                    )
    return pd.DataFrame(rows)


def comparison(predictions: pd.DataFrame) -> pd.DataFrame:
    rows = []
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
            {"ID": "external-nars-m2", "Name": "NARS_M2", "Sequence": "GAAAGAAGCGAATCTGAA", "experimental_label": "No"},
            {"ID": "external-nars-m2-mut", "Name": "NARS_M2_mut", "Sequence": "AGAAAAGAAGCGAATCTGAAA", "experimental_label": "Yes"},
            {"ID": "external-nars-m2-mut2", "Name": "NARS_M2_mut2", "Sequence": "GAAAAGAAGCGAATCTGAAAA", "experimental_label": "No"},
            {"ID": "external-gaa7", "Name": "[GAA]7", "Sequence": "GAAGAAGAAGAAGAAGAAGAA", "experimental_label": "Yes"},
        ]
    )
    seg_output = seg[["ID", "Name", "Sequence"]].copy()
    seg_output["experimental_label"] = seg["Label"].to_numpy()
    return pd.concat([known, seg_output], ignore_index=True)


def fit_frozen_and_score(frame: pd.DataFrame, external: pd.DataFrame) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    context_oof = _oof_context(
        sequences,
        labels,
        _inner_splits(labels, groups, "family_grouped", seed=42),
    )
    context = fit_physical_window_context(sequences, labels, order=CONTEXT_ORDER)
    external_sequences = external["Sequence"].to_numpy()
    external_physics = feature_matrix(external_sequences)
    external_context = context.score_many(external_sequences)
    h0 = h0_from_training(physics)

    # Fit once and score once; keeping the model objects in the dictionary makes
    # the frozen external step explicit and reproducible.
    models = {
        "physics_window_gam": PhysicalWindowGAM.fit(physics, labels, h0=h0),
        "physics_window_gam_context": PhysicalWindowGAM.fit(
            physics, labels, h0=h0, context=context_oof
        ),
    }
    rows = []
    for model_name, model in models.items():
        if model.has_context:
            probabilities = model.predict_proba(external_physics, external_context)
        else:
            probabilities = model.predict_proba(external_physics)
        for index, probability in enumerate(probabilities):
            rows.append(
                {
                    "model": model_name,
                    "ID": external.iloc[index]["ID"],
                    "Name": external.iloc[index]["Name"],
                    "Sequence": external.iloc[index]["Sequence"],
                    "experimental_label": external.iloc[index]["experimental_label"],
                    "probability": float(probability),
                    "phase": "core-shell" if probability >= THRESHOLD else "single-phase",
                    "h0": float(h0),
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
    predictions = pd.concat(
        [
            evaluate_cv(training, "family_grouped", repeats=5),
            evaluate_cv(training, "repeated_stratified", repeats=5),
        ],
        ignore_index=True,
    )
    model_comparison = comparison(predictions)
    external = fit_frozen_and_score(training, _external_records(seg))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OUTPUT_DIR / "physical_window_gam_cv_predictions.csv", index=False)
    model_comparison.to_csv(OUTPUT_DIR / "physical_window_gam_model_comparison.csv", index=False)
    external.to_csv(OUTPUT_DIR / "physical_window_gam_external_predictions.csv", index=False)
    selection = {
        "training_file": "data/sequences_data_fig1_fig4b.csv",
        "n_training": int(len(training)),
        "class_counts": {
            "single_phase": int((training["target"] == 0).sum()),
            "core_shell": int((training["target"] == 1).sum()),
        },
        "h0_quantile": H0_QUANTILE,
        "threshold": THRESHOLD,
        "seg_labels_used_for_selection": False,
        "nars_labels_used_for_selection": False,
        "formula": "logit(P)=beta0+beta1*H*(2*H0-H)+beta2*B+beta3*stack_mean(+beta4*C_local_phys)",
    }
    (OUTPUT_DIR / "physical_window_gam_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    print("=== Model comparison ===")
    print(model_comparison.to_string(index=False))
    print("\n=== Frozen external predictions ===")
    print(external.to_string(index=False))


if __name__ == "__main__":
    main()
