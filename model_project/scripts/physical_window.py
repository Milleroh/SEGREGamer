"""Physically constrained, non-monotonic interaction-window models.

This module is deliberately separate from the frozen production pipeline.  It
implements a small logistic model whose terms have a fixed physical meaning:

* ``harmonic_drive`` is the effective strength of the heterotypic and
  homotypic drives acting together;
* ``drive_balance`` is their dimensionless balance;
* ``stack_mean`` is the mean DNA stacking magnitude;
* ``overbinding_penalty`` is zero below a training-derived window boundary and
  grows quadratically above it.

The model is intended for leakage-safe experiments on the 86-row canonical
training set.  It does not use motif counts, GAA counts, gap statistics, or
Fig4c labels.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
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

from .data import PROJECT_DIR, load_training_data, sequence_family_groups
from .physics import feature_matrix


WINDOW_FEATURE_NAMES = (
    "harmonic_drive",
    "drive_balance",
    "stack_mean",
    "overbinding_penalty",
)
Q_CANDIDATES = (0.60, 0.70, 0.80, 0.90)
THRESHOLD_CANDIDATES = (0.45, 0.50, 0.55, 0.60, 0.65)


def window_features_from_physics(
    physics: np.ndarray,
    h0: float,
) -> np.ndarray:
    """Build the four low-dimensional interaction-window descriptors."""
    values = np.asarray(physics, dtype=np.float64)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.shape[1] < 3:
        raise ValueError("physics must contain delta_eps, delta_stack, stack_mean")

    heterotypic = np.maximum(values[:, 0], 0.0)
    homotypic = np.maximum(-values[:, 1], 0.0)
    denominator = heterotypic + homotypic
    harmonic = np.divide(
        2.0 * heterotypic * homotypic,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    balance = np.divide(
        2.0 * np.minimum(heterotypic, homotypic),
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    penalty = np.maximum(harmonic - float(h0), 0.0) ** 2
    return np.column_stack([harmonic, balance, values[:, 2], penalty])


def _balanced_weights(labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(labels, dtype=int)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    weights = np.ones(labels.size, dtype=np.float64)
    for cls in (0, 1):
        if counts[cls] > 0:
            weights[labels == cls] = labels.size / (2.0 * counts[cls])
    return weights


@dataclass
class PhysicalWindowLogistic:
    """Small logistic model with sign-constrained physical terms."""

    h0: float
    means: np.ndarray
    scales: np.ndarray
    coefficients: np.ndarray
    intercept: float
    regularization: float = 0.05

    @classmethod
    def fit(
        cls,
        physics: np.ndarray,
        labels: np.ndarray,
        h0: float,
        regularization: float = 0.05,
    ) -> "PhysicalWindowLogistic":
        raw = window_features_from_physics(physics, h0)
        means = raw.mean(axis=0)
        scales = raw.std(axis=0)
        scales = np.where(scales > 1e-12, scales, 1.0)
        design = (raw - means) / scales
        labels = np.asarray(labels, dtype=np.float64)
        weights = _balanced_weights(labels.astype(int))

        def objective(parameters: np.ndarray) -> tuple[float, np.ndarray]:
            intercept = parameters[0]
            coefficients = parameters[1:]
            eta = intercept + design @ coefficients
            probabilities = expit(eta)
            loss = -np.sum(
                weights
                * (
                    labels * np.log(np.clip(probabilities, 1e-12, 1.0))
                    + (1.0 - labels)
                    * np.log(np.clip(1.0 - probabilities, 1e-12, 1.0))
                )
            ) / labels.size
            loss += regularization * np.sum(coefficients**2)
            residual = weights * (probabilities - labels) / labels.size
            gradient = np.concatenate(
                [
                    [np.sum(residual)],
                    design.T @ residual + 2.0 * regularization * coefficients,
                ]
            )
            return float(loss), gradient

        # The first three terms are positive drives.  The fourth is explicitly
        # a penalty, so its coefficient is constrained to be non-positive.
        bounds = [(None, None), (0.0, None), (0.0, None), (0.0, None), (None, 0.0)]
        initial = np.zeros(5, dtype=np.float64)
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
            raise RuntimeError(f"physical-window optimization failed: {result.message}")
        return cls(
            h0=float(h0),
            means=means,
            scales=scales,
            coefficients=result.x[1:].astype(np.float64),
            intercept=float(result.x[0]),
            regularization=float(regularization),
        )

    def transform(self, physics: np.ndarray) -> np.ndarray:
        raw = window_features_from_physics(physics, self.h0)
        return (raw - self.means) / self.scales

    def predict_proba(self, physics: np.ndarray) -> np.ndarray:
        design = self.transform(physics)
        return expit(self.intercept + design @ self.coefficients)

    def feature_values(self, physics: np.ndarray) -> np.ndarray:
        return window_features_from_physics(physics, self.h0)


def _fit_for_quantile(
    physics: np.ndarray,
    labels: np.ndarray,
    quantile: float,
) -> PhysicalWindowLogistic:
    values = np.asarray(physics, dtype=np.float64)
    heterotypic = np.maximum(values[:, 0], 0.0)
    homotypic = np.maximum(-values[:, 1], 0.0)
    denominator = heterotypic + homotypic
    harmonic_values = np.divide(
        2.0 * heterotypic * homotypic,
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    h0 = float(np.quantile(harmonic_values, quantile))
    return PhysicalWindowLogistic.fit(physics, labels, h0=h0)


def _select_hyperparameters(
    physics: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> tuple[float, float]:
    """Select the window quantile and threshold using only inner folds."""
    candidates: list[tuple[float, float, float, float, float]] = []
    for quantile in Q_CANDIDATES:
        probabilities = np.zeros(labels.size, dtype=np.float64)
        for train, validation in splits:
            model = _fit_for_quantile(physics[train], labels[train], quantile)
            probabilities[validation] = model.predict_proba(physics[validation])
        for threshold in THRESHOLD_CANDIDATES:
            predictions = (probabilities >= threshold).astype(int)
            candidates.append(
                (
                    balanced_accuracy_score(labels, predictions),
                    -abs(threshold - 0.50),
                    -abs(quantile - 0.75),
                    quantile,
                    threshold,
                )
            )
    best = max(candidates)
    return float(best[3]), float(best[4])


def _metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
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
        "threshold": float(threshold),
    }


def evaluate_cv(
    frame: pd.DataFrame,
    scheme: str,
    repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Evaluate with nested CV and return long predictions plus metrics."""
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(list(sequences))
    rows: list[dict[str, object]] = []

    for repeat in range(repeats):
        if scheme == "family_grouped":
            splitter = StratifiedGroupKFold(
                n_splits=5, shuffle=True, random_state=42 + repeat
            )
            split_iterator = splitter.split(np.zeros(len(labels)), labels, groups)
        elif scheme == "repeated_stratified":
            splitter = RepeatedStratifiedKFold(
                n_splits=5, n_repeats=1, random_state=42 + repeat
            )
            split_iterator = splitter.split(np.zeros(len(labels)), labels)
        else:
            raise ValueError(f"unknown CV scheme: {scheme}")

        for fold, (train, validation) in enumerate(split_iterator):
            if scheme == "family_grouped":
                inner_splitter = StratifiedGroupKFold(
                    n_splits=5, shuffle=True, random_state=1000 + repeat * 5 + fold
                )
                inner = list(
                    inner_splitter.split(
                        np.zeros(len(train)), labels[train], groups[train]
                    )
                )
            else:
                inner_splitter = RepeatedStratifiedKFold(
                    n_splits=5, n_repeats=1,
                    random_state=1000 + repeat * 5 + fold,
                )
                inner = list(inner_splitter.split(np.zeros(len(train)), labels[train]))

            quantile, threshold = _select_hyperparameters(
                physics[train], labels[train], inner
            )
            model = _fit_for_quantile(physics[train], labels[train], quantile)
            probabilities = model.predict_proba(physics[validation])
            predictions = (probabilities >= threshold).astype(int)
            for index, probability, prediction in zip(
                validation, probabilities, predictions
            ):
                rows.append(
                    {
                        "cv_scheme": scheme,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(index),
                        "ID": frame.iloc[index]["ID"],
                        "Name": frame.iloc[index]["Name"],
                        "Sequence": frame.iloc[index]["Sequence"],
                        "label": int(labels[index]),
                        "probability": float(probability),
                        "prediction": int(prediction),
                        "threshold": float(threshold),
                        "h0_quantile": float(quantile),
                        "h0": float(model.h0),
                    }
                )

    predictions = pd.DataFrame(rows)
    metric_rows = []
    for scheme_name, group in predictions.groupby("cv_scheme", sort=False):
        metric = _metrics(
            group["label"].to_numpy(dtype=int),
            group["probability"].to_numpy(dtype=float),
            threshold=0.50,
        )
        # The row-level thresholds are selected inside each outer fold.  The
        # metric above is intentionally complemented by a direct prediction
        # metric using those frozen fold thresholds.
        fold_predictions = group["prediction"].to_numpy(dtype=int)
        metric["accuracy"] = float(accuracy_score(group["label"], fold_predictions))
        metric["balanced_accuracy"] = float(
            balanced_accuracy_score(group["label"], fold_predictions)
        )
        metric["f1"] = float(f1_score(group["label"], fold_predictions, zero_division=0))
        metric["cv_scheme"] = scheme_name
        metric_rows.append(metric)
    return predictions, pd.DataFrame(metric_rows)


def fit_frozen_model(
    frame: pd.DataFrame,
    scheme: str = "family_grouped",
) -> tuple[PhysicalWindowLogistic, float, float]:
    """Fit the final model after training-only hyperparameter selection."""
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(list(sequences))
    if scheme == "family_grouped":
        splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        splits = list(splitter.split(np.zeros(len(labels)), labels, groups))
    else:
        splitter = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=1, random_state=42
        )
        splits = list(splitter.split(np.zeros(len(labels)), labels))
    quantile, threshold = _select_hyperparameters(physics, labels, splits)
    return _fit_for_quantile(physics, labels, quantile), threshold, quantile


def score_external(
    model: PhysicalWindowLogistic,
    threshold: float,
    records: Iterable[dict[str, object]],
) -> pd.DataFrame:
    records = list(records)
    sequences = np.asarray([str(record["Sequence"]) for record in records])
    physics = feature_matrix(sequences)
    probabilities = model.predict_proba(physics)
    values = model.feature_values(physics)
    output = pd.DataFrame(records)
    for index, name in enumerate(WINDOW_FEATURE_NAMES):
        output[name] = values[:, index]
    output["probability"] = probabilities
    output["threshold"] = threshold
    output["phase"] = np.where(probabilities >= threshold, "core-shell", "single-phase")
    return output


def external_records() -> list[dict[str, object]]:
    """Known sequences used only after the model is frozen."""
    return [
        {
            "Name": "NARS_M2",
            "Sequence": "GAAAGAAGCGAATCTGAA",
            "experimental_label": "No",
        },
        {
            "Name": "NARS_M2_mut",
            "Sequence": "AGAAAAGAAGCGAATCTGAAA",
            "experimental_label": "Yes",
        },
        {
            "Name": "NARS_M2_mut2",
            "Sequence": "GAAAAGAAGCGAATCTGAAAA",
            "experimental_label": "No",
        },
        {
            "Name": "[GAA]7",
            "Sequence": "GAAGAAGAAGAAGAAGAAGAA",
            "experimental_label": "Yes",
        },
    ]


def run_experiment(repeats: int = 5) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    training = load_training_data()
    cv_frames = []
    metric_frames = []
    for scheme in ("family_grouped", "repeated_stratified"):
        predictions, metrics = evaluate_cv(training, scheme, repeats=repeats)
        cv_frames.append(predictions)
        metric_frames.append(metrics)
    cv = pd.concat(cv_frames, ignore_index=True)
    metrics = pd.concat(metric_frames, ignore_index=True)
    model, threshold, quantile = fit_frozen_model(training, "family_grouped")
    external = score_external(model, threshold, external_records())
    external["h0_quantile"] = quantile
    return cv, metrics, external


def main() -> None:
    cv, metrics, external = run_experiment()
    output_dir = PROJECT_DIR / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    cv.to_csv(output_dir / "physical_window_cv_predictions.csv", index=False)
    metrics.to_csv(output_dir / "physical_window_model_comparison.csv", index=False)
    external.to_csv(output_dir / "physical_window_external_predictions.csv", index=False)
    print(metrics.to_string(index=False))
    print("\nFrozen external predictions:")
    print(external.to_string(index=False))


if __name__ == "__main__":
    main()
