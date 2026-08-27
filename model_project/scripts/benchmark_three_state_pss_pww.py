"""Three-state RF benchmark for physical features plus PSS/PWW grammar."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from .data import PROJECT_DIR, load_phase_data, sequence_family_groups
from .physics import feature_matrix, grammar_features

OUTPUT_DIR = PROJECT_DIR / "outputs"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
CLASS_NAMES = ("No", "Yes", "Precipitates")


def _p_ss_p_ww(sequence: str, threshold: float) -> tuple[float, float]:
    """Hard Brown-energy PSS/PWW at an explicit cutoff."""
    from .optimize_grammar_model import hard_grammar

    return hard_grammar(sequence, threshold)


def _features(sequences: np.ndarray, grammar: str, threshold: float) -> tuple[np.ndarray, tuple[str, ...]]:
    physics = feature_matrix(sequences)
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=float)[:, None]
    base = np.column_stack([physics, lengths])
    if grammar == "none":
        return base, ("delta_eps", "delta_stack", "stack_mean", "length")
    if grammar == "canonical":
        values = np.asarray([grammar_features(sequence) for sequence in sequences], dtype=float)
    elif grammar == "hard":
        values = np.asarray([_p_ss_p_ww(sequence, threshold) for sequence in sequences], dtype=float)
    else:
        raise ValueError(grammar)
    return np.column_stack([base, values]), ("delta_eps", "delta_stack", "stack_mean", "length", "P_SS", "P_WW")


def _rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _metrics(y: np.ndarray, pred: np.ndarray, prob: np.ndarray) -> dict[str, float]:
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0)),
        "no_recall": float(recall_score(y, pred, labels=[0], average=None, zero_division=0)[0]),
        "yes_recall": float(recall_score(y, pred, labels=[1], average=None, zero_division=0)[0]),
        "precipitate_recall": float(recall_score(y, pred, labels=[2], average=None, zero_division=0)[0]),
        "precipitate_precision": float(precision_score(y, pred, labels=[2], average=None, zero_division=0)[0]),
    }
    try:
        result["macro_roc_auc_ovr"] = float(
            roc_auc_score(y, prob, labels=[0, 1, 2], multi_class="ovr", average="macro")
        )
    except ValueError:
        result["macro_roc_auc_ovr"] = np.nan
    return result


def evaluate(frame: pd.DataFrame, specs: list[dict[str, object]], repeats: int = 5) -> tuple[pd.DataFrame, pd.DataFrame]:
    sequences = frame["Sequence"].to_numpy()
    y = frame["phase_target"].to_numpy(dtype=int)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, object]] = []
    full_prediction_frames: list[pd.DataFrame] = []
    for spec in specs:
        threshold = spec.get("threshold")
        X, names = _features(sequences, str(spec["grammar"]), 1.0 if threshold is None else float(threshold))
        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=20260714 + repeat)
            for fold, (train_idx, valid_idx) in enumerate(splitter.split(X, y, groups)):
                model = _rf(1000 + repeat * 100 + fold).fit(X[train_idx], y[train_idx])
                probability = model.predict_proba(X[valid_idx])
                prediction = model.classes_[np.argmax(probability, axis=1)]
                rows.append({
                    "model": spec["model"],
                    "grammar": spec["grammar"],
                    "threshold": spec.get("threshold"),
                    "repeat": repeat,
                    "fold": fold,
                    "n_train": len(train_idx),
                    "n_validation": len(valid_idx),
                    "validation_no": int(np.sum(y[valid_idx] == 0)),
                    "validation_yes": int(np.sum(y[valid_idx] == 1)),
                    "validation_precipitates": int(np.sum(y[valid_idx] == 2)),
                    **_metrics(y[valid_idx], prediction, probability),
                })
        # Full-fit audit for this grammar specification.
        model = _rf(20260714).fit(X, y)
        probability = model.predict_proba(X)
        prediction = model.classes_[np.argmax(probability, axis=1)]
        output = frame[["ID", "Name", "Sequence", "Label", "phase_target"]].copy()
        for index, class_name in zip(model.classes_, CLASS_NAMES):
            output[f"probability_{class_name}"] = probability[:, int(index)]
        output["predicted_phase"] = [CLASS_NAMES[int(value)] for value in prediction]
        output["model"] = spec["model"]
        output["grammar"] = spec["grammar"]
        output["threshold"] = spec.get("threshold")
        full_prediction_frames.append(output)
    return pd.DataFrame(rows), pd.concat(full_prediction_frames, ignore_index=True)


def main() -> None:
    frame = load_phase_data()
    specs = [
        {"model": "physics_length_3class_rf", "grammar": "none", "threshold": None},
        {"model": "physics_canonical_p_ss_p_ww_3class_rf", "grammar": "canonical", "threshold": 1.0},
        {"model": "physics_hard_p_ss_p_ww_0p9_3class_rf", "grammar": "hard", "threshold": 0.9},
        {"model": "physics_hard_p_ss_p_ww_1p275_3class_rf", "grammar": "hard", "threshold": 1.275},
    ]
    cv, predictions = evaluate(frame, specs)
    summary = (
        cv.groupby(["model", "grammar", "threshold"], dropna=False, as_index=False)
        .agg(
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
            std_balanced_accuracy=("balanced_accuracy", "std"),
            mean_macro_f1=("macro_f1", "mean"),
            mean_macro_roc_auc_ovr=("macro_roc_auc_ovr", "mean"),
            mean_no_recall=("no_recall", "mean"),
            mean_yes_recall=("yes_recall", "mean"),
            mean_precipitate_recall=("precipitate_recall", "mean"),
            mean_precipitate_precision=("precipitate_precision", "mean"),
        )
        .sort_values("mean_balanced_accuracy", ascending=False)
    )
    best = summary.iloc[0]
    best_name = str(best["model"])
    best_predictions = predictions[predictions["model"] == best_name].copy()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUTPUT_DIR / "three_state_pss_pww_cv_folds.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "three_state_pss_pww_summary.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "three_state_pss_pww_predictions.csv", index=False)
    best_predictions.to_csv(OUTPUT_DIR / "three_state_pss_pww_best_predictions.csv", index=False)
    print("=== Three-state family-grouped CV: physics + PSS/PWW ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\n=== Best full-fit special rows ===")
    print(best_predictions[best_predictions["Name"].isin(["[GAA]7", "[GAA]8", "[AGAA]6", "[GAAGAA]4", "hTERC_M2", "NARS_M2"])][["Name", "Label", "predicted_phase", "probability_No", "probability_Yes", "probability_Precipitates"]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
