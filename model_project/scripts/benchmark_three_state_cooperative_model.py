"""Three-state RF benchmark with explicit multivalent sticker synergy.

The historical binary benchmark excludes ``Precipitates`` on purpose.  This
script keeps that workflow untouched and adds an exploratory three-state task:

    No = 0, Yes = 1, Precipitates = 2

The model is deliberately still a frozen-physics RF rather than a claim that
these 17 precipitate rows define a universal liquid-to-solid transition.  The
synergy sweep changes the weight of an arrangement-dependent pair-contact term
in a composite feature; it is a sensitivity analysis, not a measured physical
multiplier.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from .cooperative_sticker import (
    COOPERATIVE_FEATURE_NAMES,
    cooperative_feature_matrix,
    local_sticker_profile,
)
from .data import PROJECT_DIR, load_phase_data, sequence_family_groups
from .physics import PHYSICS_NAMES, feature_matrix
from .sequence_order_features import FEATURE_NAMES as ORDER_FEATURE_NAMES
from .sequence_order_features import sequence_order_feature_matrix


OUTPUT_DIR = PROJECT_DIR / "outputs"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
CLASS_NAMES = ("No", "Yes", "Precipitates")
GAMMAS = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0)
HOTSPOT_THRESHOLDS = (0.50, 0.70)


@dataclass(frozen=True)
class FeatureBundle:
    base: np.ndarray
    cooperative: np.ndarray
    order: np.ndarray
    hotspot: np.ndarray
    hotspot_names: tuple[str, ...]
    labels: tuple[str, ...]

    @property
    def all_features(self) -> np.ndarray:
        return np.column_stack([self.base, self.cooperative, self.order, self.hotspot])

    @property
    def all_names(self) -> tuple[str, ...]:
        return (*self.labels, *COOPERATIVE_FEATURE_NAMES,
                *ORDER_FEATURE_NAMES, *self.hotspot_names)


def _hotspot_summary(sequence: str, threshold: float) -> list[float]:
    """Summarize connected high-sticker sites at one fixed threshold."""
    profile = local_sticker_profile(sequence)
    if len(profile) == 0:
        return [0.0] * 7
    mask = profile >= threshold
    count = int(mask.sum())
    blocks = 0
    max_run = 0
    current = 0
    for value in mask:
        if value:
            current += 1
            if current == 1:
                blocks += 1
            max_run = max(max_run, current)
        else:
            current = 0
    adjacent_pairs = int(np.logical_and(mask[:-1], mask[1:]).sum()) if len(mask) > 1 else 0
    contact = 0.0
    hot_indices = np.flatnonzero(mask)
    for left_idx, left in enumerate(hot_indices):
        for right in hot_indices[left_idx + 1 :]:
            contact += float(
                profile[left] * profile[right] * (int(right - left) ** -1.5)
            )
    return [
        float(count),
        float(count / max(len(profile), 1)),
        float(blocks),
        float(max_run),
        float(adjacent_pairs),
        float(contact),
        float(profile.max()),
    ]


def _feature_bundle(sequences: Iterable[str]) -> FeatureBundle:
    seqs = np.asarray(list(sequences), dtype=object)
    lengths = np.asarray([len(seq) for seq in seqs], dtype=float)[:, None]
    base = np.column_stack([feature_matrix(seqs), lengths])
    cooperative = cooperative_feature_matrix(seqs)
    order = sequence_order_feature_matrix(seqs)
    hotspot_names: list[str] = []
    hotspot_rows: list[list[float]] = []
    for sequence in seqs:
        row: list[float] = []
        for threshold in HOTSPOT_THRESHOLDS:
            row.extend(_hotspot_summary(str(sequence), threshold))
        hotspot_rows.append(row)
    for threshold in HOTSPOT_THRESHOLDS:
        suffix = str(threshold).replace(".", "p")
        hotspot_names.extend(
            [
                f"hotspot_count_{suffix}",
                f"hotspot_density_{suffix}",
                f"hotspot_blocks_{suffix}",
                f"max_hotspot_run_{suffix}",
                f"adjacent_hotspot_pairs_{suffix}",
                f"hotspot_pair_contact_{suffix}",
                f"max_sticker_{suffix}",
            ]
        )
    return FeatureBundle(
        base=base,
        cooperative=cooperative,
        order=order,
        hotspot=np.asarray(hotspot_rows, dtype=float),
        hotspot_names=tuple(hotspot_names),
        labels=(*PHYSICS_NAMES, "length"),
    )


def _rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _zscore_pair_synergy(
    train_sticker_total: np.ndarray,
    valid_sticker_total: np.ndarray,
    train_pair_contact: np.ndarray,
    valid_pair_contact: np.ndarray,
    gamma: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a fold-safe additive + gamma*pair-contact composite.

    Standardizing within the training fold makes ``gamma`` a relative weight,
    not an arbitrary consequence of the different units of the two descriptors.
    """
    def zfit(values: np.ndarray) -> tuple[np.ndarray, float, float]:
        mean = float(values.mean())
        scale = float(values.std())
        return (values - mean) / max(scale, 1e-12), mean, max(scale, 1e-12)

    train_a, mean_a, scale_a = zfit(train_sticker_total)
    train_b, mean_b, scale_b = zfit(train_pair_contact)
    valid_a = (valid_sticker_total - mean_a) / scale_a
    valid_b = (valid_pair_contact - mean_b) / scale_b
    return train_a + gamma * train_b, valid_a + gamma * valid_b


def _model_features(
    bundle: FeatureBundle,
    train_idx: np.ndarray | None = None,
    valid_idx: np.ndarray | None = None,
    gamma: float = 1.0,
    model_name: str = "physics_length_3class_rf",
) -> tuple[np.ndarray, np.ndarray | None, tuple[str, ...]]:
    """Return train/validation feature arrays for one model family."""
    if model_name == "physics_length_3class_rf":
        all_matrix = bundle.base
        return all_matrix if train_idx is None else all_matrix[train_idx], (
            None if valid_idx is None else all_matrix[valid_idx]
        ), tuple(bundle.labels)

    if model_name == "physics_cooperative_3class_rf":
        all_matrix = np.column_stack([bundle.base, bundle.cooperative])
        names = (*bundle.labels, *COOPERATIVE_FEATURE_NAMES)
    elif model_name == "physics_cooperative_order_3class_rf":
        all_matrix = np.column_stack([bundle.base, bundle.cooperative, bundle.order])
        names = (*bundle.labels, *COOPERATIVE_FEATURE_NAMES, *ORDER_FEATURE_NAMES)
    elif model_name == "physics_cooperative_synergy_3class_rf":
        all_matrix = np.column_stack([
            bundle.base,
            bundle.cooperative,
            bundle.order,
            bundle.hotspot,
        ])
        names = bundle.all_names
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    if train_idx is None:
        if model_name != "physics_cooperative_synergy_3class_rf":
            return all_matrix, None, names
        # Full-data fit: use a label-independent standardization over all rows.
        # CV uses the fold-safe branch below.
        synergy, _ = _zscore_pair_synergy(
            bundle.cooperative[:, 0],
            bundle.cooperative[:, 0],
            bundle.cooperative[:, 3],
            bundle.cooperative[:, 3],
            gamma,
        )
        return np.column_stack([all_matrix, synergy]), None, (*names, f"synergy_gamma_{gamma:g}")

    if model_name != "physics_cooperative_synergy_3class_rf":
        return all_matrix[train_idx], all_matrix[valid_idx], names

    train_synergy, valid_synergy = _zscore_pair_synergy(
        bundle.cooperative[train_idx, 0],
        bundle.cooperative[valid_idx, 0],
        bundle.cooperative[train_idx, 3],
        bundle.cooperative[valid_idx, 3],
        gamma,
    )
    return (
        np.column_stack([all_matrix[train_idx], train_synergy]),
        np.column_stack([all_matrix[valid_idx], valid_synergy]),
        (*names, f"synergy_gamma_{gamma:g}"),
    )


def _metrics(y_true: np.ndarray, prediction: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    result = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
        "macro_f1": float(f1_score(y_true, prediction, labels=[0, 1, 2], average="macro", zero_division=0)),
        "no_recall": float(recall_score(y_true, prediction, labels=[0], average=None, zero_division=0)[0]),
        "yes_recall": float(recall_score(y_true, prediction, labels=[1], average=None, zero_division=0)[0]),
        "precipitate_recall": float(recall_score(y_true, prediction, labels=[2], average=None, zero_division=0)[0]),
        "precipitate_precision": float(precision_score(y_true, prediction, labels=[2], average=None, zero_division=0)[0]),
    }
    try:
        result["macro_roc_auc_ovr"] = float(
            roc_auc_score(y_true, probability, labels=[0, 1, 2], multi_class="ovr", average="macro")
        )
    except ValueError:
        result["macro_roc_auc_ovr"] = np.nan
    return result


def evaluate_cv(
    frame: pd.DataFrame,
    model_names: tuple[str, ...],
    gammas: tuple[float, ...] = GAMMAS,
    repeats: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sequences = frame["Sequence"].to_numpy()
    y = frame["phase_target"].to_numpy(dtype=int)
    groups = sequence_family_groups(sequences)
    bundle = _feature_bundle(sequences)
    rows: list[dict[str, object]] = []
    confusion_rows: list[dict[str, object]] = []
    for model_name in model_names:
        current_gammas = gammas if model_name == "physics_cooperative_synergy_3class_rf" else (0.0,)
        for gamma in current_gammas:
            for repeat in range(repeats):
                splitter = StratifiedGroupKFold(5, shuffle=True, random_state=20260714 + repeat)
                for fold, (train_idx, valid_idx) in enumerate(splitter.split(bundle.base, y, groups)):
                    x_train, x_valid, feature_names = _model_features(
                        bundle, train_idx, valid_idx, gamma, model_name
                    )
                    model = _rf(1000 + repeat * 100 + fold)
                    model.fit(x_train, y[train_idx])
                    probability = model.predict_proba(x_valid)
                    prediction = model.classes_[np.argmax(probability, axis=1)]
                    row = {
                        "model": model_name,
                        "gamma": gamma,
                        "repeat": repeat,
                        "fold": fold,
                        "n_train": len(train_idx),
                        "n_validation": len(valid_idx),
                        "validation_no": int(np.sum(y[valid_idx] == 0)),
                        "validation_yes": int(np.sum(y[valid_idx] == 1)),
                        "validation_precipitates": int(np.sum(y[valid_idx] == 2)),
                        "feature_count": len(feature_names),
                        **_metrics(y[valid_idx], prediction, probability),
                    }
                    rows.append(row)
                    cm = confusion_matrix(y[valid_idx], prediction, labels=[0, 1, 2])
                    for true_class in range(3):
                        for predicted_class in range(3):
                            confusion_rows.append({
                                "model": model_name,
                                "gamma": gamma,
                                "repeat": repeat,
                                "fold": fold,
                                "true_class": CLASS_NAMES[true_class],
                                "predicted_class": CLASS_NAMES[predicted_class],
                                "count": int(cm[true_class, predicted_class]),
                            })
    return pd.DataFrame(rows), pd.DataFrame(confusion_rows)


def fit_full_predictions(
    frame: pd.DataFrame,
    model_name: str,
    gamma: float,
) -> tuple[pd.DataFrame, tuple[str, ...], RandomForestClassifier]:
    sequences = frame["Sequence"].to_numpy()
    bundle = _feature_bundle(sequences)
    x_train, _, feature_names = _model_features(bundle, gamma=gamma, model_name=model_name)
    model = _rf(20260714).fit(x_train, frame["phase_target"].to_numpy(dtype=int))
    probability = model.predict_proba(x_train)
    prediction = model.classes_[np.argmax(probability, axis=1)]
    output = frame[["ID", "Name", "Sequence", "Label", "phase_target"]].copy()
    for class_index, class_name in zip(model.classes_, CLASS_NAMES):
        output[f"probability_{class_name}"] = probability[:, int(class_index)]
    output["predicted_phase"] = [CLASS_NAMES[int(value)] for value in prediction]
    output["correct_on_training_fit"] = prediction == output["phase_target"].to_numpy()
    coop = pd.DataFrame(bundle.cooperative, columns=COOPERATIVE_FEATURE_NAMES)
    order = pd.DataFrame(bundle.order, columns=ORDER_FEATURE_NAMES)
    hotspot = pd.DataFrame(bundle.hotspot, columns=bundle.hotspot_names)
    output = pd.concat([output.reset_index(drop=True), coop, order, hotspot], axis=1)
    return output, feature_names, model


def main() -> None:
    frame = load_phase_data()
    model_names = (
        "physics_length_3class_rf",
        "physics_cooperative_3class_rf",
        "physics_cooperative_order_3class_rf",
        "physics_cooperative_synergy_3class_rf",
    )
    cv, confusion = evaluate_cv(frame, model_names=model_names)
    summary = (
        cv.groupby(["model", "gamma"], as_index=False)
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
    best_model = str(best["model"])
    best_gamma = float(best["gamma"])
    predictions, feature_names, model = fit_full_predictions(frame, best_model, best_gamma)
    feature_table = frame[["ID", "Name", "Sequence", "Label", "phase_target"]].copy()
    bundle = _feature_bundle(frame["Sequence"].to_numpy())
    feature_table = pd.concat([
        feature_table.reset_index(drop=True),
        pd.DataFrame(bundle.base, columns=bundle.labels),
        pd.DataFrame(bundle.cooperative, columns=COOPERATIVE_FEATURE_NAMES),
        pd.DataFrame(bundle.order, columns=ORDER_FEATURE_NAMES),
        pd.DataFrame(bundle.hotspot, columns=bundle.hotspot_names),
    ], axis=1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUTPUT_DIR / "three_state_cv_folds.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "three_state_summary.csv", index=False)
    confusion.to_csv(OUTPUT_DIR / "three_state_confusion.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "three_state_predictions.csv", index=False)
    feature_table.to_csv(OUTPUT_DIR / "three_state_feature_table.csv", index=False)
    joblib.dump(
        {"model": model, "feature_names": feature_names, "model_name": best_model, "gamma": best_gamma, "class_names": CLASS_NAMES},
        ARTIFACT_DIR / "three_state_cooperative_rf.joblib",
    )

    print("=== Three-state family-grouped CV summary ===")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.3f}"))
    print("\n=== Selected full-fit model ===")
    print(f"model={best_model}, gamma={best_gamma:g}, features={len(feature_names)}")
    print("\n=== Full-fit rows of special interest ===")
    special = predictions[predictions["Name"].isin([
        "[GAA]7", "[GAA]8", "[AGAA]6", "[GAAGAA]4", "hTERC_M2", "NARS_M2",
    ])]
    print(special[["Name", "Label", "predicted_phase", "probability_No", "probability_Yes", "probability_Precipitates", "sticker_total", "sticker_power", "pair_contact", "hotspot_blocks_0p5", "hotspot_pair_contact_0p5"]].to_string(index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
