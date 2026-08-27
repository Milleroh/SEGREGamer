"""Optimize the interpretable sticker/spacer grammar without using Seg1-Seg6.

The optimization is deliberately staged:

1. compare hard Brown-energy S/W cutoffs;
2. compare continuous Brown-weighted transitions;
3. tune a small RF grid using the selected grammar representation;
4. fit once on the 86 training sequences and score Seg1-Seg6.

Seg1-Seg6 are read only after all representation and RF choices are frozen.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_seg_data, load_training_data, sequence_family_groups
from .physics import STACK, normalize_sequence, physics_features


OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"


@dataclass(frozen=True)
class GrammarSpec:
    name: str
    threshold: float | None = None
    tau: float | None = None
    kappa: float | None = None


def _energy_values(sequence: str) -> np.ndarray:
    seq = normalize_sequence(sequence)
    if len(seq) < 2:
        return np.zeros(0, dtype=np.float64)
    return np.asarray(
        [abs(STACK[seq[i : i + 2]]["DNA"]) for i in range(len(seq) - 1)],
        dtype=np.float64,
    )


def hard_grammar(sequence: str, threshold: float) -> tuple[float, float]:
    """Return hard PSS/PWW using a Brown DNA stacking cutoff."""
    energies = _energy_values(sequence)
    if len(energies) < 2:
        return 0.0, 0.0
    states = energies >= threshold
    source_s = states[:-1]
    target_s = states[1:]
    source_w = ~source_s
    p_ss = (
        float(np.sum(source_s & target_s) / np.sum(source_s))
        if np.any(source_s)
        else 0.0
    )
    p_ww = (
        float(np.sum(source_w & (~target_s)) / np.sum(source_w))
        if np.any(source_w)
        else 0.0
    )
    return p_ss, p_ww


def soft_grammar(
    sequence: str, tau: float, kappa: float
) -> tuple[float, float]:
    """Return continuous Brown-weighted PSS/PWW.

    ``s_i`` is a continuous sticker membership derived only from the Brown
    DNA stacking magnitude. The transition numerators use adjacent products,
    so a high-energy dimer contributes more to S->S than a borderline one.
    """
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    energies = _energy_values(sequence)
    if len(energies) < 2:
        return 0.0, 0.0
    sticker = 1.0 / (1.0 + np.exp(-(energies - tau) / kappa))
    spacer = 1.0 - sticker
    p_ss = float(
        np.sum(sticker[:-1] * sticker[1:]) / np.sum(sticker[:-1])
    )
    p_ww = float(
        np.sum(spacer[:-1] * spacer[1:]) / np.sum(spacer[:-1])
    )
    return p_ss, p_ww


def grammar_matrix(sequences: list[str], spec: GrammarSpec) -> np.ndarray:
    if spec.name == "hard":
        values = [hard_grammar(sequence, float(spec.threshold)) for sequence in sequences]
    elif spec.name == "soft":
        values = [
            soft_grammar(sequence, float(spec.tau), float(spec.kappa))
            for sequence in sequences
        ]
    else:
        raise ValueError(f"Unknown grammar spec: {spec.name}")
    return np.asarray(values, dtype=np.float64)


def make_rf(params: dict[str, object] | None = None) -> RandomForestClassifier:
    values: dict[str, object] = {
        "n_estimators": 300,
        "max_depth": 5,
        "min_samples_leaf": 1,
        "max_features": "sqrt",
        "class_weight": "balanced",
        "random_state": 42,
        "n_jobs": -1,
    }
    if params:
        values.update(params)
    return RandomForestClassifier(**values)


def metric_row(
    labels: np.ndarray, probabilities: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    predictions = (probabilities >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
    }


def grouped_splits(labels: np.ndarray, groups: np.ndarray, repeats: int = 5):
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        yield from splitter.split(np.zeros(len(labels)), labels, groups)


def evaluate_spec(
    physics: np.ndarray,
    labels: np.ndarray,
    sequences: list[str],
    groups: np.ndarray,
    spec: GrammarSpec,
    params: dict[str, object] | None = None,
    repeats: int = 5,
) -> tuple[dict[str, float], pd.DataFrame]:
    grammar = grammar_matrix(sequences, spec)
    features = np.column_stack([physics, grammar])
    probabilities = np.zeros((len(labels), repeats), dtype=np.float64)
    rows: list[dict[str, object]] = []
    for split_index, (train, validation) in enumerate(
        grouped_splits(labels, groups, repeats=repeats)
    ):
        repeat, fold = divmod(split_index, 5)
        model = make_rf(params)
        model.fit(features[train], labels[train])
        fold_probability = model.predict_proba(features[validation])[:, 1]
        probabilities[validation, repeat] = fold_probability
        values = metric_row(labels[validation], fold_probability)
        rows.append(
            {
                "grammar": spec.name,
                "threshold": spec.threshold,
                "tau": spec.tau,
                "kappa": spec.kappa,
                "repeat": repeat,
                "fold": fold,
                **values,
            }
        )

    mean_probability = probabilities.mean(axis=1)
    summary = metric_row(labels, mean_probability)
    summary["fold_balanced_accuracy_mean"] = float(
        np.mean([row["balanced_accuracy"] for row in rows])
    )
    summary["fold_balanced_accuracy_sd"] = float(
        np.std([row["balanced_accuracy"] for row in rows], ddof=1)
    )
    summary["fold_roc_auc_mean"] = float(np.mean([row["roc_auc"] for row in rows]))
    summary["fold_roc_auc_sd"] = float(np.std([row["roc_auc"] for row in rows], ddof=1))
    prediction_frame = pd.DataFrame(
        {
            "sample_index": np.arange(len(labels)),
            "label": labels,
            "probability_mean": mean_probability,
            "probability_sd": probabilities.std(axis=1, ddof=1),
        }
    )
    return summary, prediction_frame


def select_by_cv(results: pd.DataFrame) -> pd.Series:
    """Choose by grouped-CV BA, then ROC-AUC, then Brier score."""
    return results.sort_values(
        ["fold_balanced_accuracy_mean", "fold_roc_auc_mean", "brier"],
        ascending=[False, False, True],
    ).iloc[0]


def main() -> None:
    train = load_training_data()
    sequences = train["Sequence"].tolist()
    labels = train["target"].to_numpy(dtype=int)
    groups = sequence_family_groups(sequences, threshold=0.90)
    physics = np.asarray([physics_features(sequence) for sequence in sequences])

    # Stage 1: only hard cutoffs induced by Brown energy levels are tested.
    hard_specs = [
        GrammarSpec("hard", threshold=threshold)
        for threshold in (0.80, 0.90, 1.00, 1.275, 1.55, 1.62, 1.66)
    ]
    # Stage 2: a small, physically interpretable continuous transition grid.
    soft_specs = [
        GrammarSpec("soft", tau=tau, kappa=kappa)
        for tau in (0.80, 1.00, 1.20)
        for kappa in (0.10, 0.20, 0.30)
    ]
    specs = hard_specs + soft_specs
    result_rows: list[dict[str, object]] = []
    prediction_frames: list[pd.DataFrame] = []
    for spec in specs:
        summary, predictions = evaluate_spec(
            physics, labels, sequences, groups, spec, repeats=5
        )
        result_rows.append(
            {
                "grammar": spec.name,
                "threshold": spec.threshold,
                "tau": spec.tau,
                "kappa": spec.kappa,
                **summary,
            }
        )
        predictions["grammar"] = spec.name
        predictions["threshold"] = spec.threshold
        predictions["tau"] = spec.tau
        predictions["kappa"] = spec.kappa
        prediction_frames.append(predictions)

    grammar_results = pd.DataFrame(result_rows)
    grammar_results.to_csv(OUTPUT_DIR / "grammar_representation_search.csv", index=False)
    pd.concat(prediction_frames, ignore_index=True).to_csv(
        OUTPUT_DIR / "grammar_representation_cv_predictions.csv", index=False
    )
    selected_grammar = select_by_cv(grammar_results)
    selected_spec = GrammarSpec(
        name=str(selected_grammar["grammar"]),
        threshold=(
            float(selected_grammar["threshold"])
            if pd.notna(selected_grammar["threshold"])
            else None
        ),
        tau=float(selected_grammar["tau"])
        if pd.notna(selected_grammar["tau"])
        else None,
        kappa=float(selected_grammar["kappa"])
        if pd.notna(selected_grammar["kappa"])
        else None,
    )

    # Stage 3: tune only the RF after grammar representation is selected.
    rf_grid: list[dict[str, object]] = []
    for depth in (3, 4, 5):
        for leaf in (1, 2, 3):
            for max_features in ("sqrt", 1.0):
                rf_grid.append(
                    {
                        "max_depth": depth,
                        "min_samples_leaf": leaf,
                        "max_features": max_features,
                    }
                )
    rf_rows: list[dict[str, object]] = []
    for params in rf_grid:
        summary, _ = evaluate_spec(
            physics,
            labels,
            sequences,
            groups,
            selected_spec,
            params=params,
            repeats=5,
        )
        rf_rows.append(
            {
                "grammar": selected_spec.name,
                "threshold": selected_spec.threshold,
                "tau": selected_spec.tau,
                "kappa": selected_spec.kappa,
                **params,
                **summary,
            }
        )
    rf_results = pd.DataFrame(rf_rows)
    rf_results.to_csv(OUTPUT_DIR / "grammar_rf_search.csv", index=False)
    selected_rf = select_by_cv(rf_results)
    rf_params = {
        "max_depth": int(selected_rf["max_depth"]),
        "min_samples_leaf": int(selected_rf["min_samples_leaf"]),
        "max_features": selected_rf["max_features"],
    }

    # Stage 4: freeze exactly once, then score the external Fig4c sequences.
    selected_grammar_matrix = grammar_matrix(sequences, selected_spec)
    final_features = np.column_stack([physics, selected_grammar_matrix])
    final_model = make_rf(rf_params).fit(final_features, labels)
    seg = load_seg_data()
    seg_sequences = seg["Sequence"].tolist()
    seg_physics = np.asarray([physics_features(sequence) for sequence in seg_sequences])
    seg_grammar = grammar_matrix(seg_sequences, selected_spec)
    seg_probability = final_model.predict_proba(
        np.column_stack([seg_physics, seg_grammar])
    )[:, 1]
    seg_output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()
    seg_output["probability"] = seg_probability
    seg_output["phase"] = np.where(seg_probability >= 0.5, "core-shell", "single-phase")
    seg_output["delta_eps"] = seg_physics[:, 0]
    seg_output["delta_stack"] = seg_physics[:, 1]
    seg_output["stack_mean"] = seg_physics[:, 2]
    seg_output["P_SS"] = seg_grammar[:, 0]
    seg_output["P_WW"] = seg_grammar[:, 1]
    seg_output["correct"] = (
        (seg_probability >= 0.5).astype(int) == seg["target"].to_numpy(dtype=int)
    )
    seg_output.to_csv(OUTPUT_DIR / "grammar_optimized_seg_predictions.csv", index=False)

    selection = {
        "training_file": "data/sequences_data_fig1_fig4b.csv",
        "training_rows": int(len(train)),
        "training_labels": {"core_shell": int(labels.sum()), "single_phase": int((1 - labels).sum())},
        "family_group_threshold": 0.90,
        "external_file": "data/sequences_data_fig4c.csv",
        "seg1_seg6_used_for_selection": False,
        "selected_grammar": selected_spec.__dict__,
        "selected_rf": rf_params,
        "selected_grammar_cv": {
            key: float(selected_grammar[key])
            for key in ("fold_balanced_accuracy_mean", "fold_roc_auc_mean", "brier")
        },
        "selected_rf_cv": {
            key: float(selected_rf[key])
            for key in ("fold_balanced_accuracy_mean", "fold_roc_auc_mean", "brier")
        },
        "seg_accuracy": float(seg_output["correct"].mean()),
    }
    (OUTPUT_DIR / "grammar_optimized_selection.json").write_text(
        json.dumps(selection, indent=2), encoding="utf-8"
    )
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
