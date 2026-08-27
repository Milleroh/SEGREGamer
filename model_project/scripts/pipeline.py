"""Leakage-safe evaluation, frozen-model fitting, and context interpretation."""

from __future__ import annotations

import json
import pickle
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd
import torch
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

from .data import PROJECT_DIR, load_seg_data, load_training_data, sequence_family_groups
from .neural import (
    ResidualContextCNN,
    SequenceClassifierCNN,
    TrainingConfig,
    context_scores,
    sequence_outputs,
    train_residual_context,
    train_sequence_classifier,
)
from .markov import SecondOrderMarkovContext, fit_second_order_markov
from .physics import (
    GRAMMAR_NAMES,
    PHYSICS_NAMES,
    feature_matrix,
    grammar_features,
    legacy_features,
    normalize_sequence,
    physics_features,
)


OUTPUT_DIR = PROJECT_DIR / "outputs"
ARTIFACT_DIR = PROJECT_DIR / "artifacts"
MODEL_NAMES = (
    "physics_rf",
    "physics_grammar_rf",
    "physics_markov_rf",
    "sequence_cnn",
    "physics_embedding_rf",
    "physics_residual_context_rf",
)


class _BundleUnpickler(pickle.Unpickler):
    """Load artifacts serialized before the package module path was standardized."""

    def find_class(self, module: str, name: str) -> object:
        if module == "scripts" or module.startswith("scripts."):
            legacy_module = module
            module = f"model_project.{module}"
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                return super().find_class(legacy_module, name)
        return super().find_class(module, name)


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _inner_splits(
    labels: np.ndarray,
    seed: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    if groups is None:
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        return list(splitter.split(np.zeros(len(labels)), labels))
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def _outer_splits(
    labels: np.ndarray,
    repeats: int,
    groups: np.ndarray | None = None,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    if groups is None:
        splitter = RepeatedStratifiedKFold(
            n_splits=5, n_repeats=repeats, random_state=42
        )
        for split_index, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels)
        ):
            yield split_index // 5, split_index % 5, train, validation
        return
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        for fold, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            yield repeat, fold, train, validation


def _physics_oof(
    physics: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
) -> np.ndarray:
    probabilities = np.zeros(len(labels), dtype=np.float64)
    for train, validation in splits:
        model = make_rf()
        model.fit(physics[train], labels[train])
        probabilities[validation] = model.predict_proba(physics[validation])[:, 1]
    return probabilities


def _crossfit_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    alpha: float = 1.0,
) -> tuple[np.ndarray, np.ndarray | None, list[SecondOrderMarkovContext]]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    models: list[SecondOrderMarkovContext] = []
    for train, validation in splits:
        model = fit_second_order_markov(
            sequences[train],
            labels[train],
            alpha=alpha,
        )
        oof[validation] = model.score_many(sequences[validation])
        if external_sequences is not None:
            external_scores.append(model.score_many(external_sequences))
        models.append(model)
    external_mean = np.mean(external_scores, axis=0) if external_scores else None
    return oof, external_mean, models


def _crossfit_context(
    sequences: np.ndarray,
    labels: np.ndarray,
    physics: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    seed: int,
    config: TrainingConfig,
) -> tuple[np.ndarray, np.ndarray | None, list[ResidualContextCNN]]:
    oof = np.zeros(len(labels), dtype=np.float64)
    external_predictions: list[np.ndarray] = []
    models: list[ResidualContextCNN] = []
    for fold, (train, validation) in enumerate(splits):
        sub_splits = _inner_splits(
            labels[train],
            seed=seed + 1_000 + fold,
        )
        train_physics_oof = _physics_oof(
            physics[train],
            labels[train],
            sub_splits,
        )
        model = train_residual_context(
            sequences[train],
            labels[train],
            train_physics_oof,
            seed=seed + fold,
            config=config,
        )
        oof[validation] = context_scores(model, sequences[validation])
        if external_sequences is not None:
            external_predictions.append(context_scores(model, external_sequences))
        models.append(model)
    external_mean = (
        np.mean(external_predictions, axis=0) if external_predictions else None
    )
    return oof, external_mean, models


def _crossfit_sequence_cnn(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray,
    seed: int,
    config: TrainingConfig,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    list[SequenceClassifierCNN],
]:
    oof_probabilities = np.zeros(len(labels), dtype=np.float64)
    oof_embeddings = np.zeros((len(labels), 16), dtype=np.float64)
    external_probabilities: list[np.ndarray] = []
    external_embeddings: list[np.ndarray] = []
    models: list[SequenceClassifierCNN] = []
    for fold, (train, validation) in enumerate(splits):
        model = train_sequence_classifier(
            sequences[train],
            labels[train],
            seed=seed + fold,
            config=config,
        )
        probabilities, embeddings = sequence_outputs(model, sequences[validation])
        oof_probabilities[validation] = probabilities
        oof_embeddings[validation] = embeddings
        ext_probabilities, ext_embeddings = sequence_outputs(model, external_sequences)
        external_probabilities.append(ext_probabilities)
        external_embeddings.append(ext_embeddings)
        models.append(model)
    return (
        oof_probabilities,
        oof_embeddings,
        np.mean(external_probabilities, axis=0),
        np.mean(external_embeddings, axis=0),
        models,
    )


def evaluate_models(
    frame: pd.DataFrame,
    repeats: int = 5,
    grouped: bool = False,
    config: TrainingConfig | None = None,
) -> pd.DataFrame:
    config = config or TrainingConfig()
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    legacy = feature_matrix(sequences, include_grammar=True)
    all_groups = sequence_family_groups(sequences) if grouped else None
    rows: list[dict[str, object]] = []
    scheme = "family_grouped" if grouped else "repeated_stratified"

    for repeat, fold, outer_train, outer_validation in _outer_splits(
        labels, repeats, all_groups
    ):
        train_sequences = sequences[outer_train]
        validation_sequences = sequences[outer_validation]
        train_labels = labels[outer_train]
        train_physics = physics[outer_train]
        validation_physics = physics[outer_validation]
        train_groups = all_groups[outer_train] if all_groups is not None else None
        inner = _inner_splits(
            train_labels,
            seed=10_000 + repeat * 100 + fold,
            groups=train_groups,
        )

        physics_model = make_rf()
        physics_model.fit(train_physics, train_labels)
        physics_probability = physics_model.predict_proba(validation_physics)[:, 1]

        grammar_model = make_rf()
        grammar_model.fit(legacy[outer_train], train_labels)
        grammar_probability = grammar_model.predict_proba(
            legacy[outer_validation]
        )[:, 1]

        markov_oof, validation_markov, _ = _crossfit_markov(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
        )
        markov_model = make_rf()
        markov_model.fit(
            np.column_stack([train_physics, markov_oof]), train_labels
        )
        markov_probability = markov_model.predict_proba(
            np.column_stack([validation_physics, validation_markov])
        )[:, 1]

        context_oof, validation_context, _ = _crossfit_context(
            train_sequences,
            train_labels,
            train_physics,
            inner,
            validation_sequences,
            seed=20_000 + repeat * 100 + fold * 10,
            config=config,
        )
        residual_model = make_rf()
        residual_model.fit(
            np.column_stack([train_physics, context_oof]), train_labels
        )
        residual_probability = residual_model.predict_proba(
            np.column_stack([validation_physics, validation_context])
        )[:, 1]

        (
            _,
            sequence_embedding_oof,
            sequence_probability,
            validation_embedding,
            _,
        ) = _crossfit_sequence_cnn(
            train_sequences,
            train_labels,
            inner,
            validation_sequences,
            seed=30_000 + repeat * 100 + fold * 10,
            config=config,
        )
        embedding_model = make_rf()
        embedding_model.fit(
            np.column_stack([train_physics, sequence_embedding_oof]), train_labels
        )
        embedding_probability = embedding_model.predict_proba(
            np.column_stack([validation_physics, validation_embedding])
        )[:, 1]

        probabilities = {
            "physics_rf": physics_probability,
            "physics_grammar_rf": grammar_probability,
            "physics_markov_rf": markov_probability,
            "sequence_cnn": sequence_probability,
            "physics_embedding_rf": embedding_probability,
            "physics_residual_context_rf": residual_probability,
        }
        for local_index, sample_index in enumerate(outer_validation):
            for model_name, values in probabilities.items():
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
                        "probability": float(values[local_index]),
                        "C_ctx": (
                            float(validation_context[local_index])
                            if model_name == "physics_residual_context_rf"
                            else np.nan
                        ),
                        "C_markov": (
                            float(validation_markov[local_index])
                            if model_name == "physics_markov_rf"
                            else np.nan
                        ),
                    }
                )
    return pd.DataFrame(rows)


def aggregate_oof(predictions: pd.DataFrame) -> pd.DataFrame:
    keys = ["cv_scheme", "sample_index", "ID", "Name", "Sequence", "label", "model"]
    return (
        predictions.groupby(keys, as_index=False)
        .agg(
            probability=("probability", "mean"),
            probability_sd=("probability", "std"),
            C_ctx=("C_ctx", "mean"),
            C_markov=("C_markov", "mean"),
            n_predictions=("probability", "size"),
        )
        .sort_values(["cv_scheme", "model", "sample_index"])
    )


def metric_values(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.50).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "f1": f1_score(labels, predictions, zero_division=0),
        "roc_auc": roc_auc_score(labels, probabilities),
        "pr_auc": average_precision_score(labels, probabilities),
        "brier": brier_score_loss(labels, probabilities),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
        "tp": float(tp),
    }


def bootstrap_metrics(
    labels: np.ndarray,
    probabilities: np.ndarray,
    iterations: int = 2000,
    seed: int = 42,
) -> dict[str, tuple[float, float]]:
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = defaultdict(list)
    for _ in range(iterations):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) < 2:
            continue
        values = metric_values(labels[indices], probabilities[indices])
        for name in ("accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc", "brier"):
            samples[name].append(values[name])
    return {
        name: (float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5)))
        for name, values in samples.items()
    }


def build_model_comparison(
    aggregated: pd.DataFrame, bootstrap_iterations: int = 2000
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, model_name), group in aggregated.groupby(["cv_scheme", "model"]):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        values = metric_values(labels, probabilities)
        intervals = bootstrap_metrics(
            labels,
            probabilities,
            iterations=bootstrap_iterations,
            seed=42,
        )
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": model_name,
            **values,
        }
        for metric_name, (lower, upper) in intervals.items():
            row[f"{metric_name}_ci_low"] = lower
            row[f"{metric_name}_ci_high"] = upper
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def adoption_decision(
    comparison: pd.DataFrame,
    aggregated: pd.DataFrame,
    family_groups: np.ndarray,
) -> dict[str, object]:
    standard = comparison.loc[
        comparison["cv_scheme"] == "repeated_stratified"
    ].set_index("model")
    grouped = comparison.loc[comparison["cv_scheme"] == "family_grouped"].set_index(
        "model"
    )
    baseline = standard.loc["physics_grammar_rf"]
    candidate_name = "physics_markov_rf"
    candidate = standard.loc[candidate_name]
    ba_gain = float(candidate["balanced_accuracy"] - baseline["balanced_accuracy"])
    auc_gain = float(candidate["roc_auc"] - baseline["roc_auc"])
    grouped_baseline = grouped.loc["physics_grammar_rf"]
    grouped_candidate = grouped.loc[candidate_name]
    grouped_ba_gain = float(
        grouped_candidate["balanced_accuracy"]
        - grouped_baseline["balanced_accuracy"]
    )
    grouped_auc_gain = float(
        grouped_candidate["roc_auc"] - grouped_baseline["roc_auc"]
    )
    standard_non_degradation = ba_gain >= 0.0 and auc_gain >= 0.0
    # The grouped split is the primary selection criterion because it keeps
    # highly similar sequence families on the same side of each validation
    # split. Markov is adopted only when it clears the predeclared 2-point
    # improvement on both grouped balanced accuracy and grouped ROC-AUC.
    primary_pass = grouped_ba_gain >= 0.02 and grouped_auc_gain >= 0.02
    grouped_drop_ba = float(
        candidate["balanced_accuracy"]
        - grouped_candidate["balanced_accuracy"]
    )
    grouped_drop_auc = float(
        candidate["roc_auc"] - grouped_candidate["roc_auc"]
    )
    grouped_pass = grouped_drop_ba <= 0.02 and grouped_drop_auc <= 0.02

    standard_rows = aggregated.loc[
        (aggregated["cv_scheme"] == "repeated_stratified")
        & aggregated["model"].isin(
            ["physics_grammar_rf", candidate_name]
        )
    ]
    pivot = standard_rows.pivot(
        index="sample_index", columns="model", values="probability"
    )
    labels = (
        standard_rows.drop_duplicates("sample_index")
        .set_index("sample_index")["label"]
        .sort_index()
        .to_numpy(dtype=int)
    )
    pivot = pivot.sort_index()
    driving_metric = "balanced_accuracy" if ba_gain >= auc_gain else "roc_auc"
    leave_family_gains = []
    for family in np.unique(family_groups):
        keep = family_groups != family
        baseline_metrics = metric_values(
            labels[keep], pivot["physics_grammar_rf"].to_numpy()[keep]
        )
        candidate_metrics = metric_values(
            labels[keep], pivot[candidate_name].to_numpy()[keep]
        )
        leave_family_gains.append(
            candidate_metrics[driving_metric] - baseline_metrics[driving_metric]
        )
    family_robustness = min(leave_family_gains) >= 0.01
    adopted = bool(primary_pass and standard_non_degradation and grouped_pass)
    return {
        "adopted": adopted,
        "candidate_model": candidate_name,
        "selected_model": candidate_name if adopted else "physics_grammar_rf",
        "selection_basis": "family_grouped_cv",
        "balanced_accuracy_gain": ba_gain,
        "roc_auc_gain": auc_gain,
        "grouped_balanced_accuracy_gain": grouped_ba_gain,
        "grouped_roc_auc_gain": grouped_auc_gain,
        "grouped_balanced_accuracy_drop": grouped_drop_ba,
        "grouped_roc_auc_drop": grouped_drop_auc,
        "minimum_leave_one_family_gain": float(min(leave_family_gains)),
        "primary_metric_pass": bool(primary_pass),
        "standard_non_degradation_pass": bool(standard_non_degradation),
        "grouped_cv_pass": bool(grouped_pass),
        "family_robustness_diagnostic_pass": bool(family_robustness),
    }


def fit_frozen_models(
    frame: pd.DataFrame,
    selected_model: str,
    config: TrainingConfig | None = None,
) -> dict[str, object]:
    config = config or TrainingConfig()
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    legacy = feature_matrix(sequences, include_grammar=True)
    inner = _inner_splits(labels, seed=91_001)
    physics_oof = _physics_oof(physics, labels, inner)
    context_oof, _, context_models = _crossfit_context(
        sequences,
        labels,
        physics,
        inner,
        external_sequences=None,
        seed=92_001,
        config=config,
    )
    markov_oof, _, markov_cv_models = _crossfit_markov(
        sequences,
        labels,
        inner,
        external_sequences=None,
    )
    markov_context_model = fit_second_order_markov(sequences, labels)
    physics_model = make_rf().fit(physics, labels)
    grammar_model = make_rf().fit(legacy, labels)
    grammar_cv_models = [
        make_rf().fit(legacy[train], labels[train]) for train, _ in inner
    ]
    residual_model = make_rf().fit(
        np.column_stack([physics, context_oof]), labels
    )
    markov_model = make_rf().fit(
        np.column_stack([physics, markov_oof]), labels
    )
    return {
        "selected_model": selected_model,
        "physics_model": physics_model,
        "grammar_model": grammar_model,
        "grammar_cv_models": grammar_cv_models,
        "residual_model": residual_model,
        "markov_model": markov_model,
        "markov_context_model": markov_context_model,
        "markov_cv_models": markov_cv_models,
        "markov_oof": markov_oof,
        "context_models": context_models,
        "context_oof": context_oof,
        "physics_oof": physics_oof,
        "feature_min": physics.min(axis=0),
        "feature_max": physics.max(axis=0),
        "training_sequences": sequences.tolist(),
        "training_ids": frame["ID"].tolist(),
        "training_names": frame["Name"].tolist(),
        "config": asdict(config),
    }


def predict_with_bundle(
    bundle: dict[str, object], sequences: Iterable[str]
) -> pd.DataFrame:
    normalized = np.asarray([normalize_sequence(sequence) for sequence in sequences])
    physics = feature_matrix(normalized)
    legacy = feature_matrix(normalized, include_grammar=True)
    context_by_model = np.vstack(
        [context_scores(model, normalized) for model in bundle["context_models"]]
    )
    mean_context = context_by_model.mean(axis=0)
    markov_context = bundle["markov_context_model"].score_many(normalized)
    residual_features = np.column_stack([physics, mean_context])
    residual_probability = bundle["residual_model"].predict_proba(residual_features)[
        :, 1
    ]
    grammar_probability = bundle["grammar_model"].predict_proba(legacy)[:, 1]
    markov_probability = bundle["markov_model"].predict_proba(
        np.column_stack([physics, markov_context])
    )[:, 1]
    markov_fold_probability = np.vstack(
        [
            bundle["markov_model"]
            .predict_proba(
                np.column_stack([physics, model.score_many(normalized)])
            )[:, 1]
            for model in bundle.get(
                "markov_cv_models", [bundle["markov_context_model"]]
            )
        ]
    )
    grammar_fold_probability = np.vstack(
        [
            model.predict_proba(legacy)[:, 1]
            for model in bundle.get("grammar_cv_models", [bundle["grammar_model"]])
        ]
    )
    physics_probability = bundle["physics_model"].predict_proba(physics)[:, 1]
    residual_fold_probability = np.vstack(
        [
            bundle["residual_model"]
            .predict_proba(np.column_stack([physics, correction]))[:, 1]
            for correction in context_by_model
        ]
    )
    selected_probabilities = {
        "physics_grammar_rf": grammar_probability,
        "physics_markov_rf": markov_probability,
        "physics_residual_context_rf": residual_probability,
    }
    selected_uncertainties = {
        "physics_grammar_rf": grammar_fold_probability.std(axis=0),
        "physics_markov_rf": markov_fold_probability.std(axis=0),
        "physics_residual_context_rf": residual_fold_probability.std(axis=0),
    }
    selected_probability = selected_probabilities[bundle["selected_model"]]
    uncertainty = selected_uncertainties[bundle["selected_model"]]
    return pd.DataFrame(
        {
            "Sequence": normalized,
            "probability": selected_probability,
            "phase": np.where(selected_probability >= 0.50, "core-shell", "single-phase"),
            "delta_eps": physics[:, 0],
            "delta_stack": physics[:, 1],
            "stack_mean": physics[:, 2],
            "C_ctx": mean_context,
            "C_markov": markov_context,
            "uncertainty": uncertainty,
            "physics_probability": physics_probability,
            "grammar_probability": grammar_probability,
            "markov_probability": markov_probability,
            "residual_context_probability": residual_probability,
            "P_SS": legacy[:, 3],
            "P_WW": legacy[:, 4],
        }
    )


def save_bundle(bundle: dict[str, object]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    serializable = dict(bundle)
    context_models = serializable.pop("context_models")
    with (ARTIFACT_DIR / "model_bundle.pkl").open("wb") as handle:
        pickle.dump(serializable, handle)
    torch.save(
        [model.state_dict() for model in context_models],
        ARTIFACT_DIR / "context_cnns.pt",
    )


def load_bundle() -> dict[str, object]:
    with (ARTIFACT_DIR / "model_bundle.pkl").open("rb") as handle:
        bundle = _BundleUnpickler(handle).load()
    states = torch.load(ARTIFACT_DIR / "context_cnns.pt", weights_only=True)
    models = []
    for state in states:
        model = ResidualContextCNN()
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    bundle["context_models"] = models
    if "markov_context_model" not in bundle:
        frame = load_training_data()
        sequences = frame["Sequence"].to_numpy()
        labels = frame["target"].to_numpy(dtype=int)
        physics = feature_matrix(sequences)
        splits = _inner_splits(labels, seed=91_001)
        markov_oof, _, markov_cv_models = _crossfit_markov(
            sequences,
            labels,
            splits,
            external_sequences=None,
        )
        bundle["markov_context_model"] = fit_second_order_markov(
            sequences, labels
        )
        bundle["markov_cv_models"] = markov_cv_models
        bundle["markov_oof"] = markov_oof
        bundle["markov_model"] = make_rf().fit(
            np.column_stack([physics, markov_oof]), labels
        )
    return bundle


def context_correlations(
    frame: pd.DataFrame,
    context_oof: np.ndarray,
    markov_oof: np.ndarray | None = None,
) -> pd.DataFrame:
    rows = []
    for sequence, correction in zip(frame["Sequence"], context_oof):
        de, ds, sm = physics_features(sequence)
        p_ss, p_ww = grammar_features(sequence)
        rows.append(
            {
                "delta_eps": de,
                "delta_stack": ds,
                "stack_mean": sm,
                "P_SS": p_ss,
                "P_WW": p_ww,
                "C_ctx": correction,
            }
        )
    output = pd.DataFrame(rows)
    if markov_oof is not None:
        output["C_markov"] = markov_oof
    return output.corr(method="pearson")


def mutation_attribution(
    bundle: dict[str, object], frame: pd.DataFrame
) -> pd.DataFrame:
    output: list[dict[str, object]] = []
    for _, row in frame.iterrows():
        sequence = row["Sequence"]
        original = float(predict_with_bundle(bundle, [sequence]).iloc[0]["C_ctx"])
        mutated_sequences = []
        metadata = []
        for position, reference in enumerate(sequence):
            for alternate in "ACGT":
                if alternate == reference:
                    continue
                mutated = sequence[:position] + alternate + sequence[position + 1 :]
                mutated_sequences.append(mutated)
                left = max(0, position - 1)
                right = min(len(sequence), position + 2)
                metadata.append((position, reference, alternate, sequence[left:right]))
        predictions = predict_with_bundle(bundle, mutated_sequences)
        for (position, reference, alternate, trimer), correction in zip(
            metadata, predictions["C_ctx"]
        ):
            output.append(
                {
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "Sequence": sequence,
                    "position_1based": position + 1,
                    "reference": reference,
                    "alternate": alternate,
                    "local_context": trimer,
                    "C_ctx_original": original,
                    "C_ctx_mutated": float(correction),
                    "delta_C_ctx": float(correction - original),
                }
            )
    return pd.DataFrame(output)


def trimer_attribution_summary(
    attribution: pd.DataFrame, bootstrap_iterations: int = 2000
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    true_trimers = attribution.loc[
        attribution["local_context"].str.len() == 3
    ].copy()
    for trimer, group in true_trimers.groupby("local_context"):
        values = group["delta_C_ctx"].to_numpy(dtype=float)
        boot = np.asarray(
            [
                np.mean(rng.choice(values, size=len(values), replace=True))
                for _ in range(bootstrap_iterations)
            ]
        )
        rows.append(
            {
                "trimer": trimer,
                "n_mutations": len(values),
                "mean_delta_C_ctx": float(values.mean()),
                "median_delta_C_ctx": float(np.median(values)),
                "ci_low": float(np.percentile(boot, 2.5)),
                "ci_high": float(np.percentile(boot, 97.5)),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_delta_C_ctx", ascending=False)


def selected_trimer_comparison(summary: pd.DataFrame) -> pd.DataFrame:
    """Return the prespecified GA-context comparison used in interpretation."""
    selected = ["AGA", "CGA", "TGA", "GAA"]
    output = summary.loc[summary["trimer"].isin(selected)].copy()
    order = {trimer: index for index, trimer in enumerate(selected)}
    output["comparison_order"] = output["trimer"].map(order)
    return output.sort_values("comparison_order").drop(columns="comparison_order")


def reorder_controls(
    bundle: dict[str, object],
    frame: pd.DataFrame,
    shuffles_per_sequence: int = 500,
    retained_per_sequence: int = 10,
) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    rows = []
    for _, row in frame.iterrows():
        sequence = row["Sequence"]
        original_features = physics_features(sequence)
        original_prediction = predict_with_bundle(bundle, [sequence]).iloc[0]
        accepted: list[str] = []
        seen = {sequence}
        for _ in range(shuffles_per_sequence):
            shuffled = "".join(rng.permutation(list(sequence)))
            if shuffled in seen:
                continue
            seen.add(shuffled)
            features = physics_features(shuffled)
            if (
                abs(features[0] - original_features[0]) <= 0.30
                and abs(features[1] - original_features[1]) <= 0.50
                and abs(features[2] - original_features[2]) <= 0.03
            ):
                accepted.append(shuffled)
            if len(accepted) >= retained_per_sequence:
                break
        if not accepted:
            continue
        predictions = predict_with_bundle(bundle, accepted)
        for _, prediction in predictions.iterrows():
            rows.append(
                {
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "original_sequence": sequence,
                    "reordered_sequence": prediction["Sequence"],
                    "original_C_ctx": original_prediction["C_ctx"],
                    "reordered_C_ctx": prediction["C_ctx"],
                    "delta_C_ctx": prediction["C_ctx"] - original_prediction["C_ctx"],
                    "delta_eps_difference": prediction["delta_eps"]
                    - original_prediction["delta_eps"],
                    "delta_stack_difference": prediction["delta_stack"]
                    - original_prediction["delta_stack"],
                    "stack_mean_difference": prediction["stack_mean"]
                    - original_prediction["stack_mean"],
                }
            )
    return pd.DataFrame(rows)


def seg_context_map(bundle: dict[str, object], seg_frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, row in seg_frame.iterrows():
        sequence = row["Sequence"]
        original = predict_with_bundle(bundle, [sequence]).iloc[0]
        mutated_sequences = []
        metadata = []
        for position, reference in enumerate(sequence):
            for alternate in "ACGT":
                if alternate == reference:
                    continue
                mutated_sequences.append(
                    sequence[:position] + alternate + sequence[position + 1 :]
                )
                metadata.append((position, reference, alternate))
        predictions = predict_with_bundle(bundle, mutated_sequences)
        by_position: dict[int, list[float]] = defaultdict(list)
        for (position, _, _), correction in zip(metadata, predictions["C_ctx"]):
            by_position[position].append(float(correction - original["C_ctx"]))
        for position, reference in enumerate(sequence):
            effects = by_position[position]
            rows.append(
                {
                    "Name": row["Name"],
                    "Sequence": sequence,
                    "experimental_label": row["Label"],
                    "position_1based": position + 1,
                    "base": reference,
                    "C_ctx": original["C_ctx"],
                    "mean_mutation_delta_C_ctx": float(np.mean(effects)),
                    "max_abs_mutation_delta_C_ctx": float(
                        effects[int(np.argmax(np.abs(effects)))]
                    ),
                }
            )
    return pd.DataFrame(rows)


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
