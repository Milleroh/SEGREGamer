"""Compare small-sample classifiers under leakage-safe family-grouped CV.

This benchmark deliberately uses the same four inputs for every model:
the three predeclared physical descriptors plus a cross-fitted second-order
Markov context score. It is a model-family screen, not a feature search.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Iterator

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import PROJECT_DIR, load_training_data, sequence_family_groups
from .markov import fit_second_order_markov
from .physics import feature_matrix


OUTPUT_PATH = PROJECT_DIR / "outputs" / "shallow_model_benchmark.csv"


def grouped_splits(
    labels: np.ndarray,
    groups: np.ndarray,
    seed: int,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed,
    )
    yield from splitter.split(np.zeros(len(labels)), labels, groups)


def crossfit_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    groups: np.ndarray,
    external_sequences: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Score training sequences out of fold and external sequences by fold mean."""
    oof = np.zeros(len(labels), dtype=np.float64)
    external_scores: list[np.ndarray] = []
    for train_index, validation_index in grouped_splits(labels, groups, seed):
        model = fit_second_order_markov(
            sequences[train_index],
            labels[train_index],
        )
        oof[validation_index] = model.score_many(sequences[validation_index])
        external_scores.append(model.score_many(external_sequences))
    return oof, np.mean(external_scores, axis=0)


def make_models() -> dict[str, object]:
    """Return deliberately low-capacity alternatives appropriate for n=86."""
    return {
        "physics_markov_rf": RandomForestClassifier(
            n_estimators=300,
            max_depth=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "elasticnet_logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                solver="saga",
                l1_ratio=0.5,
                C=0.5,
                class_weight="balanced",
                max_iter=20_000,
                random_state=42,
            ),
        ),
        "shrinkage_lda": make_pipeline(
            StandardScaler(),
            LinearDiscriminantAnalysis(
                solver="lsqr",
                shrinkage="auto",
            ),
        ),
        "rbf_svm": make_pipeline(
            StandardScaler(),
            SVC(
                C=1.0,
                kernel="rbf",
                gamma="scale",
                class_weight="balanced",
                probability=True,
                random_state=42,
            ),
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=5,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "stump_gbdt": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=1,
            min_samples_leaf=4,
            random_state=42,
        ),
        "gaussian_nb": make_pipeline(
            StandardScaler(),
            GaussianNB(),
        ),
    }


def evaluate(repeats: int = 5) -> pd.DataFrame:
    frame = load_training_data()
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)

    predictions: defaultdict[str, np.ndarray] = defaultdict(
        lambda: np.zeros((len(labels), repeats), dtype=np.float64)
    )
    for repeat in range(repeats):
        for fold, (train_index, validation_index) in enumerate(
            grouped_splits(labels, groups, seed=42 + repeat)
        ):
            train_markov, validation_markov = crossfit_markov(
                sequences[train_index],
                labels[train_index],
                groups[train_index],
                sequences[validation_index],
                seed=10_000 + repeat * 100 + fold,
            )
            train_inputs = np.column_stack(
                [physics[train_index], train_markov]
            )
            validation_inputs = np.column_stack(
                [physics[validation_index], validation_markov]
            )
            for model_name, model in make_models().items():
                model.fit(train_inputs, labels[train_index])
                predictions[model_name][validation_index, repeat] = (
                    model.predict_proba(validation_inputs)[:, 1]
                )

    rows: list[dict[str, float | int | str]] = []
    for model_name, values in predictions.items():
        probability = values.mean(axis=1)
        prediction = (probability >= 0.5).astype(int)
        rows.append(
            {
                "model": model_name,
                "n_sequences": len(labels),
                "n_family_groups": len(np.unique(groups)),
                "n_negative": int((labels == 0).sum()),
                "n_positive": int((labels == 1).sum()),
                "accuracy": float(accuracy_score(labels, prediction)),
                "balanced_accuracy": float(
                    balanced_accuracy_score(labels, prediction)
                ),
                "f1": float(f1_score(labels, prediction)),
                "roc_auc": float(roc_auc_score(labels, probability)),
                "pr_auc": float(
                    average_precision_score(labels, probability)
                ),
                "brier": float(brier_score_loss(labels, probability)),
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["balanced_accuracy", "roc_auc"],
        ascending=False,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    result = evaluate(repeats=args.repeats)
    result.to_csv(OUTPUT_PATH, index=False)
    print(result.to_string(index=False))
    print(f"\nWrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
