"""Benchmark the frozen-physics contact model and score Seg1-Seg6.

Training uses only the non-precipitate rows in the original
``sequences_data_fig1_fig4b.csv`` table.  The physical contact descriptors are
label-independent and are computed before cross-validation.  Seg1-Seg6 are
loaded only for the final frozen-model score and never influence model choice.
"""

from __future__ import annotations

from pathlib import Path

import joblib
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
from sklearn.model_selection import RepeatedStratifiedKFold

from .physical_contact_features import physical_contact_features
from .physics import delta_eps, delta_stack, stack_mean


ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "sequences_data_fig1_fig4b.csv"
SEG_FILE = ROOT / "sequences_data_fig4c.csv"
OUTPUT_DIR = ROOT / "model_project" / "outputs"
MODEL_FILE = ROOT / "model_project" / "artifacts" / "physical_contact_rf.joblib"


def _physics_features(sequences: pd.Series) -> np.ndarray:
    return np.asarray(
        [
            [delta_eps(seq), delta_stack(seq), stack_mean(seq)]
            for seq in sequences
        ],
        dtype=float,
    )


def _contact_features(sequences: pd.Series) -> np.ndarray:
    return np.asarray(
        [physical_contact_features(seq).as_array() for seq in sequences],
        dtype=float,
    )


def _rf(seed: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _evaluate(y_true: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.50).astype(int)
    return {
        "Accuracy": accuracy_score(y_true, predictions),
        "Balanced_Accuracy": balanced_accuracy_score(y_true, predictions),
        "F1": f1_score(y_true, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y_true, probabilities),
        "PR_AUC": average_precision_score(y_true, probabilities),
        "Brier": brier_score_loss(y_true, probabilities),
    }


def main() -> None:
    train = pd.read_csv(TRAIN_FILE)
    train = train[
        ~train["Label"].astype(str).str.lower().str.startswith("precip")
    ].copy().reset_index(drop=True)
    if len(train) != 86:
        raise ValueError(f"Expected 86 non-precipitate rows, found {len(train)}")
    y = train["Label_binary"].to_numpy(dtype=int)
    physics = _physics_features(train["Sequence"])
    contact = _contact_features(train["Sequence"])

    feature_sets = {
        "Physics_RF": physics,
        "Physics_Contact_RF": np.column_stack([physics, contact]),
    }
    splitter = RepeatedStratifiedKFold(
        n_splits=5,
        n_repeats=5,
        random_state=20260713,
    )

    metric_rows: list[dict[str, float | str]] = []
    oof_rows: list[dict[str, object]] = []
    for model_name, features in feature_sets.items():
        all_probabilities = np.zeros(len(y), dtype=float)
        all_counts = np.zeros(len(y), dtype=int)
        per_repeat: list[dict[str, float]] = []
        for split_index, (tr, va) in enumerate(splitter.split(features, y)):
            model = _rf(seed=1000 + split_index)
            model.fit(features[tr], y[tr])
            probabilities = model.predict_proba(features[va])[:, 1]
            all_probabilities[va] += probabilities
            all_counts[va] += 1
            per_repeat.append(_evaluate(y[va], probabilities))

        mean_oof = all_probabilities / all_counts
        overall = _evaluate(y, mean_oof)
        for metric, value in overall.items():
            metric_rows.append(
                {
                    "model": model_name,
                    "evaluation": "OOF_mean_probability",
                    "metric": metric,
                    "value": value,
                }
            )
        for repeat_index in range(5):
            repeat_values = per_repeat[repeat_index * 5 : (repeat_index + 1) * 5]
            for metric in repeat_values[0]:
                metric_rows.append(
                    {
                        "model": model_name,
                        "evaluation": f"repeat_{repeat_index + 1}_fold_mean",
                        "metric": metric,
                        "value": float(np.mean([row[metric] for row in repeat_values])),
                    }
                )

        for row_index, row in train.iterrows():
            oof_rows.append(
                {
                    "model": model_name,
                    "ID": row["ID"],
                    "Name": row["Name"],
                    "Sequence": row["Sequence"],
                    "Label_binary": int(row["Label_binary"]),
                    "OOF_probability": float(mean_oof[row_index]),
                    "OOF_prediction": int(mean_oof[row_index] >= 0.50),
                }
            )

    # Freeze and fit the selected physical model once on all 86 training rows.
    selected = _rf(seed=20260713)
    selected.fit(feature_sets["Physics_Contact_RF"], y)
    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": selected,
            "feature_names": [
                "delta_eps",
                "delta_stack",
                "stack_mean",
                "E_contact",
                "d_contact",
            ],
            "training_rows": len(train),
            "threshold": 0.50,
        },
        MODEL_FILE,
    )

    seg = pd.read_csv(SEG_FILE)
    seg_physics = _physics_features(seg["Sequence"])
    seg_contact = _contact_features(seg["Sequence"])
    seg_features = np.column_stack([seg_physics, seg_contact])
    seg_probability = selected.predict_proba(seg_features)[:, 1]
    seg_rows = []
    for index, row in seg.iterrows():
        contact_row = physical_contact_features(row["Sequence"])
        seg_rows.append(
            {
                "ID": row["ID"],
                "Name": row["Name"],
                "Sequence": row["Sequence"],
                "Label": row["Label"],
                "Label_binary": row["Label_binary"],
                "probability": float(seg_probability[index]),
                "phase": "Core-shell" if seg_probability[index] >= 0.50 else "Single-phase",
                "delta_eps": float(seg_physics[index, 0]),
                "delta_stack": float(seg_physics[index, 1]),
                "stack_mean": float(seg_physics[index, 2]),
                **contact_row.as_dict(),
            }
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metric_rows).to_csv(
        OUTPUT_DIR / "physical_contact_model_comparison.csv", index=False
    )
    pd.DataFrame(oof_rows).to_csv(
        OUTPUT_DIR / "physical_contact_oof_predictions.csv", index=False
    )
    pd.DataFrame(seg_rows).to_csv(
        OUTPUT_DIR / "seg1_seg6_physical_contact_predictions.csv", index=False
    )

    print("=== OOF mean metrics ===")
    print(
        pd.DataFrame(metric_rows)
        .query("evaluation == 'OOF_mean_probability'")
        .pivot(index="model", columns="metric", values="value")
        .to_string()
    )
    print("\n=== Frozen Seg1-Seg6 scores ===")
    print(pd.DataFrame(seg_rows).to_string(index=False))
    print(f"\nWrote model: {MODEL_FILE}")


if __name__ == "__main__":
    main()
