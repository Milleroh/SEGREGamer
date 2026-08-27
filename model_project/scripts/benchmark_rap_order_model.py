"""Audit whether RAP plus explicit sequence order separates A-insertion controls.

This script deliberately reports two different quantities:

1. leakage-safe family-grouped CV on the canonical 86-row training set;
2. a paired external audit on the Fig. 4d insertion controls.

The external rows are not used for fitting, so their probabilities are a
stress test rather than a new generalization benchmark.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from .data import DATA_DIR, PROJECT_DIR, load_training_data, sequence_family_groups
from .physics import feature_matrix
from .sequence_order_features import FEATURE_NAMES, sequence_order_feature_matrix

OUTPUT_DIR = PROJECT_DIR / "outputs"
EXTERNAL_PATH = PROJECT_DIR.parent / "data_fig4d_end.csv"
PAIR_SPECS = [
    ("hTERC_M2", "hTERC_M2_mut"),
    ("hTERC_M2", "hTERC_M2_mut2"),
    ("hTERC_M2", "hTERC_M2_mut3"),
    ("NARS_M2", "NARS_M2_mut"),
    ("NARS_M2", "NARS_M2_mut2"),
]


def build_inputs(sequences: np.ndarray, include_order: bool) -> np.ndarray:
    physics = feature_matrix(sequences)
    lengths = np.asarray([len(sequence) for sequence in sequences], dtype=float)[:, None]
    if include_order:
        return np.hstack([physics, lengths, sequence_order_feature_matrix(sequences)])
    return np.hstack([physics, lengths])


def evaluate_cv(frame: pd.DataFrame, repeats: int = 5) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, float | int | str]] = []
    for include_order, model_name in ((False, "physics_length_rf"), (True, "physics_length_rap_order_rf")):
        inputs = build_inputs(sequences, include_order)
        for repeat in range(repeats):
            splitter = StratifiedGroupKFold(5, shuffle=True, random_state=42 + repeat)
            for fold, (train_idx, validation_idx) in enumerate(
                splitter.split(inputs, labels, groups)
            ):
                model = RandomForestClassifier(
                    n_estimators=300,
                    max_depth=5,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=1000 + repeat * 10 + fold,
                    n_jobs=-1,
                )
                model.fit(inputs[train_idx], labels[train_idx])
                probability = model.predict_proba(inputs[validation_idx])[:, 1]
                rows.append(
                    {
                        "model": model_name,
                        "repeat": repeat,
                        "fold": fold,
                        "balanced_accuracy": balanced_accuracy_score(labels[validation_idx], probability >= 0.5),
                        "roc_auc": roc_auc_score(labels[validation_idx], probability),
                    }
                )
    return pd.DataFrame(rows)


def external_audit(train: pd.DataFrame, external: pd.DataFrame) -> pd.DataFrame:
    train_sequences = train["Sequence"].to_numpy()
    train_inputs = build_inputs(train_sequences, include_order=True)
    model = RandomForestClassifier(
        n_estimators=1000,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=20260714,
        n_jobs=-1,
    ).fit(train_inputs, train["target"].to_numpy(dtype=int))
    external_inputs = build_inputs(external["Sequence"].to_numpy(), include_order=True)
    probabilities = model.predict_proba(external_inputs)[:, 1]
    output = external[["ID", "Name", "Sequence", "Label"]].copy()
    output["probability"] = probabilities
    output["phase_at_0.5"] = np.where(probabilities >= 0.5, "Core-shell", "Single-phase")
    features = sequence_order_feature_matrix(external["Sequence"].to_numpy())
    output = pd.concat([output.reset_index(drop=True), pd.DataFrame(features, columns=FEATURE_NAMES)], axis=1)
    return output


def paired_differences(audit: pd.DataFrame) -> pd.DataFrame:
    indexed = audit.set_index("Name")
    rows = []
    for parent, variant in PAIR_SPECS:
        row = {
            "parent": parent,
            "variant": variant,
            "parent_label": indexed.loc[parent, "Label"],
            "variant_label": indexed.loc[variant, "Label"],
            "delta_probability": float(indexed.loc[variant, "probability"] - indexed.loc[parent, "probability"]),
        }
        for name in FEATURE_NAMES:
            row[f"delta_{name}"] = float(indexed.loc[variant, name] - indexed.loc[parent, name])
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    train = load_training_data()
    external = pd.read_csv(EXTERNAL_PATH)
    external["Sequence"] = external["Sequence"].str.upper().str.replace("U", "T", regex=False)
    # The Fig. 4d file contains only the mutants.  Add the two parent rows
    # from the canonical training table so that the paired audit can compare
    # each insertion against its actual parent sequence.  These rows are used
    # only as the parent baseline in the audit; the model is still fit on the
    # full canonical training set as intended.
    parent_names = sorted({parent for parent, _ in PAIR_SPECS})
    parents = train.loc[train["Name"].isin(parent_names), ["ID", "Name", "Sequence", "Label"]]
    external = pd.concat([parents, external[["ID", "Name", "Sequence", "Label"]]], ignore_index=True)
    cv = evaluate_cv(train)
    audit = external_audit(train, external)
    pairs = paired_differences(audit)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    cv.to_csv(OUTPUT_DIR / "rap_order_cv_folds.csv", index=False)
    audit.to_csv(OUTPUT_DIR / "rap_order_external_audit.csv", index=False)
    pairs.to_csv(OUTPUT_DIR / "rap_order_external_pairs.csv", index=False)
    print("=== Family-grouped CV ===")
    print(cv.groupby("model")[["balanced_accuracy", "roc_auc"]].mean().to_string())
    print("\n=== External Fig. 4d audit (train-only fit) ===")
    print(audit[["Name", "Label", "probability", "phase_at_0.5", "rap_A_mass", "rap_GAA_mass", "gaa_first_position", "gaa_last_position", "agaa_count", "gaaa_count", "aaaa_count", "max_A_run"]].to_string(index=False))
    print("\n=== Paired differences ===")
    print(pairs[["parent", "variant", "parent_label", "variant_label", "delta_probability", "delta_rap_A_mass", "delta_rap_GAA_mass", "delta_gaa_first_position", "delta_agaa_count", "delta_gaaa_count", "delta_aaaa_count"]].to_string(index=False))


if __name__ == "__main__":
    main()
