"""Post-selection local attribution audit for the six mechanistic-panel sequences.

The panel is assumed to have been frozen before this script reads experimental
labels.  SHAP values are calculated for the positive class of the frozen
``physics_markov_rf`` and sum, with the RF baseline, to P(core-shell).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import shap

from .pipeline import OUTPUT_DIR, load_bundle, predict_with_bundle
from .select_external_sequences import DEFAULT_INPUT, THREE_MECHANISTIC_SELECTED_OUTPUT

FEATURES = ("delta_eps", "delta_stack", "stack_mean", "C_markov")
OUTPUT = OUTPUT_DIR / "selected_external_sequences_markov_rf_local_shap.csv"
PAIR_OUTPUT = OUTPUT_DIR / "selected_external_sequences_markov_rf_pair_attribution.csv"


def _positive_class_shap(model, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    explanation = shap.TreeExplainer(model)(values)
    raw_values = np.asarray(explanation.values, dtype=float)
    raw_base = np.asarray(explanation.base_values, dtype=float)
    if raw_values.ndim == 3 and raw_values.shape[-1] == 2:
        shap_values = raw_values[:, :, 1]
        base_values = raw_base[:, 1] if raw_base.ndim == 2 else np.repeat(raw_base[1], len(values))
    elif raw_values.ndim == 3 and raw_values.shape[0] == 2:
        shap_values = raw_values[1]
        base_values = np.repeat(raw_base[1], len(values))
    else:
        shap_values = raw_values
        base_values = raw_base.reshape(-1)
    return np.asarray(shap_values, dtype=float), np.asarray(base_values, dtype=float)


def main() -> None:
    bundle = load_bundle()
    if bundle.get("selected_model") != "physics_markov_rf":
        raise RuntimeError("Frozen selected_model is not physics_markov_rf")

    selected = pd.read_csv(THREE_MECHANISTIC_SELECTED_OUTPUT)
    predictions = predict_with_bundle(bundle, selected["Sequence"].tolist())
    values = predictions[list(FEATURES)].to_numpy(dtype=float)
    shap_values, base_values = _positive_class_shap(bundle["markov_model"], values)

    output = selected[
        [
            "selection_rank",
            "sequence_index",
            "Sequence",
            "clue_name",
            "pair_id",
            "pair_role",
            "length",
        ]
    ].copy()
    for feature_index, feature in enumerate(FEATURES):
        output[feature] = values[:, feature_index]
        output[f"shap_{feature}"] = shap_values[:, feature_index]
    output["rf_baseline_probability"] = base_values
    output["probability_from_shap"] = base_values + shap_values.sum(axis=1)
    output["physics_markov_rf_probability"] = predictions["probability"].to_numpy(dtype=float)
    if not np.allclose(
        output["probability_from_shap"],
        output["physics_markov_rf_probability"],
        atol=1e-8,
    ):
        raise RuntimeError("SHAP values do not reconstruct frozen RF probability")

    labels = pd.read_csv(DEFAULT_INPUT)[["Sequence", "Label_binary"]]
    output = output.merge(labels, on="Sequence", how="left", validate="one_to_one")
    output["predicted_binary"] = (
        output["physics_markov_rf_probability"] >= 0.50
    ).astype(int)
    output["correct"] = output["predicted_binary"].eq(output["Label_binary"])
    output["selection_frozen_before_label_audit"] = True
    output.to_csv(OUTPUT, index=False)

    pair_rows: list[dict[str, object]] = []
    for pair_id, pair in output.groupby("pair_id", sort=False):
        ordered = pair.sort_values("pair_role", key=lambda x: x.map({"lower_endpoint": 0, "higher_endpoint": 1}))
        lower = ordered.iloc[0]
        higher = ordered.iloc[1]
        row: dict[str, object] = {
            "pair_id": pair_id,
            "clue_name": lower["clue_name"],
            "lower_sequence_index": int(lower["sequence_index"]),
            "higher_sequence_index": int(higher["sequence_index"]),
            "probability_change": float(
                higher["physics_markov_rf_probability"]
                - lower["physics_markov_rf_probability"]
            ),
        }
        for feature in FEATURES:
            row[f"feature_change_{feature}"] = float(higher[feature] - lower[feature])
            row[f"shap_change_{feature}"] = float(
                higher[f"shap_{feature}"] - lower[f"shap_{feature}"]
            )
        pair_rows.append(row)
    pd.DataFrame(pair_rows).to_csv(PAIR_OUTPUT, index=False)

    print(f"Local SHAP audit: {OUTPUT}")
    print(f"Pair attribution audit: {PAIR_OUTPUT}")
    print(f"Post-selection accuracy: {int(output['correct'].sum())}/{len(output)}")


if __name__ == "__main__":
    main()
