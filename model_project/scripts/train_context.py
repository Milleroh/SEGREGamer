"""Run the complete context-model evaluation and freeze the selected model."""

from __future__ import annotations

import argparse

from .data import load_seg_data, load_training_data, sequence_family_groups
from .pipeline import (
    OUTPUT_DIR,
    adoption_decision,
    aggregate_oof,
    build_model_comparison,
    context_correlations,
    evaluate_models,
    fit_frozen_models,
    mutation_attribution,
    predict_with_bundle,
    reorder_controls,
    save_bundle,
    seg_context_map,
    selected_trimer_comparison,
    trimer_attribution_summary,
    write_json,
)
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--skip-grouped", action="store_true")
    parser.add_argument("--skip-interpretation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    seg = load_seg_data()

    standard = evaluate_models(training, repeats=args.repeats, grouped=False)
    predictions = [standard]
    if not args.skip_grouped:
        predictions.append(
            evaluate_models(training, repeats=args.repeats, grouped=True)
        )
    else:
        raise ValueError("Grouped CV is required for the frozen-model decision")
    import pandas as pd

    all_predictions = pd.concat(predictions, ignore_index=True)
    all_predictions.to_csv(OUTPUT_DIR / "context_cv_predictions_long.csv", index=False)
    aggregated = aggregate_oof(all_predictions)
    aggregated.to_csv(OUTPUT_DIR / "context_cv_predictions.csv", index=False)
    comparison = build_model_comparison(
        aggregated, bootstrap_iterations=args.bootstrap
    )
    comparison.to_csv(OUTPUT_DIR / "model_comparison.csv", index=False)

    groups = sequence_family_groups(training["Sequence"].to_numpy())
    decision = adoption_decision(comparison, aggregated, groups)
    write_json(OUTPUT_DIR / "model_selection.json", decision)

    bundle = fit_frozen_models(training, decision["selected_model"])
    save_bundle(bundle)

    training_context = predict_with_bundle(bundle, training["Sequence"])
    context_output = training[
        ["ID", "Name", "Sequence", "Label", "target"]
    ].copy()
    context_output = pd.concat(
        [
            context_output.reset_index(drop=True),
            training_context.drop(columns=["Sequence"]).reset_index(drop=True),
        ],
        axis=1,
    )
    context_output["C_ctx_oof"] = bundle["context_oof"]
    context_output["C_markov_oof"] = bundle["markov_oof"]
    context_output["physics_probability_oof"] = bundle["physics_oof"]
    context_output.to_csv(OUTPUT_DIR / "training_context_scores.csv", index=False)

    correlation = context_correlations(
        training,
        bundle["context_oof"],
        bundle["markov_oof"],
    )
    correlation.to_csv(OUTPUT_DIR / "context_correlations.csv")
    pd.DataFrame(bundle["markov_context_model"].trimer_table()).to_csv(
        OUTPUT_DIR / "markov_trimer_scores.csv", index=False
    )

    seg_predictions = predict_with_bundle(bundle, seg["Sequence"])
    seg_output = pd.concat(
        [
            seg[["ID", "Name", "Sequence", "Label", "target"]].reset_index(drop=True),
            seg_predictions.drop(columns=["Sequence"]).reset_index(drop=True),
        ],
        axis=1,
    )
    seg_output["correct"] = (
        (seg_output["probability"] >= 0.50).astype(int) == seg_output["target"]
    )
    seg_output.to_csv(OUTPUT_DIR / "seg1_seg6_predictions.csv", index=False)

    if not args.skip_interpretation:
        attribution = mutation_attribution(bundle, training)
        attribution.to_csv(OUTPUT_DIR / "context_attribution.csv", index=False)
        trimer_summary = trimer_attribution_summary(
            attribution, bootstrap_iterations=args.bootstrap
        )
        trimer_summary.to_csv(
            OUTPUT_DIR / "trimer_context_summary.csv", index=False
        )
        selected_trimer_comparison(trimer_summary).to_csv(
            OUTPUT_DIR / "ga_context_comparison.csv", index=False
        )
        reorder_controls(bundle, training).to_csv(
            OUTPUT_DIR / "reorder_controls.csv", index=False
        )
        seg_context_map(bundle, seg).to_csv(
            OUTPUT_DIR / "seg1_seg6_context_map.csv", index=False
        )

    print("Selected model:", decision["selected_model"])
    print(comparison.to_string(index=False))
    print()
    print(seg_output[["Name", "probability", "phase", "C_ctx", "correct"]].to_string(index=False))


if __name__ == "__main__":
    main()
