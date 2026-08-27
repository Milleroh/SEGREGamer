"""Frozen SEGREGamer prediction interface."""

from __future__ import annotations

import argparse
from functools import lru_cache

from .pipeline import load_bundle, predict_with_bundle


@lru_cache(maxsize=1)
def _bundle() -> dict[str, object]:
    return load_bundle()


def predict(sequence: str) -> dict[str, object]:
    """Return phase probability, physics features, context, and uncertainty."""
    row = predict_with_bundle(_bundle(), [sequence]).iloc[0]
    return {
        "sequence": row["Sequence"],
        "probability": float(row["probability"]),
        "phase": row["phase"],
        "delta_eps": float(row["delta_eps"]),
        "delta_stack": float(row["delta_stack"]),
        "stack_mean": float(row["stack_mean"]),
        "C_ctx": float(row["C_ctx"]),
        "C_markov": float(row["C_markov"]),
        "uncertainty": float(row["uncertainty"]),
        "selected_model": _bundle()["selected_model"],
        "P_SS": float(row["P_SS"]),
        "P_WW": float(row["P_WW"]),
        "physics_probability": float(row["physics_probability"]),
        "grammar_probability": float(row["grammar_probability"]),
        "markov_probability": float(row["markov_probability"]),
        "residual_context_probability": float(
            row["residual_context_probability"]
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("sequence")
    args = parser.parse_args()
    result = predict(args.sequence)
    print("Sequence:", result["sequence"])
    print("Selected model:", result["selected_model"])
    print(
        "Physics: delta_eps={delta_eps:.4f} delta_stack={delta_stack:.4f} "
        "stack_mean={stack_mean:.4f}".format(**result)
    )
    print(
        "Context: C_ctx={C_ctx:.4f} C_markov={C_markov:.4f} "
        "P_SS={P_SS:.4f} P_WW={P_WW:.4f}".format(**result)
    )
    print(
        "Model probabilities: physics={physics_probability:.2%} "
        "grammar={grammar_probability:.2%} markov={markov_probability:.2%} "
        "residual_cnn={residual_context_probability:.2%}".format(**result)
    )
    print(
        "Prediction: {phase} P(core-shell)={probability:.2%} "
        "uncertainty={uncertainty:.4f}".format(**result)
    )


if __name__ == "__main__":
    main()
