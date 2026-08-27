"""Score the six-sequence SEGREGamer demonstration dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .data import PROJECT_DIR
from .pipeline import load_bundle, predict_with_bundle


DEFAULT_INPUT = PROJECT_DIR / "data" / "sequences_data_fig4c.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help="CSV with Name, Sequence, and Label columns.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("demo_predictions.csv"),
        help="CSV path for the demo predictions.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = pd.read_csv(args.input)
    required = {"Name", "Sequence", "Label"}
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Demo input is missing required columns: {sorted(missing)}")

    predictions = predict_with_bundle(load_bundle(), source["Sequence"])
    result = pd.concat(
        [
            source[["Name", "Sequence", "Label"]].rename(
                columns={"Label": "experimental_label"}
            ),
            predictions.rename(
                columns={"probability": "P_core_shell", "phase": "predicted_phase"}
            ).drop(columns="Sequence"),
        ],
        axis=1,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} predictions to {args.output}")
    print(result[["Name", "experimental_label", "P_core_shell", "predicted_phase"]].to_string(index=False))


if __name__ == "__main__":
    main()
