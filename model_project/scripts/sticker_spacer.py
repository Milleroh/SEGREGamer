"""Canonical sticker/spacer utilities and descriptive report."""

from __future__ import annotations

from itertools import groupby

import pandas as pd

from .data import load_training_data
from .physics import sticker_pattern


def analyze_pattern(sequence: str) -> dict[str, float]:
    pattern = sticker_pattern(sequence)
    if not pattern:
        return {
            "sticker_density": 0.0,
            "sticker_blocks": 0.0,
            "mean_sticker_block": 0.0,
            "max_sticker_block": 0.0,
        }
    blocks = [
        len(list(items))
        for state, items in groupby(pattern)
        if state == "S"
    ]
    return {
        "sticker_density": pattern.count("S") / len(pattern),
        "sticker_blocks": float(len(blocks)),
        "mean_sticker_block": sum(blocks) / len(blocks) if blocks else 0.0,
        "max_sticker_block": float(max(blocks, default=0)),
    }


def main() -> None:
    frame = load_training_data()
    values = pd.DataFrame(
        [analyze_pattern(sequence) for sequence in frame["Sequence"]]
    )
    values["Label"] = frame["Label"].to_numpy()
    print(values.groupby("Label").mean())


if __name__ == "__main__":
    main()
