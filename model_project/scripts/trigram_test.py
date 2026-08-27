"""Report S/W trigram frequencies without using them for model selection."""

from __future__ import annotations

from collections import Counter

import pandas as pd

from .data import load_training_data
from .physics import sticker_pattern


TRIGRAMS = tuple(a + b + c for a in "SW" for b in "SW" for c in "SW")


def frequencies(sequence: str) -> dict[str, float]:
    pattern = "".join(sticker_pattern(sequence))
    counts = Counter(pattern[index : index + 3] for index in range(len(pattern) - 2))
    total = sum(counts.values())
    return {
        trimer: counts[trimer] / total if total else 0.0 for trimer in TRIGRAMS
    }


def main() -> None:
    frame = load_training_data()
    values = pd.DataFrame([frequencies(sequence) for sequence in frame["Sequence"]])
    values["Label"] = frame["Label"].to_numpy()
    print(values.groupby("Label")[list(TRIGRAMS)].mean().T)


if __name__ == "__main__":
    main()
