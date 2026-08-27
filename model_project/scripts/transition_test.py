"""Report canonical sticker/spacer bigram statistics on the training set."""

from __future__ import annotations

import pandas as pd

from .data import load_training_data
from .physics import grammar_features


def main() -> None:
    frame = load_training_data()
    grammar = pd.DataFrame(
        [grammar_features(sequence) for sequence in frame["Sequence"]],
        columns=["P_SS", "P_WW"],
    )
    output = pd.concat([frame[["Name", "Label"]], grammar], axis=1)
    print(output.groupby("Label")[["P_SS", "P_WW"]].agg(["mean", "median"]))


if __name__ == "__main__":
    main()
