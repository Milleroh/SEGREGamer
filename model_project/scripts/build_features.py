"""Export canonical physics and grammar features for the Fig1/Fig4b table."""

from __future__ import annotations

import pandas as pd

from .data import DATA_DIR, TRAIN_PATH
from .physics import feature_record, normalize_sequence


def main() -> None:
    frame = pd.read_csv(TRAIN_PATH).copy()
    frame["Sequence"] = frame["Sequence"].map(normalize_sequence)
    records = [feature_record(sequence) for sequence in frame["Sequence"]]
    feature_frame = pd.DataFrame([record.__dict__ for record in records])
    output = pd.concat([frame.reset_index(drop=True), feature_frame], axis=1)
    path = DATA_DIR / "data.csv"
    output.to_csv(path, index=False)
    print(f"Saved {len(output)} rows to {path}")


if __name__ == "__main__":
    main()
