"""Dataset loading and sequence-family grouping utilities."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from .physics import normalize_sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data"
TRAIN_PATH = DATA_DIR / "sequences_data_fig1_fig4b.csv"
SEG_PATH = DATA_DIR / "sequences_data_fig4c.csv"
TRIMERS = tuple(a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT")


def load_training_data(path: str | Path = TRAIN_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path)
    frame = frame.loc[frame["Label"].isin(["Yes", "No"])].copy()
    frame["Sequence"] = frame["Sequence"].map(normalize_sequence)
    frame["target"] = (frame["Label"] == "Yes").astype(int)
    frame.reset_index(drop=True, inplace=True)
    counts = frame["target"].value_counts().to_dict()
    if len(frame) != 86 or counts != {1: 47, 0: 39}:
        raise ValueError(
            "Canonical training set must contain 86 non-precipitate rows "
            f"(47 Yes, 39 No); observed {len(frame)} rows and {counts}"
        )
    return frame


def load_seg_data(path: str | Path = SEG_PATH) -> pd.DataFrame:
    frame = pd.read_csv(path).copy()
    frame["Sequence"] = frame["Sequence"].map(normalize_sequence)
    frame["target"] = (frame["Label"] == "Yes").astype(int)
    if list(frame["Name"]) != [f"Seg{i}" for i in range(1, 7)]:
        raise ValueError("Fig4c file must contain Seg1 through Seg6 in order")
    return frame


def trimer_frequency(sequence: str) -> np.ndarray:
    seq = normalize_sequence(sequence)
    counts = np.zeros(len(TRIMERS), dtype=np.float64)
    lookup = {trimer: index for index, trimer in enumerate(TRIMERS)}
    for index in range(len(seq) - 2):
        counts[lookup[seq[index : index + 3]]] += 1.0
    norm = np.linalg.norm(counts)
    return counts / norm if norm else counts


def sequence_family_groups(
    sequences: list[str] | np.ndarray, threshold: float = 0.90
) -> np.ndarray:
    """Connected components under trimer-frequency cosine similarity."""
    vectors = np.vstack([trimer_frequency(sequence) for sequence in sequences])
    similarity = cosine_similarity(vectors)
    parent = list(range(len(sequences)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: int, right: int) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[root_right] = root_left

    rows, cols = np.where(np.triu(similarity, k=1) >= threshold)
    for left, right in zip(rows, cols):
        union(int(left), int(right))
    roots = [find(index) for index in range(len(sequences))]
    root_to_group = {root: group for group, root in enumerate(sorted(set(roots)))}
    return np.asarray([root_to_group[root] for root in roots], dtype=int)


def load_phase_data(path: str | Path = TRAIN_PATH) -> pd.DataFrame:
    """Load all three observed phase labels without changing the old binary API.

    ``load_training_data`` intentionally keeps the historical 86-row
    non-precipitate benchmark.  This loader is for the exploratory three-state
    problem: No=0, Yes=1, Precipitates=2.
    """
    frame = pd.read_csv(path)
    frame = frame.loc[
        frame["Label"].isin(["No", "Yes", "Precipitates"])
    ].copy()
    frame["Sequence"] = frame["Sequence"].map(normalize_sequence)
    label_to_target = {"No": 0, "Yes": 1, "Precipitates": 2}
    frame["phase_target"] = frame["Label"].map(label_to_target).astype(int)
    frame.reset_index(drop=True, inplace=True)
    counts = frame["Label"].value_counts().to_dict()
    expected = {"Yes": 47, "No": 39, "Precipitates": 17}
    if len(frame) != 103 or counts != expected:
        raise ValueError(
            "Three-state table must contain 103 rows (39 No, 47 Yes, "
            f"17 Precipitates); observed {len(frame)} rows and {counts}"
        )
    return frame
