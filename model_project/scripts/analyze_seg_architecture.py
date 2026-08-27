"""Compare Seg1-Seg6 architecture with training and generated candidates."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, trimer_frequency
from .design_candidates import score_batch
from .pipeline import OUTPUT_DIR, load_bundle
from .sequence_architecture import (
    ARCHITECTURE_DISTANCE_FEATURES,
    architecture_features,
)


REPRESENTATIVE_PATH = OUTPUT_DIR / "representative_candidates.csv"
SEG_RATIONALE_PATH = OUTPUT_DIR / "seg1_seg6_design_rationale.csv"
PROFILE_PATH = OUTPUT_DIR / "sequence_architecture_profiles.csv"
SEG_SUMMARY_PATH = OUTPUT_DIR / "seg1_seg6_architecture.csv"
PAIRWISE_PATH = OUTPUT_DIR / "seg_candidate_architecture_distance.csv"
ENVELOPE_PATH = OUTPUT_DIR / "seg_design_envelope.csv"

PHYSICS_CONTEXT_FEATURES = (
    "delta_eps",
    "delta_stack",
    "stack_mean",
    "C_markov",
)


def _profile_rows(
    frame: pd.DataFrame,
    dataset: str,
    name_column: str | None = "Name",
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for index, row in frame.reset_index(drop=True).iterrows():
        name = (
            str(row[name_column])
            if name_column and name_column in frame.columns
            else f"{dataset}_{index + 1}"
        )
        output = {
            "dataset": dataset,
            "Name": name,
            "Sequence": row["Sequence"],
        }
        if "Label" in frame.columns:
            output["Label"] = row["Label"]
        if "design_cell" in frame.columns:
            output["design_cell"] = row["design_cell"]
        output.update(architecture_features(row["Sequence"]))
        rows.append(output)
    return pd.DataFrame(rows)


def _robust_scales(reference: pd.DataFrame, columns: tuple[str, ...]) -> pd.Series:
    scales: dict[str, float] = {}
    for column in columns:
        values = reference[column].to_numpy(dtype=float)
        iqr = float(np.subtract(*np.quantile(values, [0.75, 0.25])))
        standard_deviation = float(np.std(values))
        scales[column] = max(iqr, standard_deviation, 1e-6)
    return pd.Series(scales)


def _distance(
    left: pd.Series,
    right: pd.Series,
    columns: tuple[str, ...],
    scales: pd.Series,
) -> float:
    difference = np.asarray(
        [
            (float(left[column]) - float(right[column])) / scales[column]
            for column in columns
        ]
    )
    return float(np.sqrt(np.mean(difference**2)))


def _percentile(reference: pd.Series, value: float) -> float:
    values = reference.dropna().to_numpy(dtype=float)
    return float(100.0 * np.mean(values <= value)) if len(values) else np.nan


def _seg_role(name: str) -> str:
    return {
        "Seg1": "低 sticker 密度、GAA 起点偏后、低重复性的中性边界设计",
        "Seg2": "高 sticker 密度、GAA 间距最不均匀的正向设计",
        "Seg3": "低 Δε、负向 context、低嘌呤含量的单相对照设计",
        "Seg4": "GAA 每 6 nt 周期重复、但 context 负向的规则排列设计",
        "Seg5": "GAA 覆盖率最高、短 spacer 富集的正向设计",
        "Seg6": "高 Δε、近规则 GAA 间距、中性 context 的阈值边界设计",
    }[name]


def _design_envelope(seg_profiles: pd.DataFrame) -> pd.DataFrame:
    fields = {
        "length": "共同长度范围",
        "GAA_count": "共同 GAA 数量范围",
        "GAA_coverage": "GAA 覆盖比例范围",
        "GAA_first_flank": "首个 GAA 前的碱基数",
        "GAA_last_flank": "最后 GAA 后的碱基数",
        "GAA_gap_mean": "GAA 起点平均间隔",
        "GAA_gap_sd": "GAA 间隔标准差",
        "purine_fraction": "嘌呤比例范围",
        "sticker_density": "sticker 二聚体比例范围",
        "max_homopolymer_run": "最长同碱基跑段",
    }
    rows = []
    for feature, meaning in fields.items():
        values = seg_profiles[feature].to_numpy(dtype=float)
        rows.append(
            {
                "feature": feature,
                "meaning": meaning,
                "minimum": float(np.min(values)),
                "maximum": float(np.max(values)),
                "median": float(np.median(values)),
                "selection_use": "posthoc_audit_only",
                "used_for_training": False,
                "used_for_candidate_generation": False,
                "used_for_representative_selection": False,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    training = load_training_data()
    seg = load_seg_data()
    representatives = pd.read_csv(REPRESENTATIVE_PATH)
    seg_rationale = pd.read_csv(SEG_RATIONALE_PATH)
    bundle = load_bundle()
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in training["Sequence"]]
    ).astype(np.float32)

    train_scores = score_batch(
        bundle, training["Sequence"].tolist(), training_trimers, "training"
    )
    seg_scores = score_batch(
        bundle, seg["Sequence"].tolist(), training_trimers, "preexisting_fig4c"
    )

    training_profile = _profile_rows(training, "training")
    seg_profile = _profile_rows(seg, "fig4c")
    seg_profile["design_cell"] = seg_rationale["design_cell"].to_numpy()
    representative_profile = _profile_rows(
        representatives, "generated_representative", name_column=None
    )
    representative_profile["Name"] = representatives["design_cell"].to_numpy()

    for profile, scored in (
        (training_profile, train_scores),
        (seg_profile, seg_scores),
        (representative_profile, representatives),
    ):
        for column in PHYSICS_CONTEXT_FEATURES:
            profile[column] = scored[column].to_numpy()
        profile["probability"] = scored["probability"].to_numpy()

    profiles = pd.concat(
        [training_profile, seg_profile, representative_profile],
        ignore_index=True,
        sort=False,
    )
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    profiles.to_csv(PROFILE_PATH, index=False)

    design_reference = training_profile.loc[
        training_profile["length"].between(20, 25)
    ].reset_index(drop=True)
    architecture_scales = _robust_scales(
        design_reference, ARCHITECTURE_DISTANCE_FEATURES
    )
    physics_scales = _robust_scales(
        design_reference, PHYSICS_CONTEXT_FEATURES
    )

    summary_rows: list[dict[str, object]] = []
    for _, row in seg_profile.iterrows():
        output = row.to_dict()
        output["posthoc_architecture_description"] = _seg_role(str(row["Name"]))
        output["GAA_or_gap_used_for_training_or_selection"] = False
        for feature in ARCHITECTURE_DISTANCE_FEATURES:
            output[f"{feature}_training_percentile"] = _percentile(
                design_reference[feature], float(row[feature])
            )
        output["nearest_training_architecture_distance"] = min(
            _distance(
                row,
                candidate,
                ARCHITECTURE_DISTANCE_FEATURES,
                architecture_scales,
            )
            for _, candidate in design_reference.iterrows()
        )
        output["nearest_generated_architecture_distance"] = min(
            _distance(
                row,
                candidate,
                ARCHITECTURE_DISTANCE_FEATURES,
                architecture_scales,
            )
            for _, candidate in representative_profile.iterrows()
        )
        summary_rows.append(output)
    pd.DataFrame(summary_rows).to_csv(SEG_SUMMARY_PATH, index=False)

    pairwise_rows: list[dict[str, object]] = []
    for _, seg_row in seg_profile.iterrows():
        for _, candidate_row in representative_profile.iterrows():
            architecture_distance = _distance(
                seg_row,
                candidate_row,
                ARCHITECTURE_DISTANCE_FEATURES,
                architecture_scales,
            )
            physics_distance = _distance(
                seg_row,
                candidate_row,
                PHYSICS_CONTEXT_FEATURES,
                physics_scales,
            )
            pairwise_rows.append(
                {
                    "Seg": seg_row["Name"],
                    "Seg_sequence": seg_row["Sequence"],
                    "candidate_cell": candidate_row["Name"],
                    "candidate_sequence": candidate_row["Sequence"],
                    "same_design_cell": (
                        seg_row.get("design_cell") == candidate_row["Name"]
                    ),
                    "architecture_distance": architecture_distance,
                    "physics_context_distance": physics_distance,
                    "combined_distance": float(
                        np.sqrt(
                            (
                                architecture_distance**2
                                + physics_distance**2
                            )
                            / 2.0
                        )
                    ),
                }
            )
    pd.DataFrame(pairwise_rows).to_csv(PAIRWISE_PATH, index=False)
    _design_envelope(seg_profile).to_csv(ENVELOPE_PATH, index=False)

    print(f"Saved architecture profiles to {PROFILE_PATH}")
    print(f"Saved Seg summary to {SEG_SUMMARY_PATH}")
    print(f"Saved pairwise distances to {PAIRWISE_PATH}")
    print(f"Saved design envelope to {ENVELOPE_PATH}")


if __name__ == "__main__":
    main()
