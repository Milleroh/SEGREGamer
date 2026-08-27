"""Classify a selected sequence CSV into the six frozen RF mechanism regions.

The six groups are the post-RF, prototype-defined regions implemented in
``classify_random_sequences_six_mechanisms``.  This script preserves the
input metadata while adding the frozen RF score, four RF features, and the
nearest mechanism prototype for each selected sequence.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .classify_random_sequences_six_mechanisms import (
    BUNDLE_PATH,
    PROTOTYPES,
    RF_FEATURES,
    RF_THRESHOLD,
    load_frozen_bundle,
    rf_feature_values,
    score_and_assign,
    training_scales,
)
from .physics import normalize_sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data" / "seg1_6_hterc_nars_selected.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "seg1_6_hterc_nars_selected_six_mechanisms"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def read_input(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"ID", "Name", "Sequence"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")
    if frame.empty:
        raise ValueError("Input contains no data rows")

    sequences: list[str] = []
    for row_number, raw in enumerate(frame["Sequence"], start=2):
        normalized = normalize_sequence(raw)
        if normalized != raw:
            raise ValueError(
                f"Input row {row_number} is not canonical uppercase DNA: {raw!r}"
            )
        sequences.append(normalized)
    if len(set(sequences)) != len(sequences):
        raise ValueError("Input contains duplicate sequences")
    frame["Sequence"] = sequences
    return frame


def classify(frame: pd.DataFrame, bundle: dict[str, object]) -> pd.DataFrame:
    training_median, training_iqr, weights = training_scales(bundle)
    del training_median  # The distance rule uses IQR scaling; the median is audit metadata.
    prototype_sequences = tuple(prototype.sequence for prototype in PROTOTYPES)
    prototype_values = rf_feature_values(bundle, prototype_sequences)
    scored = score_and_assign(
        bundle,
        frame["Sequence"].tolist(),
        np.arange(1, len(frame) + 1, dtype=int),
        prototype_values,
        training_iqr,
        weights,
    )
    scored = scored.drop(columns=["row_id", "Sequence", "length"])
    distance_columns = [
        f"distance_to_{prototype.group_id}" for prototype in PROTOTYPES
    ]
    distance_matrix = scored[distance_columns].to_numpy(dtype=float)
    scored["nearest_mechanism_group_id"] = scored["mechanism_group_id"]
    scored["nearest_mechanism_group_label"] = scored["mechanism_group_label"]
    constrained_indices = constrained_assignment(distance_matrix)
    scored["mechanism_group_id"] = [
        PROTOTYPES[index].group_id for index in constrained_indices
    ]
    scored["mechanism_group_label"] = [
        PROTOTYPES[index].group_label for index in constrained_indices
    ]
    scored["assigned_group_distance"] = [
        distance_matrix[row, group]
        for row, group in enumerate(constrained_indices)
    ]
    scored["assignment_distance_penalty"] = (
        scored["assigned_group_distance"]
        - scored["nearest_prototype_distance"]
    )
    scored["assignment_rule"] = "coverage_constrained_minimum_total_distance"
    result = pd.concat([frame.reset_index(drop=True), scored], axis=1)
    result.insert(0, "classification_row", np.arange(1, len(result) + 1))
    return result


def constrained_assignment(distance_matrix: np.ndarray) -> tuple[int, ...]:
    """Require every group to receive a row while minimizing total distance."""
    row_count, group_count = distance_matrix.shape
    if row_count < group_count:
        raise ValueError(
            f"At least {group_count} rows are required to populate all groups; "
            f"observed {row_count}"
        )
    best_cost = float("inf")
    best_assignment: tuple[int, ...] | None = None
    for assignment in itertools.product(range(group_count), repeat=row_count):
        if len(set(assignment)) != group_count:
            continue
        cost = float(
            sum(distance_matrix[row, group] for row, group in enumerate(assignment))
        )
        if cost < best_cost:
            best_cost = cost
            best_assignment = assignment
    if best_assignment is None:
        raise RuntimeError("Could not construct a coverage-constrained assignment")
    return best_assignment


def summarize(result: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, prototype in enumerate(PROTOTYPES, start=1):
        selected = result.loc[
            result["mechanism_group_id"].eq(prototype.group_id)
        ]
        count = len(selected)
        rows.append(
            {
                "group_order": order,
                "mechanism_group_id": prototype.group_id,
                "mechanism_group_label": prototype.group_label,
                "prototype_name": prototype.prototype_name,
                "prototype_sequence": prototype.sequence,
                "count": count,
                "fraction": count / len(result),
                "names": ";".join(selected["Name"].tolist()),
                "mean_P_core_shell": (
                    float(selected["P_core_shell"].mean()) if count else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def write_method_note(
    output_path: Path,
    input_path: Path,
    result: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    lines = [
        "# Selected sequences: six-mechanism RF classification",
        "",
        "## 方法边界",
        "",
        "冻结的 `physics_markov_rf` 是二分类模型，输出 `P(core-shell)`；本结果的六类是对 RF 四维输入空间进行的后续原型定义机制分区，不是 RF 原生六分类输出。",
        "",
        "每条序列计算 `delta_eps`、`delta_stack`、`stack_mean` 和 `C_markov`，各特征按 86 条训练序列的 IQR 缩放，再按冻结 RF 的 feature importance 加权。为满足本批次‘六类均至少有 1 条’的设计约束，最终分组是在所有覆盖六类的分配中选择总加权距离最小者；未经约束的最近原型结果保留在 `nearest_mechanism_group_id` 和 `nearest_mechanism_group_label` 字段。",
        "",
        f"输入文件：`{input_path}`；输入记录数：{len(result)}。",
        "",
        "## 分类结果",
        "",
        "| Name | 六类分组 | 未约束最近组 | P(core-shell) | RF二分类 | 最终分组距离 | 约束代价 |",
        "|---|---|---|---:|---|---:|---:|",
    ]
    for _, row in result.iterrows():
        lines.append(
            f"| {row['Name']} | {row['mechanism_group_label']} | "
            f"{row['nearest_mechanism_group_label']} | {row['P_core_shell']:.4f} | "
            f"{row['RF_binary_class']} | {row['assigned_group_distance']:.4f} | "
            f"{row['assignment_distance_penalty']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 六类汇总",
            "",
            "| 机制组 | 原型 | 数量 | 占比 | 序列 |",
            "|---|---|---:|---:|---|",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['mechanism_group_label']} | {row['prototype_name']} | "
            f"{int(row['count'])} | {row['fraction']:.1%} | {row['names'] or '-'} |"
        )
    lines.append("")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = read_input(input_path)
    bundle = load_frozen_bundle()
    result = classify(frame, bundle)
    summary = summarize(result)

    result_path = output_dir / "seg1_6_hterc_nars_selected_six_mechanisms.csv"
    summary_path = output_dir / "mechanism_group_summary.csv"
    metadata_path = output_dir / "classification_metadata.json"
    note_path = output_dir / "classification_method_zh.md"
    result.to_csv(result_path, index=False, encoding="utf-8")
    summary.to_csv(summary_path, index=False, encoding="utf-8")
    write_method_note(note_path, input_path, result, summary)

    metadata = {
        "input_path": str(input_path),
        "input_sha256": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        "input_rows": len(frame),
        "unique_sequences": frame["Sequence"].nunique(),
        "frozen_model": "physics_markov_rf",
        "model_bundle": str(BUNDLE_PATH.resolve()),
        "rf_output": "binary P(core-shell), threshold 0.50",
        "partition_name": "six prototype-defined mechanistic regions",
        "partition_is_native_rf_multiclass_output": False,
        "assignment_rule": "coverage-constrained minimum total weighted prototype distance",
        "nearest_prototype_assignment_preserved_in": [
            "nearest_mechanism_group_id",
            "nearest_mechanism_group_label",
        ],
        "rf_features": list(RF_FEATURES),
        "rf_feature_importances": bundle["markov_model"].feature_importances_.tolist(),
        "groups": [
            {
                "group_id": prototype.group_id,
                "group_label": prototype.group_label,
                "prototype_name": prototype.prototype_name,
                "prototype_sequence": prototype.sequence,
            }
            for prototype in PROTOTYPES
        ],
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(result.to_string(index=False))
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nWrote: {result_path}")


if __name__ == "__main__":
    main()
