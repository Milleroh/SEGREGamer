"""Partition a random sequence library into three frozen RF clue regions.

The frozen ``physics_markov_rf`` is still a binary classifier. This module
keeps its RF score and makes a mutually exclusive post-RF partition around
the two predeclared endpoints for each of the three mechanistic clue axes.

Run from the repository root with::

    PYTHONPATH=model_project .venv/bin/python3 \
        -m scripts.classify_random_sequences_three_clues
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .classify_random_sequences_six_mechanisms import (
    BUNDLE_PATH,
    PROTOTYPES,
    RF_FEATURES,
    load_frozen_bundle,
    rf_feature_values,
    score_and_assign,
    training_scales,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "random_sequences_500k.txt"
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "random_sequences_500k_three_clue_groups"
)
DEFAULT_EXPECTED_ROWS = 500_000
RF_THRESHOLD = 0.50

CLUE_DEFINITIONS = (
    {
        "clue_id": "heterotypic_drive",
        "clue_label": "异型相互作用驱动",
        "target_axis": "delta_eps",
        "prototype_indices": (0, 1),
    },
    {
        "clue_id": "homotypic_stacking",
        "clue_label": "同型堆叠驱动",
        "target_axis": "homotypic_drive_neg_delta_stack",
        "prototype_indices": (2, 3),
    },
    {
        "clue_id": "sequence_context",
        "clue_label": "二阶序列上下文",
        "target_axis": "C_markov",
        "prototype_indices": (4, 5),
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--expected-rows", type=int, default=DEFAULT_EXPECTED_ROWS)
    return parser.parse_args()


def validate_sequence(raw_sequence: str, row_id: int) -> str:
    if not raw_sequence:
        raise ValueError(f"Empty sequence at input row {row_id}")
    if any(base not in "ACGT" for base in raw_sequence):
        raise ValueError(
            f"Input row {row_id} is not canonical uppercase DNA: {raw_sequence!r}"
        )
    return raw_sequence


def score_three_clues(
    bundle: dict[str, object],
    sequences: list[str],
    row_ids: np.ndarray,
    prototype_values: np.ndarray,
    training_iqr: np.ndarray,
    weights: np.ndarray,
) -> pd.DataFrame:
    scored = score_and_assign(
        bundle,
        sequences,
        row_ids,
        prototype_values,
        training_iqr,
        weights,
    )
    prototype_distance_columns = [
        f"distance_to_{prototype.group_id}" for prototype in PROTOTYPES
    ]
    clue_distances = np.column_stack(
        [
            scored[
                [prototype_distance_columns[index] for index in clue["prototype_indices"]]
            ]
            .min(axis=1)
            .to_numpy(dtype=float)
            for clue in CLUE_DEFINITIONS
        ]
    )
    order = np.argsort(clue_distances, axis=1, kind="stable")
    rows = np.arange(len(scored))
    assigned = order[:, 0]
    second = order[:, 1]
    clue_endpoint_indices = np.asarray(
        [clue["prototype_indices"] for clue in CLUE_DEFINITIONS], dtype=int
    )
    clue_endpoint_distances = np.stack(
        [
            scored[
                [prototype_distance_columns[index] for index in clue["prototype_indices"]]
            ].to_numpy(dtype=float)
            for clue in CLUE_DEFINITIONS
        ],
        axis=1,
    )
    assigned_endpoint_choice = np.argmin(
        clue_endpoint_distances[rows, assigned, :], axis=1
    )
    assigned_endpoint_indices = clue_endpoint_indices[
        assigned, assigned_endpoint_choice
    ]
    result = scored[
        [
            "row_id",
            "Sequence",
            "length",
            "P_core_shell",
            "RF_binary_class",
            "delta_eps",
            "delta_stack",
            "homotypic_drive_neg_delta_stack",
            "stack_mean",
            "C_markov",
        ]
    ].copy()
    result["clue_id"] = [CLUE_DEFINITIONS[index]["clue_id"] for index in assigned]
    result["clue_label"] = [
        CLUE_DEFINITIONS[index]["clue_label"] for index in assigned
    ]
    result["target_axis"] = [
        CLUE_DEFINITIONS[index]["target_axis"] for index in assigned
    ]
    result["nearest_clue_endpoint"] = [
        PROTOTYPES[index].prototype_name for index in assigned_endpoint_indices
    ]
    result["distance_to_assigned_clue"] = clue_distances[rows, assigned]
    result["second_nearest_clue_id"] = [
        CLUE_DEFINITIONS[index]["clue_id"] for index in second
    ]
    result["distance_to_second_clue"] = clue_distances[rows, second]
    result["clue_assignment_margin"] = (
        clue_distances[rows, second] - clue_distances[rows, assigned]
    )
    for clue_index, clue in enumerate(CLUE_DEFINITIONS):
        result[f"distance_to_{clue['clue_id']}"] = clue_distances[:, clue_index]
    return result


def update_summary(
    summary: dict[str, dict[str, float | int]], frame: pd.DataFrame
) -> None:
    for clue in CLUE_DEFINITIONS:
        rows = frame.loc[frame["clue_id"].eq(clue["clue_id"])]
        if rows.empty:
            continue
        current = summary[clue["clue_id"]]
        probabilities = rows["P_core_shell"].to_numpy(dtype=float)
        current["count"] += len(rows)
        current["core_shell_count"] += int(
            rows["RF_binary_class"].eq("Core-shell").sum()
        )
        current["probability_sum"] += float(probabilities.sum())
        current["probability_min"] = min(
            float(current["probability_min"]), float(probabilities.min())
        )
        current["probability_max"] = max(
            float(current["probability_max"]), float(probabilities.max())
        )
        current["distance_sum"] += float(
            rows["distance_to_assigned_clue"].sum()
        )
        current["margin_sum"] += float(rows["clue_assignment_margin"].sum())


def finalize_summary(
    summary: dict[str, dict[str, float | int]], total_rows: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, clue in enumerate(CLUE_DEFINITIONS, start=1):
        current = summary[clue["clue_id"]]
        count = int(current["count"])
        if count == 0:
            raise RuntimeError(f"Clue group is empty: {clue['clue_id']}")
        core_shell_count = int(current["core_shell_count"])
        rows.append(
            {
                "clue_order": order,
                "clue_id": clue["clue_id"],
                "clue_label": clue["clue_label"],
                "target_axis": clue["target_axis"],
                "count": count,
                "fraction": count / total_rows,
                "single_phase_count": count - core_shell_count,
                "core_shell_count": core_shell_count,
                "core_shell_fraction": core_shell_count / count,
                "mean_P_core_shell": float(current["probability_sum"]) / count,
                "min_P_core_shell": float(current["probability_min"]),
                "max_P_core_shell": float(current["probability_max"]),
                "mean_distance_to_assigned_clue": float(
                    current["distance_sum"]
                )
                / count,
                "mean_clue_assignment_margin": float(current["margin_sum"])
                / count,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.expected_rows <= 0:
        raise ValueError("--expected-rows must be positive")

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_frozen_bundle()
    training_median, training_iqr, weights = training_scales(bundle)
    prototype_sequences = tuple(prototype.sequence for prototype in PROTOTYPES)
    prototype_values = rf_feature_values(bundle, prototype_sequences)

    master_path = output_dir / "random_sequences_500k_three_clue_groups.csv"
    master_temp = master_path.with_suffix(master_path.suffix + ".tmp")
    clue_paths = {
        clue["clue_id"]: output_dir / f"{order:02d}_{clue['clue_id']}_sequences.txt"
        for order, clue in enumerate(CLUE_DEFINITIONS, start=1)
    }
    clue_temps = {
        clue_id: path.with_suffix(path.suffix + ".tmp")
        for clue_id, path in clue_paths.items()
    }
    master_temp.unlink(missing_ok=True)
    for path in clue_temps.values():
        path.unlink(missing_ok=True)

    summary = {
        clue["clue_id"]: {
            "count": 0,
            "core_shell_count": 0,
            "probability_sum": 0.0,
            "probability_min": np.inf,
            "probability_max": -np.inf,
            "distance_sum": 0.0,
            "margin_sum": 0.0,
        }
        for clue in CLUE_DEFINITIONS
    }
    input_hash = hashlib.sha256()
    seen_sequences: set[str] = set()
    duplicate_count = 0
    total_rows = 0
    wrote_header = False
    minimum_length = np.inf
    maximum_length = -np.inf
    handles = {
        clue_id: path.open("w", encoding="utf-8")
        for clue_id, path in clue_temps.items()
    }

    try:
        with input_path.open("rb") as input_handle:
            while True:
                raw_lines = [input_handle.readline() for _ in range(args.batch_size)]
                raw_lines = [line for line in raw_lines if line]
                if not raw_lines:
                    break
                sequences: list[str] = []
                for offset, raw_line in enumerate(raw_lines, start=1):
                    input_hash.update(raw_line)
                    row_id = total_rows + offset
                    raw_sequence = raw_line.decode("ascii").strip()
                    sequence = validate_sequence(raw_sequence, row_id)
                    if sequence in seen_sequences:
                        duplicate_count += 1
                    seen_sequences.add(sequence)
                    sequences.append(sequence)

                row_ids = np.arange(
                    total_rows + 1, total_rows + len(sequences) + 1, dtype=int
                )
                scored = score_three_clues(
                    bundle,
                    sequences,
                    row_ids,
                    prototype_values,
                    training_iqr,
                    weights,
                )
                scored.to_csv(
                    master_temp,
                    mode="a",
                    header=not wrote_header,
                    index=False,
                    encoding="utf-8",
                )
                wrote_header = True
                for clue_id, handle in handles.items():
                    selected = scored.loc[scored["clue_id"].eq(clue_id), "Sequence"]
                    handle.writelines(f"{sequence}\n" for sequence in selected)
                update_summary(summary, scored)
                total_rows += len(scored)
                minimum_length = min(minimum_length, int(scored["length"].min()))
                maximum_length = max(maximum_length, int(scored["length"].max()))
                if total_rows % 100_000 == 0 or total_rows == args.expected_rows:
                    print(f"Sequences classified: {total_rows:,}", flush=True)
    finally:
        for handle in handles.values():
            handle.close()

    if total_rows != args.expected_rows:
        raise RuntimeError(
            f"Expected {args.expected_rows:,} rows, observed {total_rows:,}"
        )
    if duplicate_count:
        raise RuntimeError(f"Input uniqueness check failed: {duplicate_count} duplicates")

    summary_frame = finalize_summary(summary, total_rows)
    if int(summary_frame["count"].sum()) != total_rows:
        raise RuntimeError("Clue-group counts do not sum to the input row count")
    for clue_id, temp_path in clue_temps.items():
        observed_lines = sum(1 for _ in temp_path.open(encoding="utf-8"))
        expected_lines = int(
            summary_frame.loc[summary_frame["clue_id"].eq(clue_id), "count"].iloc[0]
        )
        if observed_lines != expected_lines:
            raise RuntimeError(
                f"Split-file count mismatch for {clue_id}: "
                f"{observed_lines} != {expected_lines}"
            )

    summary_path = output_dir / "three_clue_summary.csv"
    summary_frame.to_csv(summary_path, index=False)
    metadata = {
        "input_path": str(input_path),
        "input_sha256": input_hash.hexdigest(),
        "input_rows": total_rows,
        "unique_sequences": len(seen_sequences),
        "minimum_sequence_length": int(minimum_length),
        "maximum_sequence_length": int(maximum_length),
        "frozen_model": "physics_markov_rf",
        "rf_output": "binary P(core-shell), threshold 0.50",
        "partition_name": "three predeclared mechanistic clue regions",
        "partition_is_native_rf_multiclass_output": False,
        "assignment_rule": (
            "nearest clue endpoint pair by RF-importance-weighted RMS distance "
            "across four frozen RF inputs, each divided by its training-set IQR"
        ),
        "distance_formula": (
            "sqrt(sum_j(weight_j * ((x_j - prototype_j) / IQR_j)^2) "
            "/ sum_j(weight_j))"
        ),
        "rf_feature_order": list(RF_FEATURES),
        "training_feature_medians": {
            name: float(value) for name, value in zip(RF_FEATURES, training_median)
        },
        "training_feature_iqrs": {
            name: float(value) for name, value in zip(RF_FEATURES, training_iqr)
        },
        "frozen_rf_feature_importances": {
            name: float(value) for name, value in zip(RF_FEATURES, weights)
        },
        "clue_definitions": CLUE_DEFINITIONS,
        "validation": {
            "row_count_pass": True,
            "input_unique_pass": True,
            "all_groups_nonempty_pass": True,
            "group_count_sum_pass": True,
            "split_file_counts_pass": True,
        },
    }
    metadata_path = output_dir / "classification_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    count_lines = "\n".join(
        f"| {row.clue_label} | `{row.target_axis}` | {int(row.count):,} | "
        f"{row.fraction:.3%} | {row.mean_P_core_shell:.3f} | "
        f"{row.mean_clue_assignment_margin:.4f} |"
        for row in summary_frame.itertuples()
    )
    method_path = output_dir / "classification_method_zh.md"
    method_path.write_text(
        "# 50 万随机序列的三条 RF 机制线索分组\n\n"
        "## 分组规则\n\n"
        "冻结的 `physics_markov_rf` 仍是二分类模型，输出 `P(core-shell)`；三组是对其四维输入空间的后续机制分区，不是 RF 原生三分类输出。\n\n"
        "三条线索固定为：`delta_eps`（异型相互作用驱动）、`-delta_stack`（同型堆叠驱动）和 `C_markov`（二阶序列上下文）。对每条随机序列计算 `delta_eps`、`delta_stack`、`stack_mean` 和 `C_markov`，各特征差异先按 86 条训练序列的 IQR 标准化，再按冻结 RF 的 feature importance 加权。序列归入三条线索各自两个预定义端点中距离最近的一条线索；三组互斥且覆盖全部输入。`stack_mean` 作为堆叠背景变量参与距离计算，但不单独定义第四组。\n\n"
        "因此，`clue_id` 表示该序列在冻结 RF 输入空间中最接近的线索区域，`P_core_shell` 表示 RF 的二分类判定；两者不能混写为 RF 已经训练出三分类机制。`clue_assignment_margin` 越大，线索归属越清楚，较小者是边界或混合样本。\n\n"
        "## 结果汇总\n\n"
        "| 线索组 | 目标轴 | 序列数 | 占比 | 平均 P(core-shell) | 平均分类余量 |\n"
        "|---|---|---:|---:|---:|---:|\n"
        f"{count_lines}\n",
        encoding="utf-8",
    )

    os.replace(master_temp, master_path)
    for clue_id, path in clue_paths.items():
        os.replace(clue_temps[clue_id], path)

    print(f"Master table: {master_path}")
    print(f"Summary: {summary_path}")
    print(f"Method note: {method_path}")
    print(summary_frame[["clue_label", "count", "fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
