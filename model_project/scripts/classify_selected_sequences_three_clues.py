"""Assign selected sequences to one of three mechanistic clue axes.

The three clue classes are defined by frozen, predeclared endpoint pairs:
heterotypic drive, homotypic stacking, and second-order sequence context.
Each sequence is assigned to the clue whose endpoint is closest in the
four-dimensional frozen RF input space, using training-IQR scaling and the
frozen RF feature-importance weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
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
from .physics import normalize_sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data" / "seg1_6_hterc_nars_selected.csv"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "outputs" / "seg1_6_hterc_nars_selected_three_clues"

CLUE_DEFINITIONS = (
    {
        "clue_id": "heterotypic_drive",
        "clue_label": "异型相互作用驱动",
        "axis": "delta_eps",
        "axis_label": "异型 PLL-RNA/DNA 相互作用驱动",
        "prototype_indices": (0, 1),
    },
    {
        "clue_id": "homotypic_stacking",
        "clue_label": "同型堆叠驱动",
        "axis": "homotypic_drive_neg_delta_stack",
        "axis_label": "同型堆叠驱动 (-delta_stack)",
        "prototype_indices": (2, 3),
    },
    {
        "clue_id": "sequence_context",
        "clue_label": "二阶序列上下文",
        "axis": "C_markov",
        "axis_label": "二阶、顺序敏感序列上下文",
        "prototype_indices": (4, 5),
    },
)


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
    normalized = [normalize_sequence(value) for value in frame["Sequence"]]
    if normalized != frame["Sequence"].tolist():
        raise ValueError("Input sequences must be canonical uppercase DNA")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Input contains duplicate sequences")
    return frame


def classify(frame: pd.DataFrame, bundle: dict[str, object]) -> pd.DataFrame:
    _, training_iqr, weights = training_scales(bundle)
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
    distance_columns = [
        f"distance_to_{prototype.group_id}" for prototype in PROTOTYPES
    ]
    pair_distances = np.column_stack(
        [
            scored[[distance_columns[index] for index in clue["prototype_indices"]]]
            .min(axis=1)
            .to_numpy(dtype=float)
            for clue in CLUE_DEFINITIONS
        ]
    )
    order = np.argsort(pair_distances, axis=1, kind="stable")
    selected = order[:, 0]
    second = order[:, 1]
    rows = np.arange(len(scored))

    result = frame.reset_index(drop=True).copy()
    result.insert(0, "classification_row", np.arange(1, len(result) + 1))
    result["P_core_shell"] = scored["P_core_shell"].to_numpy()
    result["RF_binary_class"] = scored["RF_binary_class"].to_numpy()
    for feature in RF_FEATURES:
        source_name = "homotypic_drive_neg_delta_stack" if feature == "delta_stack" else feature
        result[source_name] = scored[source_name].to_numpy()
    result["clue_id"] = [CLUE_DEFINITIONS[index]["clue_id"] for index in selected]
    result["clue_label"] = [CLUE_DEFINITIONS[index]["clue_label"] for index in selected]
    result["target_axis"] = [CLUE_DEFINITIONS[index]["axis"] for index in selected]
    result["nearest_clue_endpoint"] = [
        PROTOTYPES[
            CLUE_DEFINITIONS[index]["prototype_indices"][
                int(
                    np.argmin(
                        [
                            scored.iloc[row][distance_columns[prototype_index]]
                            for prototype_index in CLUE_DEFINITIONS[index]["prototype_indices"]
                        ]
                    )
                )
            ]
        ].prototype_name
        for row, index in enumerate(selected)
    ]
    result["distance_to_assigned_clue"] = pair_distances[rows, selected]
    result["second_nearest_clue_id"] = [
        CLUE_DEFINITIONS[index]["clue_id"] for index in second
    ]
    result["second_nearest_clue_distance"] = pair_distances[rows, second]
    result["clue_assignment_margin"] = (
        pair_distances[rows, second] - pair_distances[rows, selected]
    )
    for index, clue in enumerate(CLUE_DEFINITIONS):
        result[f"distance_to_{clue['clue_id']}"] = pair_distances[:, index]
    return result


def summarize(result: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, clue in enumerate(CLUE_DEFINITIONS, start=1):
        selected = result.loc[result["clue_id"].eq(clue["clue_id"])]
        rows.append(
            {
                "clue_order": order,
                "clue_id": clue["clue_id"],
                "clue_label": clue["clue_label"],
                "target_axis": clue["axis"],
                "count": len(selected),
                "fraction": len(selected) / len(result),
                "names": ";".join(selected["Name"].tolist()),
                "mean_P_core_shell": float(selected["P_core_shell"].mean())
                if len(selected)
                else np.nan,
                "mean_assignment_margin": float(
                    selected["clue_assignment_margin"].mean()
                )
                if len(selected)
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def write_method_note(
    path: Path, input_path: Path, result: pd.DataFrame, summary: pd.DataFrame
) -> None:
    lines = [
        "# Selected sequences: three mechanistic clue classes",
        "",
        "## 分类定义",
        "",
        "三类不是按实验标签、名称或样本数量硬凑，而是由冻结模型输入中预先定义的三条机制线索决定：",
        "",
        "1. `delta_eps`：异型 PLL-RNA/DNA 相互作用驱动；端点为 `NARS_M2` 和 `Seg6`。",
        "2. `-delta_stack`：同型堆叠驱动；端点为 `hTERC_M2` 和 `Seg4`。",
        "3. `C_markov`：二阶、顺序敏感的序列上下文；端点为 `Seg3` 和 `NARS_M2_mut`。",
        "",
        "每条序列计算冻结 RF 的四个输入特征。各特征用 86 条训练序列的 IQR 标准化，再使用冻结 RF 的 feature importance 计算到每个端点的加权 RMS 距离。序列归入三条线索中最近端点距离最小的一类；不强制三类数量相等。`stack_mean` 作为堆叠背景变量纳入距离，但不单独定义第四条线索。",
        "",
        f"输入文件：`{input_path}`；记录数：{len(result)}。",
        "",
        "## 逐条结果",
        "",
        "| Name | 三类线索 | 最近端点 | RF P(core-shell) | 到本类距离 | 与第二类距离差 | 第二近线索 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for _, row in result.iterrows():
        lines.append(
            f"| {row['Name']} | {row['clue_label']} | {row['nearest_clue_endpoint']} | "
            f"{row['P_core_shell']:.4f} | {row['distance_to_assigned_clue']:.4f} | "
            f"{row['clue_assignment_margin']:.4f} | {row['second_nearest_clue_id']} |"
        )
    lines.extend(
        [
            "",
            "## 汇总",
            "",
            "| 线索类别 | 目标轴 | 数量 | 占比 | 序列 | 平均分类余量 |",
            "|---|---|---:|---:|---|---:|",
        ]
    )
    for _, row in summary.iterrows():
        lines.append(
            f"| {row['clue_label']} | `{row['target_axis']}` | {int(row['count'])} | "
            f"{row['fraction']:.1%} | {row['names'] or '-'} | "
            f"{row['mean_assignment_margin']:.4f} |"
        )
    lines.extend(
        [
            "",
            "## 解释边界",
            "",
            "该分类说明的是‘在冻结 RF 输入空间中最接近哪条预定义机制线索端点’，不是单独证明因果机制。分类余量越大，三线索之间的归属越清楚；余量较小的记录应视为混合或边界样本。",
            "",
        ]
    )
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frame = read_input(input_path)
    bundle = load_frozen_bundle()
    result = classify(frame, bundle)
    summary = summarize(result)

    result_path = output_dir / "seg1_6_hterc_nars_selected_three_clues.csv"
    summary_path = output_dir / "three_clue_summary.csv"
    note_path = output_dir / "classification_method_zh.md"
    metadata_path = output_dir / "classification_metadata.json"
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
        "rf_features": list(RF_FEATURES),
        "assignment_rule": "nearest endpoint pair among three predeclared clue axes by RF-importance-weighted RMS distance after training-IQR scaling",
        "clue_definitions": CLUE_DEFINITIONS,
        "rf_feature_importances": bundle["markov_model"].feature_importances_.tolist(),
    }
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(result.to_string(index=False))
    print("\nSummary:")
    print(summary.to_string(index=False))
    print(f"\nWrote: {result_path}")


if __name__ == "__main__":
    main()
