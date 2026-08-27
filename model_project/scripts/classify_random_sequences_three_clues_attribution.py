"""Group random sequences by the dominant frozen-RF mechanistic contribution.

The frozen ``physics_markov_rf`` remains a binary classifier. For each input
sequence, TreeSHAP decomposes its positive-class probability into the four
frozen RF features. The three requested mechanistic contributions are then:

* heterotypic interaction: ``delta_eps``;
* homotypic stacking: ``delta_stack`` + ``stack_mean``;
* sequence context: ``C_markov``.

Each sequence is assigned to the mechanism with the largest absolute signed
group contribution. This is a model-attribution grouping, not an RF-native
three-class output and not a causal claim.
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
    RF_FEATURES,
    load_frozen_bundle,
    rf_feature_values,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "random_sequences_500k.txt"
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "random_sequences_500k_three_clue_attribution_groups"
)
DEFAULT_EXPECTED_ROWS = 500_000
RF_THRESHOLD = 0.50

CLUE_DEFINITIONS = (
    {
        "clue_id": "heterotypic_drive",
        "clue_label": "异型相互作用主导",
        "target_features": ("delta_eps",),
        "feature_indices": (0,),
    },
    {
        "clue_id": "homotypic_stacking",
        "clue_label": "同型堆叠主导",
        "target_features": ("delta_stack", "stack_mean"),
        "feature_indices": (1, 2),
    },
    {
        "clue_id": "sequence_context",
        "clue_label": "二阶序列上下文主导",
        "target_features": ("C_markov",),
        "feature_indices": (3,),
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


def positive_class_shap_values(explainer: object, values: np.ndarray) -> np.ndarray:
    shap_values = explainer(values)
    raw = shap_values.values if hasattr(shap_values, "values") else shap_values
    raw = np.asarray(raw)
    if raw.ndim == 3:
        # SHAP versions expose either (n, features, classes) or
        # (n, classes, features).
        if raw.shape[1] == values.shape[1]:
            raw = raw[:, :, 1]
        else:
            raw = raw[:, 1, :]
    if raw.shape != values.shape:
        raise RuntimeError(
            f"Unexpected TreeSHAP shape {raw.shape}; expected {values.shape}"
        )
    return np.asarray(raw, dtype=float)


def score_batch(
    bundle: dict[str, object],
    explainer: object,
    sequences: list[str],
    row_ids: np.ndarray,
) -> pd.DataFrame:
    values = rf_feature_values(bundle, sequences)
    probabilities = bundle["markov_model"].predict_proba(values)[:, 1]
    feature_shap = positive_class_shap_values(explainer, values)
    group_contributions = np.column_stack(
        [feature_shap[:, list(clue["feature_indices"])].sum(axis=1) for clue in CLUE_DEFINITIONS]
    )
    assigned = np.argmax(np.abs(group_contributions), axis=1)
    result = pd.DataFrame(
        {
            "row_id": row_ids,
            "Sequence": sequences,
            "length": [len(sequence) for sequence in sequences],
            "P_core_shell": probabilities,
            "RF_binary_class": np.where(
                probabilities >= RF_THRESHOLD, "Core-shell", "Single-phase"
            ),
            "delta_eps": values[:, 0],
            "delta_stack": values[:, 1],
            "homotypic_drive_neg_delta_stack": -values[:, 1],
            "stack_mean": values[:, 2],
            "C_markov": values[:, 3],
            "shap_delta_eps": feature_shap[:, 0],
            "shap_delta_stack": feature_shap[:, 1],
            "shap_stack_mean": feature_shap[:, 2],
            "shap_C_markov": feature_shap[:, 3],
            "heterotypic_contribution": group_contributions[:, 0],
            "homotypic_contribution": group_contributions[:, 1],
            "sequence_context_contribution": group_contributions[:, 2],
            "dominant_clue_id": [
                CLUE_DEFINITIONS[index]["clue_id"] for index in assigned
            ],
            "dominant_clue_label": [
                CLUE_DEFINITIONS[index]["clue_label"] for index in assigned
            ],
            "dominant_contribution": group_contributions[
                np.arange(len(assigned)), assigned
            ],
            "dominant_absolute_contribution": np.abs(
                group_contributions[np.arange(len(assigned)), assigned]
            ),
        }
    )
    ordered = np.sort(np.abs(group_contributions), axis=1)
    result["dominance_margin"] = ordered[:, -1] - ordered[:, -2]
    return result


def update_summary(
    summary: dict[str, dict[str, float | int]], frame: pd.DataFrame
) -> None:
    for clue in CLUE_DEFINITIONS:
        rows = frame.loc[frame["dominant_clue_id"].eq(clue["clue_id"])]
        if rows.empty:
            continue
        current = summary[clue["clue_id"]]
        probabilities = rows["P_core_shell"].to_numpy(dtype=float)
        contributions = rows["dominant_contribution"].to_numpy(dtype=float)
        current["count"] += len(rows)
        current["core_shell_count"] += int(
            rows["RF_binary_class"].eq("Core-shell").sum()
        )
        current["probability_sum"] += float(probabilities.sum())
        current["contribution_sum"] += float(contributions.sum())
        current["absolute_contribution_sum"] += float(
            np.abs(contributions).sum()
        )
        current["margin_sum"] += float(rows["dominance_margin"].sum())


def finalize_summary(
    summary: dict[str, dict[str, float | int]], total_rows: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, clue in enumerate(CLUE_DEFINITIONS, start=1):
        current = summary[clue["clue_id"]]
        count = int(current["count"])
        if count == 0:
            raise RuntimeError(f"Attribution group is empty: {clue['clue_id']}")
        core_shell_count = int(current["core_shell_count"])
        rows.append(
            {
                "clue_order": order,
                "clue_id": clue["clue_id"],
                "clue_label": clue["clue_label"],
                "target_features": "+".join(clue["target_features"]),
                "count": count,
                "fraction": count / total_rows,
                "single_phase_count": count - core_shell_count,
                "core_shell_count": core_shell_count,
                "core_shell_fraction": core_shell_count / count,
                "mean_P_core_shell": float(current["probability_sum"]) / count,
                "mean_signed_dominant_contribution": float(
                    current["contribution_sum"]
                )
                / count,
                "mean_absolute_dominant_contribution": float(
                    current["absolute_contribution_sum"]
                )
                / count,
                "mean_dominance_margin": float(current["margin_sum"]) / count,
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.expected_rows <= 0:
        raise ValueError("--expected-rows must be positive")

    import shap

    input_path = args.input.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    bundle = load_frozen_bundle()
    model = bundle["markov_model"]
    explainer = shap.TreeExplainer(model)

    master_path = output_dir / "random_sequences_500k_three_clue_attribution.csv"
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
            "contribution_sum": 0.0,
            "absolute_contribution_sum": 0.0,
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
                    sequence = validate_sequence(raw_line.decode("ascii").strip(), row_id)
                    if sequence in seen_sequences:
                        duplicate_count += 1
                    seen_sequences.add(sequence)
                    sequences.append(sequence)

                row_ids = np.arange(
                    total_rows + 1, total_rows + len(sequences) + 1, dtype=int
                )
                scored = score_batch(bundle, explainer, sequences, row_ids)
                scored.to_csv(
                    master_temp,
                    mode="a",
                    header=not wrote_header,
                    index=False,
                    encoding="utf-8",
                )
                wrote_header = True
                for clue_id, handle in handles.items():
                    selected = scored.loc[
                        scored["dominant_clue_id"].eq(clue_id), "Sequence"
                    ]
                    handle.writelines(f"{sequence}\n" for sequence in selected)
                update_summary(summary, scored)
                total_rows += len(scored)
                minimum_length = min(minimum_length, int(scored["length"].min()))
                maximum_length = max(maximum_length, int(scored["length"].max()))
                if total_rows % 100_000 == 0 or total_rows == args.expected_rows:
                    print(f"Sequences attributed: {total_rows:,}", flush=True)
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
        raise RuntimeError("Attribution-group counts do not sum to input row count")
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

    summary_path = output_dir / "three_clue_attribution_summary.csv"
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
        "partition_name": "dominant TreeSHAP contribution across three mechanistic groups",
        "partition_is_native_rf_multiclass_output": False,
        "attribution_method": (
            "TreeSHAP positive-class probability contribution from the frozen RF"
        ),
        "group_contribution_rule": {
            "heterotypic_drive": "shap_delta_eps",
            "homotypic_stacking": "shap_delta_stack + shap_stack_mean",
            "sequence_context": "shap_C_markov",
        },
        "dominance_rule": "largest absolute signed group contribution",
        "rf_feature_order": list(RF_FEATURES),
        "frozen_rf_feature_importances": {
            name: float(value)
            for name, value in zip(RF_FEATURES, model.feature_importances_)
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
        f"| {row.clue_label} | `{row.target_features}` | {int(row.count):,} | "
        f"{row.fraction:.3%} | {row.mean_P_core_shell:.3f} | "
        f"{row.core_shell_fraction:.3%} | {row.mean_absolute_dominant_contribution:.4f} |"
        for row in summary_frame.itertuples()
    )
    method_path = output_dir / "classification_method_zh.md"
    method_path.write_text(
        "# 50 万随机序列：按 RF 主导作用力归组\n\n"
        "## 分组规则\n\n"
        "冻结的 `physics_markov_rf` 仍是二分类模型，输出 `P(core-shell)`；这里的三组是对每条序列的 RF 决策贡献进行归因后的分组，不是 RF 原生三分类。\n\n"
        "对每条序列使用 TreeSHAP 将正类概率分解到四个 RF 输入特征。三条作用力的合并贡献定义为：异型相互作用 = `shap_delta_eps`；同型堆叠 = `shap_delta_stack + shap_stack_mean`；二阶序列上下文 = `shap_C_markov`。`stack_mean` 是平均堆叠背景，因此并入同型堆叠，不单列第四组。\n\n"
        "比较三类合并贡献的绝对值，绝对值最大的作用力定义为该序列的主导作用力。明细表同时保留带符号贡献：正值表示把 RF 概率推向 Core-shell，负值表示把 RF 概率推向 Single-phase。`dominance_margin` 越大，主导作用力与第二作用力的区分越明显。该归因解释的是模型决策，不是单个作用力的因果证明。\n\n"
        "## 结果汇总\n\n"
        "| 主导作用力 | 合并特征 | 序列数 | 占比 | 平均 P(core-shell) | Core-shell 比例 | 平均主导绝对贡献 |\n"
        "|---|---|---:|---:|---:|---:|---:|\n"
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
