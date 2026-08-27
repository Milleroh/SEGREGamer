"""Partition the 500k sequence library into six prototype-defined regions.

The frozen ``physics_markov_rf`` remains a binary classifier.  This script
first calculates its four input features and P(core-shell), then performs a
mutually exclusive post-RF partition around six predeclared mechanistic
prototypes.  Distances are scaled by training IQR and weighted by the frozen
RF feature importances.

Run from the repository root with::

    PYTHONPATH=model_project .venv/bin/python3 \
        -m scripts.classify_random_sequences_six_mechanisms
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .physics import feature_matrix, normalize_sequence


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "outputs" / "random_sequences_500k.txt"
DEFAULT_OUTPUT_DIR = (
    PROJECT_DIR / "outputs" / "random_sequences_500k_six_mechanism_groups"
)
BUNDLE_PATH = PROJECT_DIR / "artifacts" / "model_bundle.pkl"
EXPECTED_INPUT_ROWS = 500_000
RF_FEATURES = ("delta_eps", "delta_stack", "stack_mean", "C_markov")
RF_THRESHOLD = 0.50


@dataclass(frozen=True)
class MechanismPrototype:
    group_id: str
    group_label: str
    prototype_name: str
    sequence: str
    reference_probability_3dp: float


PROTOTYPES = (
    MechanismPrototype(
        "heterotypic_low",
        "异型低端",
        "NARS_M2",
        "GAAAGAAGCGAATCTGAA",
        0.279,
    ),
    MechanismPrototype(
        "heterotypic_high",
        "异型高端",
        "Seg6",
        "ACTGAAATGGAATCTGAAGAGAATG",
        0.488,
    ),
    MechanismPrototype(
        "homotypic_low",
        "同型低端",
        "hTERC_M2",
        "GAATTGCGAAGAATGAACCT",
        0.135,
    ),
    MechanismPrototype(
        "homotypic_high",
        "同型高端",
        "Seg4",
        "GAGAACATGAACAGGAAATAGAAC",
        0.752,
    ),
    MechanismPrototype(
        "sequence_context_low",
        "序列上下文低端",
        "Seg3",
        "TGCGAATAATCGAACAGAATC",
        0.122,
    ),
    MechanismPrototype(
        "sequence_context_high",
        "序列上下文高端",
        "NARS_M2_mut",
        "AGAAAAGAAGCGAATCTGAAA",
        0.718,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--batch-size", type=int, default=20_000)
    parser.add_argument("--expected-rows", type=int, default=EXPECTED_INPUT_ROWS)
    return parser.parse_args()


def load_frozen_bundle() -> dict[str, object]:
    """Load only the serialized RF/Markov objects; no CNN is needed here."""
    with BUNDLE_PATH.open("rb") as handle:
        bundle = pickle.load(handle)
    if bundle.get("selected_model") != "physics_markov_rf":
        raise RuntimeError(
            "Frozen selected_model must be physics_markov_rf; observed "
            f"{bundle.get('selected_model')!r}"
        )
    required = {
        "markov_context_model",
        "markov_model",
        "training_sequences",
    }
    missing = required.difference(bundle)
    if missing:
        raise RuntimeError(
            "Frozen bundle is missing required entries: "
            + ", ".join(sorted(missing))
        )
    return bundle


def rf_feature_values(
    bundle: dict[str, object], sequences: list[str] | tuple[str, ...]
) -> np.ndarray:
    physics = feature_matrix(sequences)
    context = bundle["markov_context_model"].score_many(sequences)
    return np.column_stack([physics, context])


def training_scales(
    bundle: dict[str, object],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    values = rf_feature_values(bundle, bundle["training_sequences"])
    median = np.median(values, axis=0)
    iqr = np.quantile(values, 0.75, axis=0) - np.quantile(values, 0.25, axis=0)
    if np.any(iqr <= 0):
        bad = [RF_FEATURES[index] for index in np.flatnonzero(iqr <= 0)]
        raise RuntimeError(f"Non-positive training IQR for: {bad}")
    weights = np.asarray(
        bundle["markov_model"].feature_importances_, dtype=np.float64
    )
    if weights.shape != iqr.shape or np.any(weights < 0) or weights.sum() <= 0:
        raise RuntimeError("Invalid frozen RF feature importances")
    return median, iqr, weights


def weighted_distances(
    values: np.ndarray,
    prototype_values: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    standardized = (
        values[:, np.newaxis, :] - prototype_values[np.newaxis, :, :]
    ) / scales[np.newaxis, np.newaxis, :]
    return np.sqrt(
        np.sum(
            standardized**2 * weights[np.newaxis, np.newaxis, :], axis=2
        )
        / weights.sum()
    )


def score_and_assign(
    bundle: dict[str, object],
    sequences: list[str],
    row_ids: np.ndarray,
    prototype_values: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
) -> pd.DataFrame:
    values = rf_feature_values(bundle, sequences)
    probabilities = bundle["markov_model"].predict_proba(values)[:, 1]
    distances = weighted_distances(values, prototype_values, scales, weights)
    ordered = np.argsort(distances, axis=1, kind="stable")
    nearest = ordered[:, 0]
    second = ordered[:, 1]
    row_index = np.arange(len(sequences))

    output = pd.DataFrame(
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
            "mechanism_group_id": [
                PROTOTYPES[index].group_id for index in nearest
            ],
            "mechanism_group_label": [
                PROTOTYPES[index].group_label for index in nearest
            ],
            "nearest_prototype_name": [
                PROTOTYPES[index].prototype_name for index in nearest
            ],
            "nearest_prototype_distance": distances[row_index, nearest],
            "second_nearest_group_id": [
                PROTOTYPES[index].group_id for index in second
            ],
            "second_nearest_distance": distances[row_index, second],
            "assignment_margin": (
                distances[row_index, second] - distances[row_index, nearest]
            ),
        }
    )
    for index, prototype in enumerate(PROTOTYPES):
        output[f"distance_to_{prototype.group_id}"] = distances[:, index]
    return output


def validate_sequence(raw_sequence: str, row_id: int) -> str:
    if not raw_sequence:
        raise ValueError(f"Empty sequence at input row {row_id}")
    sequence = normalize_sequence(raw_sequence)
    if sequence != raw_sequence:
        raise ValueError(
            f"Input row {row_id} is not canonical uppercase DNA: {raw_sequence!r}"
        )
    return sequence


def update_summary(
    summary: dict[str, dict[str, float | int]], frame: pd.DataFrame
) -> None:
    for prototype in PROTOTYPES:
        rows = frame.loc[frame["mechanism_group_id"].eq(prototype.group_id)]
        if rows.empty:
            continue
        current = summary[prototype.group_id]
        probabilities = rows["P_core_shell"].to_numpy(dtype=float)
        distances = rows["nearest_prototype_distance"].to_numpy(dtype=float)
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
        current["distance_sum"] += float(distances.sum())


def finalize_summary(
    summary: dict[str, dict[str, float | int]], total_rows: int
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for order, prototype in enumerate(PROTOTYPES, start=1):
        current = summary[prototype.group_id]
        count = int(current["count"])
        if count == 0:
            raise RuntimeError(f"Mechanism group is empty: {prototype.group_id}")
        core_shell_count = int(current["core_shell_count"])
        rows.append(
            {
                "group_order": order,
                "mechanism_group_id": prototype.group_id,
                "mechanism_group_label": prototype.group_label,
                "prototype_name": prototype.prototype_name,
                "prototype_sequence": prototype.sequence,
                "count": count,
                "fraction": count / total_rows,
                "single_phase_count": count - core_shell_count,
                "core_shell_count": core_shell_count,
                "core_shell_fraction": core_shell_count / count,
                "mean_P_core_shell": float(current["probability_sum"]) / count,
                "min_P_core_shell": float(current["probability_min"]),
                "max_P_core_shell": float(current["probability_max"]),
                "mean_nearest_prototype_distance": (
                    float(current["distance_sum"]) / count
                ),
            }
        )
    return pd.DataFrame(rows)


def write_anchor_audit(
    bundle: dict[str, object],
    anchor_rows: dict[str, list[int]],
    prototype_values: np.ndarray,
    scales: np.ndarray,
    weights: np.ndarray,
    output_path: Path,
) -> pd.DataFrame:
    sequences = [prototype.sequence for prototype in PROTOTYPES]
    scored = score_and_assign(
        bundle,
        sequences,
        np.asarray([anchor_rows[sequence][0] for sequence in sequences]),
        prototype_values,
        scales,
        weights,
    )
    audit = pd.DataFrame(
        {
            "prototype_name": [prototype.prototype_name for prototype in PROTOTYPES],
            "Sequence": sequences,
            "input_occurrence_count": [
                len(anchor_rows[sequence]) for sequence in sequences
            ],
            "input_row_id": scored["row_id"],
            "expected_group_id": [prototype.group_id for prototype in PROTOTYPES],
            "assigned_group_id": scored["mechanism_group_id"],
            "group_assignment_pass": [
                prototype.group_id == assigned
                for prototype, assigned in zip(
                    PROTOTYPES, scored["mechanism_group_id"]
                )
            ],
            "observed_P_core_shell": scored["P_core_shell"],
            "reference_probability_3dp": [
                prototype.reference_probability_3dp for prototype in PROTOTYPES
            ],
            "probability_3dp_pass": [
                round(observed, 3) == prototype.reference_probability_3dp
                for prototype, observed in zip(
                    PROTOTYPES, scored["P_core_shell"]
                )
            ],
            "nearest_prototype_distance": scored["nearest_prototype_distance"],
            "assignment_margin": scored["assignment_margin"],
        }
    )
    audit.to_csv(output_path, index=False)
    return audit


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0:
        raise ValueError("--batch-size must be positive")
    if args.expected_rows <= 0:
        raise ValueError("--expected-rows must be positive")

    bundle = load_frozen_bundle()
    training_median, training_iqr, weights = training_scales(bundle)
    prototype_sequences = tuple(prototype.sequence for prototype in PROTOTYPES)
    prototype_values = rf_feature_values(bundle, prototype_sequences)
    prototype_map = {sequence: [] for sequence in prototype_sequences}

    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = output_dir / "random_sequences_500k_six_mechanism_groups.csv"
    master_temp = master_path.with_suffix(master_path.suffix + ".tmp")
    group_paths = {
        prototype.group_id: output_dir
        / f"{index:02d}_{prototype.group_id}_sequences.txt"
        for index, prototype in enumerate(PROTOTYPES, start=1)
    }
    group_temps = {
        group_id: path.with_suffix(path.suffix + ".tmp")
        for group_id, path in group_paths.items()
    }
    master_temp.unlink(missing_ok=True)
    for path in group_temps.values():
        path.unlink(missing_ok=True)
    summary = {
        prototype.group_id: {
            "count": 0,
            "core_shell_count": 0,
            "probability_sum": 0.0,
            "probability_min": np.inf,
            "probability_max": -np.inf,
            "distance_sum": 0.0,
        }
        for prototype in PROTOTYPES
    }
    seen_sequences: set[str] = set()
    duplicate_count = 0
    input_hash = hashlib.sha256()
    group_handles = {
        group_id: path.open("w", encoding="utf-8")
        for group_id, path in group_temps.items()
    }
    wrote_header = False
    total_rows = 0
    minimum_length = np.inf
    maximum_length = -np.inf

    try:
        with args.input.resolve().open("rb") as input_handle:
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
                    else:
                        seen_sequences.add(sequence)
                    if sequence in prototype_map:
                        prototype_map[sequence].append(row_id)
                    sequences.append(sequence)

                row_ids = np.arange(
                    total_rows + 1, total_rows + len(sequences) + 1, dtype=int
                )
                scored = score_and_assign(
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
                for group_id, handle in group_handles.items():
                    selected = scored.loc[
                        scored["mechanism_group_id"].eq(group_id), "Sequence"
                    ]
                    handle.writelines(f"{sequence}\n" for sequence in selected)
                update_summary(summary, scored)
                total_rows += len(scored)
                minimum_length = min(minimum_length, int(scored["length"].min()))
                maximum_length = max(maximum_length, int(scored["length"].max()))
                if total_rows % 100_000 == 0 or total_rows == args.expected_rows:
                    print(f"Sequences classified: {total_rows:,}", flush=True)
    finally:
        for handle in group_handles.values():
            handle.close()

    if total_rows != args.expected_rows:
        raise RuntimeError(
            f"Expected {args.expected_rows:,} rows, observed {total_rows:,}"
        )
    if duplicate_count or len(seen_sequences) != total_rows:
        raise RuntimeError(
            f"Input uniqueness check failed: {duplicate_count} duplicate rows"
        )
    bad_anchors = {
        sequence: rows for sequence, rows in prototype_map.items() if len(rows) != 1
    }
    if bad_anchors:
        raise RuntimeError(
            "Each prototype must occur exactly once in the input; observed "
            f"{bad_anchors}"
        )

    summary_frame = finalize_summary(summary, total_rows)
    if int(summary_frame["count"].sum()) != total_rows:
        raise RuntimeError("Group counts do not sum to the input row count")

    for group_id, temp_path in group_temps.items():
        observed_lines = sum(1 for _ in temp_path.open(encoding="utf-8"))
        expected_lines = int(
            summary_frame.loc[
                summary_frame["mechanism_group_id"].eq(group_id), "count"
            ].iloc[0]
        )
        if observed_lines != expected_lines:
            raise RuntimeError(
                f"Split-file count mismatch for {group_id}: "
                f"{observed_lines} != {expected_lines}"
            )

    summary_path = output_dir / "mechanism_group_summary.csv"
    summary_frame.to_csv(summary_path, index=False)
    audit_path = output_dir / "prototype_anchor_audit.csv"
    audit = write_anchor_audit(
        bundle,
        prototype_map,
        prototype_values,
        training_iqr,
        weights,
        audit_path,
    )
    if not audit["group_assignment_pass"].all():
        raise RuntimeError("At least one prototype was assigned to the wrong group")
    if not audit["probability_3dp_pass"].all():
        raise RuntimeError("At least one prototype probability failed its 3-dp audit")

    metadata = {
        "input_path": str(args.input.resolve()),
        "input_sha256": input_hash.hexdigest(),
        "input_rows": total_rows,
        "unique_sequences": len(seen_sequences),
        "minimum_sequence_length": int(minimum_length),
        "maximum_sequence_length": int(maximum_length),
        "frozen_model": "physics_markov_rf",
        "rf_output": "binary P(core-shell), threshold 0.50",
        "partition_name": "six prototype-defined mechanistic regions",
        "partition_is_native_rf_multiclass_output": False,
        "assignment_rule": (
            "nearest predeclared prototype by RF-importance-weighted RMS "
            "distance across four frozen RF inputs, each divided by its "
            "training-set IQR"
        ),
        "distance_formula": (
            "sqrt(sum_j(weight_j * ((x_j - prototype_j) / IQR_j)^2) "
            "/ sum_j(weight_j))"
        ),
        "rf_feature_order": list(RF_FEATURES),
        "training_feature_medians": {
            name: float(value)
            for name, value in zip(RF_FEATURES, training_median)
        },
        "training_feature_iqrs": {
            name: float(value) for name, value in zip(RF_FEATURES, training_iqr)
        },
        "frozen_rf_feature_importances": {
            name: float(value) for name, value in zip(RF_FEATURES, weights)
        },
        "prototypes": [
            {
                "group_id": prototype.group_id,
                "group_label": prototype.group_label,
                "prototype_name": prototype.prototype_name,
                "sequence": prototype.sequence,
                "input_row_id": prototype_map[prototype.sequence][0],
                "reference_probability_3dp": prototype.reference_probability_3dp,
                "feature_values": {
                    name: float(value)
                    for name, value in zip(RF_FEATURES, prototype_values[index])
                },
            }
            for index, prototype in enumerate(PROTOTYPES)
        ],
        "validation": {
            "row_count_pass": True,
            "input_unique_pass": True,
            "all_groups_nonempty_pass": True,
            "group_count_sum_pass": True,
            "split_file_counts_pass": True,
            "all_six_prototypes_present_once_pass": True,
            "prototype_group_assignment_pass": True,
            "prototype_probability_3dp_pass": True,
        },
    }
    metadata_path = output_dir / "classification_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    method_path = output_dir / "classification_method_zh.md"
    count_lines = "\n".join(
        f"| {row.mechanism_group_label} | {row.prototype_name} | "
        f"{int(row.count):,} | {row.fraction:.3%} | "
        f"{row.mean_P_core_shell:.3f} |"
        for row in summary_frame.itertuples()
    )
    method_path.write_text(
        "# 50 万随机序列的六机制区域划分\n\n"
        "## 方法边界\n\n"
        "冻结的 `physics_markov_rf` 是二分类模型，只输出 "
        "`P(core-shell)` 及 `Single-phase/Core-shell`。本目录中的六组不是 "
        "RF 原生六分类，而是对 RF 四维输入空间进行的后续机制分区。\n\n"
        "## 分组规则\n\n"
        "六条预声明序列作为六个机制端点原型。对每条候选序列计算 "
        "`delta_eps`、`delta_stack`、`stack_mean` 和 `C_markov`，各特征差异先除以 "
        "86 条训练序列的 IQR，再由冻结 RF 的 feature importance 加权。候选归入加权 "
        "RMS 距离最近的原型，因此六组互斥且穷尽全部输入序列。总表同时保存最近距离、"
        "次近距离、分组余量和到全部六个原型的距离。\n\n"
        "这个规则支持表述为“冻结 RF 评分后，将候选库划分为六个原型定义的机制区域”；"
        "不支持表述为“RF 模型训练出了六个类别”。由于六条序列用于定义区域中心，也不能"
        "把它们描述成在完全独立的六分组规则冻结之后才挑出的代表。\n\n"
        "## 分组结果\n\n"
        "| 机制组 | 原型 | 序列数 | 占比 | 平均 P(core-shell) |\n"
        "|---|---|---:|---:|---:|\n"
        f"{count_lines}\n",
        encoding="utf-8",
    )

    os.replace(master_temp, master_path)
    for group_id, path in group_paths.items():
        os.replace(group_temps[group_id], path)

    print(f"Master table: {master_path}")
    print(f"Summary: {summary_path}")
    print(f"Anchor audit: {audit_path}")
    print(f"Method note: {method_path}")
    print(summary_frame[["mechanism_group_label", "count", "fraction"]].to_string(index=False))


if __name__ == "__main__":
    main()
