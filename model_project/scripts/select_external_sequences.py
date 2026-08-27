"""Select a small, label-blind subset from the frozen external sequence table.

The selection is intentionally different from model fitting or model tuning:
``seg1_6_hterc_nars_selected.csv`` is scored after the production bundle is
frozen, and its labels are never used to decide which rows are selected.

Several label-blind panel strategies are retained for auditability.  The current
three-mechanistic-clue strategy is aligned directly to the frozen
``physics_markov_rf`` inputs: heterotypic drive (``delta_eps``), homotypic
stacking drive (``-delta_stack``), and second-order context (``C_markov``).
Exactly two matched endpoints are selected for each axis, making the six
experimental slots a predeclared 3 x 2 design rather than six top probabilities.
"""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from .data import load_phase_data, trimer_frequency
from .design_candidates import score_batch
from .data import load_training_data
from .physics import feature_matrix, grammar_features, normalize_sequence
from .pipeline import OUTPUT_DIR, load_bundle, predict_with_bundle
from .search_representative_candidates import (
    _scale_values,
    _target_values,
    assign_design_cells,
    derive_design_cells,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_DIR / "data" / "seg1_6_hterc_nars_selected.csv"
DEFAULT_SELECTED_OUTPUT = OUTPUT_DIR / "selected_external_sequences_rf_cell_panel.csv"
DEFAULT_SCREENING_OUTPUT = OUTPUT_DIR / "external_sequence_screening_rf_cell_panel.csv"
DEFAULT_REPORT_OUTPUT = OUTPUT_DIR / "selected_external_sequences_rf_cell_panel.md"
RF_CELL_SELECTED_OUTPUT = OUTPUT_DIR / "selected_external_sequences_rf_cell_panel.csv"
RF_CELL_SCREENING_OUTPUT = OUTPUT_DIR / "external_sequence_screening_rf_cell_panel.csv"
RF_CELL_REPORT_OUTPUT = OUTPUT_DIR / "selected_external_sequences_rf_cell_panel.md"
PSS_PWW_SELECTED_OUTPUT = OUTPUT_DIR / "selected_external_sequences_pss_pww_panel.csv"
PSS_PWW_SCREENING_OUTPUT = OUTPUT_DIR / "external_sequence_screening_pss_pww_panel.csv"
PSS_PWW_REPORT_OUTPUT = OUTPUT_DIR / "selected_external_sequences_pss_pww_panel.md"
THREE_MECHANISTIC_SELECTED_OUTPUT = OUTPUT_DIR / "selected_external_sequences_three_mechanistic_clues.csv"
THREE_MECHANISTIC_SCREENING_OUTPUT = OUTPUT_DIR / "external_sequence_screening_three_mechanistic_clues.csv"
THREE_MECHANISTIC_REPORT_OUTPUT = OUTPUT_DIR / "selected_external_sequences_three_mechanistic_clues.md"

BRANCHES = (
    "physics_probability",
    "grammar_probability",
    "markov_probability",
    "residual_context_probability",
)
POSITIVE_THRESHOLD = 0.50
NEGATIVE_THRESHOLD = 0.20
CONSENSUS_COUNT = len(BRANCHES)
MAX_HOMOPOLYMER_RUN = 4
CONTEXT_NEUTRAL_LIMIT = 0.20
RF_CELL_COUNT = 6
PSS_PWW_PANEL_COUNT = 6
PSS_PWW_CLASS_NAMES = ("No", "Yes", "Precipitates")
THREE_MECHANISTIC_PANEL_COUNT = 6
THREE_MECHANISTIC_PAIR_SIZE = 2
MARKOV_RF_FEATURE_NAMES = (
    "delta_eps",
    "delta_stack",
    "stack_mean",
    "C_markov",
)
MECHANISTIC_TARGET_MIN_IQR = 0.35
MECHANISTIC_CONTROL_MAX_IQR = 0.80
PSS_PWW_FEATURE_NAMES = (
    "delta_eps",
    "delta_stack",
    "stack_mean",
    "length",
    "P_SS",
    "P_WW",
)
RF_CELL_DISTANCE_FEATURES = (
    "delta_eps",
    "delta_stack",
    "stack_mean",
    "C_markov",
)

RF_CELL_ROLES = {
    "low__negative": "低物理强度 + 负向序列语法",
    "mid__negative": "中等物理强度 + 负向序列语法",
    "mid__neutral": "中等物理强度 + 中性序列语法",
    "mid__positive": "中等物理强度 + 正向序列语法",
    "high__neutral": "高物理强度 + 中性序列语法",
    "high__positive": "高物理强度 + 正向序列语法",
}


def _normalize_external_sequences(sequences: pd.Series) -> pd.Series:
    """Normalize candidate inputs before identity or novelty checks."""
    if sequences.isna().any():
        raise ValueError("External table contains an empty sequence")
    normalized = sequences.map(normalize_sequence)
    if normalized.duplicated().any():
        duplicates = normalized.loc[normalized.duplicated()].tolist()
        raise ValueError(
            "External table contains duplicated normalized sequences: "
            f"{duplicates}"
        )
    return normalized


def _read_external(path: str | Path) -> pd.DataFrame:
    """Read only normalized sequences and discard all row metadata."""
    raw = pd.read_csv(path)
    if "Sequence" not in raw.columns:
        raise ValueError("External table must contain a Sequence column")
    sequences = _normalize_external_sequences(raw["Sequence"])
    return pd.DataFrame(
        {
            "sequence_index": np.arange(1, len(sequences) + 1),
            "Sequence": sequences.to_numpy(),
        }
    )


def _branch_consensus(scored: pd.DataFrame) -> pd.DataFrame:
    output = scored.copy()
    output["positive_branch_count"] = (output[list(BRANCHES)] >= POSITIVE_THRESHOLD).sum(axis=1)
    output["negative_branch_count"] = (output[list(BRANCHES)] < POSITIVE_THRESHOLD).sum(axis=1)
    output["branch_consensus"] = np.select(
        [
            output["positive_branch_count"] == CONSENSUS_COUNT,
            output["negative_branch_count"] == CONSENSUS_COUNT,
        ],
        ["positive", "negative"],
        default="mixed",
    )
    output["selection_hard_constraints_ok"] = (
        output["acceptable"].astype(bool)
        & output["in_physics_distribution"].astype(bool)
        & (output["max_homopolymer_run"] <= MAX_HOMOPOLYMER_RUN)
    )
    return output


def score_external_table(frame: pd.DataFrame, bundle: dict[str, object] | None = None) -> pd.DataFrame:
    """Score normalized, training-disjoint rows using only their sequences."""
    bundle = bundle or load_bundle()
    if "Sequence" not in frame.columns:
        raise ValueError("External table must contain a Sequence column")
    output = frame.reset_index(drop=True).copy()
    output["Sequence"] = _normalize_external_sequences(output["Sequence"])
    training_sequences = {
        normalize_sequence(sequence) for sequence in bundle["training_sequences"]
    }
    overlap = output.loc[
        output["Sequence"].isin(training_sequences), "Sequence"
    ].tolist()
    if overlap:
        raise ValueError(
            "External table contains sequences present in the frozen training set: "
            + ", ".join(overlap)
        )
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in bundle["training_sequences"]]
    )
    scored = score_batch(
        bundle,
        output["Sequence"].tolist(),
        training_trimers,
        source="external_target_table",
    )
    for column in scored.columns:
        if column != "Sequence":
            output[column] = scored[column].to_numpy()
    output = output.drop(columns=["source"], errors="ignore")
    return _branch_consensus(output)


def _training_design_reference(
    bundle: dict[str, object],
) -> tuple[pd.DataFrame, tuple[str, ...], pd.DataFrame, dict[str, float], dict[str, float]]:
    """Build the RF-cell reference using training data only."""
    training = load_training_data()
    training_trimers = np.vstack(
        [trimer_frequency(sequence) for sequence in training["Sequence"]]
    )
    training_scored = score_batch(
        bundle,
        training["Sequence"].tolist(),
        training_trimers,
        source="training_reference",
    )
    epsilon_lower, epsilon_upper = np.quantile(
        training_scored["delta_eps"].to_numpy(dtype=float),
        [1.0 / 3.0, 2.0 / 3.0],
    )
    training_cells = assign_design_cells(
        training_scored,
        epsilon_lower,
        epsilon_upper,
    )
    design_cells, occupancy = derive_design_cells(training_cells)
    if len(design_cells) != RF_CELL_COUNT:
        raise RuntimeError(
            f"Expected {RF_CELL_COUNT} supported RF cells, got {len(design_cells)}"
        )
    occupancy["epsilon_lower_tertile_training"] = float(epsilon_lower)
    occupancy["epsilon_upper_tertile_training"] = float(epsilon_upper)
    occupancy["context_neutral_limit"] = CONTEXT_NEUTRAL_LIMIT
    return (
        training_scored,
        design_cells,
        occupancy,
        _target_values(training_scored),
        _scale_values(training_scored),
    )


def _add_rf_cell_scores(
    scored: pd.DataFrame,
    training_scored: pd.DataFrame,
    design_cells: tuple[str, ...],
    occupancy: pd.DataFrame,
    targets: dict[str, float],
    scales: dict[str, float],
) -> pd.DataFrame:
    """Assign rows to RF cells and score representative quality."""
    output = scored.copy()
    epsilon_lower, epsilon_upper = np.quantile(
        training_scored["delta_eps"].to_numpy(dtype=float),
        [1.0 / 3.0, 2.0 / 3.0],
    )
    output["design_cell"] = assign_design_cells(
        output,
        epsilon_lower,
        epsilon_upper,
    ).to_numpy()
    output["rf_cell_supported"] = output["design_cell"].isin(design_cells)
    output["training_cell_count"] = output["design_cell"].map(
        occupancy.set_index("design_cell")["training_count"]
    )

    distance = np.full(len(output), np.inf, dtype=float)
    for cell in design_cells:
        mask = output["design_cell"].to_numpy() == cell
        if not np.any(mask):
            continue
        epsilon_name, context_name = cell.split("__")
        context_target = {
            "negative": targets["negative_context"],
            "neutral": targets["neutral_context"],
            "positive": targets["positive_context"],
        }[context_name]
        epsilon_target = {
            "low": targets["low_eps"],
            "mid": targets["mid_eps"],
            "high": targets["high_eps"],
        }[epsilon_name]
        delta = np.column_stack(
            [
                (
                    output.loc[mask, "delta_eps"].to_numpy(dtype=float)
                    - epsilon_target
                )
                / scales["delta_eps"],
                (
                    output.loc[mask, "delta_stack"].to_numpy(dtype=float)
                    - targets["delta_stack"]
                )
                / scales["delta_stack"],
                (
                    output.loc[mask, "stack_mean"].to_numpy(dtype=float)
                    - targets["stack_mean"]
                )
                / scales["stack_mean"],
                (
                    output.loc[mask, "C_markov"].to_numpy(dtype=float)
                    - context_target
                )
                / scales["C_markov"],
            ]
        )
        distance[mask] = np.sqrt(np.mean(delta**2, axis=1))

    output["distance_to_rf_cell_center"] = distance
    output["rf_cell_representative_score"] = (
        -output["distance_to_rf_cell_center"]
        + 0.10 * output["novelty"].to_numpy(dtype=float)
        - 0.25 * output["uncertainty"].to_numpy(dtype=float)
    )
    return output


def select_rf_cell_panel(
    scored: pd.DataFrame,
    bundle: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select one sequence from each of six training-supported RF cells.

    Selection is sequence-only.  External names, IDs, labels, and row metadata
    are not used.  The RF-cell definitions and target centers are derived from
    the training set and the frozen bundle before external rows are ranked.
    """
    bundle = bundle or load_bundle()
    training_scored, design_cells, occupancy, targets, scales = (
        _training_design_reference(bundle)
    )
    ranked = _add_rf_cell_scores(
        scored,
        training_scored,
        design_cells,
        occupancy,
        targets,
        scales,
    )
    selected_parts: list[pd.DataFrame] = []
    for cell in design_cells:
        pool = ranked.loc[
            ranked["rf_cell_supported"]
            & (ranked["design_cell"] == cell)
            & ranked["selection_hard_constraints_ok"]
        ].copy()
        if pool.empty:
            raise ValueError(
                f"No acceptable external sequence occupies supported RF cell {cell}"
            )
        pool = pool.sort_values(
            [
                "rf_cell_representative_score",
                "uncertainty",
                "novelty",
                "probability",
            ],
            ascending=[False, True, False, False],
            kind="mergesort",
        )
        selected_parts.append(pool.head(1))

    selected = pd.concat(selected_parts, ignore_index=True)
    cell_order = {cell: index for index, cell in enumerate(design_cells, start=1)}
    selected["cell_rank"] = selected["design_cell"].map(cell_order)
    selected = selected.sort_values("cell_rank").reset_index(drop=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected["selection_role"] = "rf_cell_representative"
    selected["rf_cell_role"] = selected["design_cell"].map(RF_CELL_ROLES)
    selected["selection_rule"] = "six_top_training_occupancy_rf_cells"
    selected["selection_reason"] = selected.apply(
        lambda row: (
            f"代表 RF 特征单元 {row['design_cell']}：该单元在训练集有 "
            f"{int(row['training_cell_count'])} 条序列支持，位于训练支持度前 6；"
            f"候选到该单元中心的标准化距离为 "
            f"{row['distance_to_rf_cell_center']:.3f}，"
            f"RF 不确定性为 {row['uncertainty']:.3f}，"
            f"新颖度为 {row['novelty']:.3f}；"
            "在该单元内按“接近中心、低不确定性、避免重复”规则排名第一。"
        ),
        axis=1,
    )
    selected["length"] = selected["Sequence"].map(len)
    ranked["selected"] = ranked["Sequence"].isin(selected["Sequence"])
    selected = selected.drop(columns=["cell_rank"])
    return selected, ranked, occupancy


def select_sequences(
    scored: pd.DataFrame,
    include_negative_control: bool = False,
    positive_count: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select five high-confidence positives and optionally one negative control.

    Selection uses only frozen-model outputs and hard sequence-quality checks.
    No sequence name, identifier, source field, or experimental label is read.
    """
    if "selection_hard_constraints_ok" not in scored.columns:
        scored = _branch_consensus(scored)
    positive_pool = scored.loc[
        scored["selection_hard_constraints_ok"]
        & (scored["probability"] >= POSITIVE_THRESHOLD)
        & (scored["positive_branch_count"] == CONSENSUS_COUNT)
    ].copy()
    positive_pool = positive_pool.sort_values(
        ["probability", "uncertainty", "high_core_shell_score"],
        ascending=[False, True, False],
        kind="mergesort",
    ).copy()
    positive_pool["positive_rank"] = np.arange(1, len(positive_pool) + 1)
    if len(positive_pool) < positive_count:
        raise ValueError(
            f"Only {len(positive_pool)} candidates pass the positive gate; "
            f"cannot select {positive_count}."
        )
    selected_positive = positive_pool.head(positive_count).copy()
    selected_positive["selection_role"] = "primary_positive"
    selected_positive["selection_reason"] = selected_positive.apply(
        lambda row: (
            "通过严格阳性门槛：冻结模型 P(core-shell)="
            f"{row['probability']:.3f} >= {POSITIVE_THRESHOLD:.2f}，"
            f"4/4 分支模型 >= {POSITIVE_THRESHOLD:.2f}；"
            "物理特征在训练分布容差内，最长同碱基跑段 <= 4；"
            f"按概率排序为阳性候选第 {int(row['positive_rank'])}/{len(positive_pool)}。"
        ),
        axis=1,
    )

    selected_parts = [selected_positive]
    if include_negative_control:
        negative_pool = scored.loc[
            scored["selection_hard_constraints_ok"]
            & (scored["probability"] <= NEGATIVE_THRESHOLD)
            & (scored["negative_branch_count"] == CONSENSUS_COUNT)
        ].copy()
        negative_pool = negative_pool.sort_values(
            ["probability", "uncertainty", "low_single_phase_score"],
            ascending=[True, True, False],
            kind="mergesort",
        )
        if negative_pool.empty:
            raise ValueError("No candidate passes the strict negative-control gate.")
        negative = negative_pool.head(1).copy()
        negative["selection_role"] = "negative_control"
        negative["selection_reason"] = negative.apply(
            lambda row: (
                "作为单相阴性对照：冻结模型 P(core-shell)="
                f"{row['probability']:.3f} <= {NEGATIVE_THRESHOLD:.2f}，"
                f"0/4 分支模型达到 {POSITIVE_THRESHOLD:.2f}（四个分支均低于该阈值）；"
                "物理特征在训练分布容差内，最长同碱基跑段 <= 4；"
                "在满足阴性门槛者中概率最低。"
            ),
            axis=1,
        )
        selected_parts.append(negative)

    selected = pd.concat(selected_parts, ignore_index=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected["selection_rule"] = (
        "5_positive_consensus" if not include_negative_control else "5_positive_consensus_plus_1_negative_control"
    )

    # Add a stable audit rank to every row without using labels.
    screening = scored.copy()
    positive_rank = positive_pool[["positive_rank"]].copy()
    screening["positive_rank"] = np.nan
    screening.loc[positive_rank.index, "positive_rank"] = positive_rank["positive_rank"].to_numpy()
    screening["selected"] = screening["Sequence"].isin(selected["Sequence"])
    return selected, screening



def _pss_pww_features(sequences: list[str] | np.ndarray) -> np.ndarray:
    """Canonical physical + length + PSS/PWW features used by the exploratory RF."""
    normalized = np.asarray(sequences, dtype=str)
    physics = feature_matrix(normalized)
    lengths = np.asarray([len(sequence) for sequence in normalized], dtype=float)[:, None]
    grammar = np.asarray(
        [grammar_features(sequence) for sequence in normalized], dtype=float
    )
    return np.column_stack([physics, lengths, grammar])


def _pss_pww_rf(seed: int = 20260714) -> RandomForestClassifier:
    """Reconstruct the canonical three-state PSS/PWW RF specification."""
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
    )


def _tertile(values: np.ndarray, boundaries: np.ndarray) -> np.ndarray:
    return np.where(
        values <= boundaries[0],
        "low",
        np.where(values <= boundaries[1], "mid", "high"),
    )


def _add_pss_pww_scores(
    scored: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, RandomForestClassifier, dict[str, object]]:
    """Score candidates with the canonical three-state PSS/PWW RF.

    The external frame has already been reduced to nucleotide sequences. The
    training labels are used only to fit this exploratory model and define
    training-supported PSS/PWW cells; no external label is read.
    """
    training = load_phase_data()
    training_features = _pss_pww_features(training["Sequence"].to_numpy())
    candidate_features = _pss_pww_features(scored["Sequence"].to_numpy())
    model = _pss_pww_rf().fit(training_features, training["phase_target"].to_numpy())
    probability = model.predict_proba(candidate_features)
    class_to_column = {int(value): index for index, value in enumerate(model.classes_)}

    output = scored.copy()
    for class_index, class_name in enumerate(PSS_PWW_CLASS_NAMES):
        output[f"pss_pww_probability_{class_name}"] = probability[
            :, class_to_column[class_index]
        ]
    output["pss_pww_predicted_phase"] = [
        PSS_PWW_CLASS_NAMES[int(value)]
        for value in model.classes_[np.argmax(probability, axis=1)]
    ]
    entropy = -np.sum(
        probability * np.log(np.clip(probability, 1e-12, 1.0)), axis=1
    )
    output["pss_pww_entropy"] = entropy
    output["pss_pww_max_probability"] = probability.max(axis=1)

    pss_boundaries = np.quantile(training_features[:, 4], [1.0 / 3.0, 2.0 / 3.0])
    pww_boundaries = np.quantile(training_features[:, 5], [1.0 / 3.0, 2.0 / 3.0])
    training_pss_bin = _tertile(training_features[:, 4], pss_boundaries)
    training_pww_bin = _tertile(training_features[:, 5], pww_boundaries)
    candidate_pss_bin = _tertile(candidate_features[:, 4], pss_boundaries)
    candidate_pww_bin = _tertile(candidate_features[:, 5], pww_boundaries)
    training_cell = np.char.add(
        np.char.add(training_pss_bin, "__"), training_pww_bin
    )
    candidate_cell = np.char.add(
        np.char.add(candidate_pss_bin, "__"), candidate_pww_bin
    )
    output["pss_pww_cell"] = candidate_cell
    output["pss_pww_training_cell_count"] = output["pss_pww_cell"].map(
        pd.Series(training_cell).value_counts()
    )

    scaler = StandardScaler().fit(training_features[:, 4:6])
    centroids = {
        cell: training_features[training_cell == cell, 4:6].mean(axis=0)
        for cell in np.unique(candidate_cell)
    }
    cell_distance = np.zeros(len(output), dtype=float)
    for cell, centroid in centroids.items():
        mask = candidate_cell == cell
        cell_distance[mask] = np.linalg.norm(
            scaler.transform(candidate_features[mask, 4:6])
            - scaler.transform(centroid.reshape(1, -1)),
            axis=1,
        )
    output["pss_pww_cell_distance"] = cell_distance

    occupancy_rows = []
    for cell in sorted(set(training_cell) | set(candidate_cell)):
        occupancy_rows.append(
            {
                "pss_pww_cell": cell,
                "training_count": int(np.sum(training_cell == cell)),
                "external_count": int(np.sum(candidate_cell == cell)),
                "external_occupied": bool(np.any(candidate_cell == cell)),
            }
        )
    occupancy = pd.DataFrame(occupancy_rows)
    occupancy["training_occupancy_rank"] = (
        occupancy["training_count"].rank(method="min", ascending=False).astype(int)
    )
    metadata = {
        "training_features": training_features,
        "candidate_features": candidate_features,
        "model": model,
        "feature_importance": dict(
            zip(PSS_PWW_FEATURE_NAMES, model.feature_importances_)
        ),
        "pss_boundaries": pss_boundaries,
        "pww_boundaries": pww_boundaries,
        "training_cell": training_cell,
        "candidate_cell": candidate_cell,
    }
    return output, occupancy, model, metadata


def select_pss_pww_panel(
    scored: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Select a six-sequence PSS/PWW-informed validation panel.

    The first stage covers every PSS/PWW cell occupied by the external table
    (or, if there are more than six, the six most training-supported occupied
    cells). If fewer than six cells are occupied, remaining slots are filled
    by deterministic farthest-first selection in the RF-importance-weighted
    six-feature space.
    """
    scored, occupancy, model, metadata = _add_pss_pww_scores(scored)
    eligible = scored.loc[scored["selection_hard_constraints_ok"]].copy()
    for col in eligible.select_dtypes(include="string").columns:
        eligible[col] = eligible[col].astype(str)
    if len(eligible) < PSS_PWW_PANEL_COUNT:
        raise ValueError(
            f"Only {len(eligible)} eligible PSS/PWW candidates; "
            f"cannot select {PSS_PWW_PANEL_COUNT}."
        )

    external_occupied = (
        occupancy.loc[occupancy["external_occupied"]]
        .sort_values(
            ["training_count", "pss_pww_cell"],
            ascending=[False, True],
            kind="mergesort",
        )["pss_pww_cell"]
        .tolist()
    )
    target_cells = external_occupied[:PSS_PWW_PANEL_COUNT]
    selected_indices: list[int] = []
    cell_rep_indices: set[int] = set()
    for cell in target_cells:
        pool = eligible.loc[eligible["pss_pww_cell"] == cell].copy()
        if pool.empty:
            continue
        pool = pool.sort_values(
            [
                "pss_pww_cell_distance",
                "pss_pww_entropy",
                "novelty",
                "pss_pww_max_probability",
            ],
            ascending=[True, True, False, False],
            kind="mergesort",
        )
        index = int(pool.index[0])
        selected_indices.append(index)
        cell_rep_indices.add(index)

    training_features = metadata["training_features"]
    candidate_features = metadata["candidate_features"]
    scaler = StandardScaler().fit(training_features)
    weighted_features = scaler.transform(candidate_features) * np.sqrt(
        model.feature_importances_
    )
    while len(selected_indices) < PSS_PWW_PANEL_COUNT:
        remaining = [
            int(index)
            for index in eligible.index
            if int(index) not in selected_indices
        ]
        if not remaining:
            raise ValueError("Not enough remaining candidates for PSS/PWW completion")
        distances = np.linalg.norm(
            weighted_features[:, None, :]
            - weighted_features[np.asarray(selected_indices)][None, :, :],
            axis=2,
        )
        min_distance = distances.min(axis=1)
        remaining.sort(
            key=lambda index: (
                -float(min_distance[index]),
                float(scored.loc[index, "pss_pww_entropy"]),
                -float(scored.loc[index, "novelty"]),
                index,
            )
        )
        selected_indices.append(remaining[0])

    selected = scored.loc[selected_indices].copy()
    selected["pss_pww_selection_stage"] = [
        "cell_representative"
        if int(index) in cell_rep_indices
        else "rf_weighted_maximin_completion"
        for index in selected.index
    ]
    selected = selected.reset_index(drop=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected["selection_role"] = "pss_pww_validation_panel"
    selected["selection_rule"] = (
        "all_external_pss_pww_cells_then_rf_weighted_maximin_to_six"
    )

    # For each selected row, record its nearest other panel point in the
    # RF-importance-weighted feature space as a reproducible completion audit.
    panel_positions = {int(index): position for position, index in enumerate(selected_indices)}
    panel_distances = np.linalg.norm(
        weighted_features[np.asarray(selected_indices)][:, None, :]
        - weighted_features[np.asarray(selected_indices)][None, :, :],
        axis=2,
    )
    nearest_other = np.full(len(selected_indices), 0.0)
    for position in range(len(selected_indices)):
        values = np.delete(panel_distances[position], position)
        nearest_other[position] = float(values.min()) if len(values) else 0.0
    selected["rf_weighted_nearest_panel_distance"] = nearest_other
    selected["selection_reason"] = selected.apply(
        lambda row: (
            f"PSS/PWW 单元 {row['pss_pww_cell']}：训练集有 "
            f"{int(row['pss_pww_training_cell_count'])} 条支持，"
            f"候选到该单元中心的标准化距离为 {row['pss_pww_cell_distance']:.3f}；"
            "在该单元内按接近中心、低三状态熵和新颖度规则选为代表。"
            if row["pss_pww_selection_stage"] == "cell_representative"
            else (
                "当前外部表只有四个被占用的 PSS/PWW 单元；该序列用于填补剩余 panel 名额，"
                "其与其他选定序列的 RF-importance 加权最近距离为 "
                f"{row['rf_weighted_nearest_panel_distance']:.3f}，"
                f"三状态熵为 {row['pss_pww_entropy']:.3f}，因此提供额外模型空间覆盖。"
            )
        ),
        axis=1,
    )
    selected["length"] = selected["Sequence"].map(len)
    scored["selected"] = scored["Sequence"].isin(selected["Sequence"])
    occupancy["selected_cell_representative"] = occupancy["pss_pww_cell"].isin(
        selected.loc[
            selected["pss_pww_selection_stage"] == "cell_representative",
            "pss_pww_cell",
        ]
    )
    metadata["selected_cell_count"] = len(target_cells)
    metadata["target_cells"] = target_cells
    return selected, scored, occupancy, metadata


def _add_mechanistic_axes(scored: pd.DataFrame) -> pd.DataFrame:
    """Add interpretable orientations of the frozen Markov-RF features."""
    output = scored.copy()
    output["length"] = output["Sequence"].astype(str).str.len()
    output["heterotypic_drive"] = output["delta_eps"].astype(float)
    # delta_stack is negative in the current convention; reversing its sign
    # makes the higher endpoint mean stronger homotypic stacking drive.
    output["homotypic_drive"] = -output["delta_stack"].astype(float)
    return output


def _markov_mechanistic_reference(
    bundle: dict[str, object],
) -> tuple[dict[str, float], dict[str, float], dict[str, object]]:
    """Derive RF weights and robust scales from frozen training data only."""
    selected_model = str(bundle.get("selected_model", ""))
    if selected_model != "physics_markov_rf":
        raise ValueError(
            "Three-mechanistic-clue selection requires frozen physics_markov_rf; "
            f"bundle selected_model={selected_model!r}"
        )
    training = predict_with_bundle(bundle, bundle["training_sequences"])
    feature_importance = {
        name: float(value)
        for name, value in zip(
            MARKOV_RF_FEATURE_NAMES,
            bundle["markov_model"].feature_importances_,
        )
    }
    scales: dict[str, float] = {}
    for feature in MARKOV_RF_FEATURE_NAMES:
        q25, q75 = np.quantile(training[feature].to_numpy(dtype=float), [0.25, 0.75])
        scales[feature] = max(float(q75 - q25), 1e-6)
    metadata: dict[str, object] = {
        "frozen_model": selected_model,
        "feature_importance": feature_importance,
        "pair_scales": scales,
        "training_sequence_count": int(len(training)),
        "target_min_iqr": MECHANISTIC_TARGET_MIN_IQR,
        "control_max_iqr": MECHANISTIC_CONTROL_MAX_IQR,
    }
    return feature_importance, scales, metadata


def _mechanistic_feature_name(column: str) -> str:
    return {
        "heterotypic_drive": "delta_eps",
        "homotypic_drive": "delta_stack",
    }.get(column, column)


def _normalized_pair_differences(
    left: pd.Series,
    right: pd.Series,
    columns: tuple[str, ...],
    scales: dict[str, float],
) -> dict[str, float]:
    differences: dict[str, float] = {}
    for column in columns:
        feature = _mechanistic_feature_name(column)
        differences[column] = abs(float(left[column]) - float(right[column])) / scales[
            feature
        ]
    return differences


def _rf_weighted_match_score(
    differences: dict[str, float],
    columns: tuple[str, ...],
    feature_importance: dict[str, float],
) -> float:
    weights = np.asarray(
        [feature_importance[_mechanistic_feature_name(column)] for column in columns],
        dtype=float,
    )
    values = np.asarray([differences[column] for column in columns], dtype=float)
    if not np.any(weights > 0):
        return float(values.mean())
    return float(np.average(values, weights=weights))


def _make_mechanistic_pair(
    scored: pd.DataFrame,
    left_index: int,
    right_index: int,
    clue_id: int,
    clue_name: str,
    pair_id: str,
    target_column: str,
    control_columns: tuple[str, ...],
    scales: dict[str, float],
    feature_importance: dict[str, float],
) -> dict[str, object]:
    left = scored.loc[left_index]
    right = scored.loc[right_index]
    differences = _normalized_pair_differences(
        left,
        right,
        control_columns,
        scales,
    )
    raw_differences = {
        column: abs(float(left[column]) - float(right[column]))
        for column in control_columns
    }
    target_difference = abs(float(left[target_column]) - float(right[target_column]))
    target_feature_key = _mechanistic_feature_name(target_column)
    target_difference_normalized = target_difference / scales[target_feature_key]
    background_mismatch = _rf_weighted_match_score(
        differences,
        control_columns,
        feature_importance,
    )
    target_feature = {
        "homotypic_drive": "homotypic_drive (-delta_stack)",
        "heterotypic_drive": "delta_eps",
        "C_markov": "C_markov",
    }[target_column]
    return {
        "clue_id": clue_id,
        "clue_name": clue_name,
        "pair_id": pair_id,
        "target_column": target_column,
        "target_feature": target_feature,
        "target_feature_key": target_feature_key,
        "target_rf_importance": feature_importance[target_feature_key],
        "left_index": left_index,
        "right_index": right_index,
        "target_difference": target_difference,
        "target_difference_normalized": target_difference_normalized,
        "control_columns": control_columns,
        "control_differences": differences,
        "control_raw_differences": raw_differences,
        "max_control_difference_normalized": max(differences.values()),
        "rf_weighted_match_score": background_mismatch,
        "pair_utility": target_difference_normalized / (1.0 + background_mismatch),
    }


def _pair_sequence_index_key(
    scored: pd.DataFrame,
    pair: dict[str, object],
) -> tuple[int, int]:
    return tuple(
        sorted(
            [
                int(scored.loc[int(pair["left_index"]), "sequence_index"]),
                int(scored.loc[int(pair["right_index"]), "sequence_index"]),
            ]
        )
    )


def _ordered_pair_indices(
    scored: pd.DataFrame,
    pair: dict[str, object],
) -> list[int]:
    indices = [int(pair["left_index"]), int(pair["right_index"])]
    target_column = str(pair["target_column"])
    return sorted(
        indices,
        key=lambda index: (
            float(scored.loc[index, target_column]),
            int(scored.loc[index, "sequence_index"]),
        ),
    )


def _mechanistic_pair_pool(
    scored: pd.DataFrame,
    clue_id: int,
    clue_name: str,
    pair_id: str,
    target_column: str,
    control_columns: tuple[str, ...],
    scales: dict[str, float],
    feature_importance: dict[str, float],
) -> list[dict[str, object]]:
    """Enumerate pairs passing predeclared target and background thresholds."""
    eligible = scored.loc[scored["selection_hard_constraints_ok"]].copy()
    pairs: list[dict[str, object]] = []
    for left_index, right_index in combinations(eligible.index.tolist(), 2):
        pair = _make_mechanistic_pair(
            scored,
            int(left_index),
            int(right_index),
            clue_id,
            clue_name,
            pair_id,
            target_column,
            control_columns,
            scales,
            feature_importance,
        )
        if float(pair["target_difference_normalized"]) < MECHANISTIC_TARGET_MIN_IQR:
            continue
        if float(pair["max_control_difference_normalized"]) > MECHANISTIC_CONTROL_MAX_IQR:
            continue
        pairs.append(pair)
    pairs.sort(
        key=lambda pair: (
            -float(pair["pair_utility"]),
            -float(pair["target_difference_normalized"]),
            float(pair["rf_weighted_match_score"]),
            _pair_sequence_index_key(scored, pair),
        )
    )
    return pairs


def _select_global_disjoint_panel(
    scored: pd.DataFrame,
    pair_pools: tuple[
        list[dict[str, object]],
        list[dict[str, object]],
        list[dict[str, object]],
    ],
) -> tuple[dict[str, object], dict[str, object], dict[str, object]]:
    """Maximize total pair utility subject to six unique sequences."""
    feasible: list[
        tuple[
            tuple[float, float, tuple[int, ...], tuple[tuple[int, int], ...]],
            tuple[dict[str, object], dict[str, object], dict[str, object]],
        ]
    ] = []
    for panel in product(*pair_pools):
        row_indices = [
            int(index)
            for pair in panel
            for index in (pair["left_index"], pair["right_index"])
        ]
        if len(set(row_indices)) != THREE_MECHANISTIC_PANEL_COUNT:
            continue
        utilities = [float(pair["pair_utility"]) for pair in panel]
        sequence_indices = tuple(
            sorted(int(scored.loc[index, "sequence_index"]) for index in row_indices)
        )
        pair_indices = tuple(_pair_sequence_index_key(scored, pair) for pair in panel)
        # Negative utility terms let ordinary ascending tuple order implement
        # maximum total utility, then maximum weakest-pair utility.
        key = (-sum(utilities), -min(utilities), sequence_indices, pair_indices)
        feasible.append((key, panel))
    if not feasible:
        raise ValueError("Could not construct three disjoint Markov-RF mechanistic pairs")
    feasible.sort(key=lambda item: item[0])
    return feasible[0][1]


def select_three_mechanistic_clues_panel(
    scored: pd.DataFrame,
    bundle: dict[str, object] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, object]], dict[str, object]]:
    """Select three disjoint, label-blind pairs in frozen Markov-RF space.

    Exactly six sequences are selected because the design contains three model-
    aligned mechanistic axes and each axis requires two endpoints.  Every pair
    must differ by at least 0.35 training IQR on its target axis while each of
    the other frozen RF features differs by no more than 0.80 training IQR.
    Among all feasible combinations, the algorithm globally maximizes summed
    target-contrast/background-match utility with six mutually distinct rows.
    """
    bundle = bundle or load_bundle()
    scored = _add_mechanistic_axes(scored)
    feature_importance, scales, metadata = _markov_mechanistic_reference(bundle)

    axis_specs = (
        {
            "clue_id": 1,
            "clue_name": "Heterotypic drive axis",
            "pair_id": "HETEROTYPIC",
            "target_column": "heterotypic_drive",
            "control_columns": ("homotypic_drive", "stack_mean", "C_markov"),
        },
        {
            "clue_id": 2,
            "clue_name": "Homotypic stacking axis",
            "pair_id": "HOMOTYPIC",
            "target_column": "homotypic_drive",
            "control_columns": ("heterotypic_drive", "stack_mean", "C_markov"),
        },
        {
            "clue_id": 3,
            "clue_name": "Second-order Markov context axis",
            "pair_id": "MARKOV_CONTEXT",
            "target_column": "C_markov",
            "control_columns": (
                "heterotypic_drive",
                "homotypic_drive",
                "stack_mean",
            ),
        },
    )
    pair_pools = tuple(
        _mechanistic_pair_pool(
            scored,
            int(spec["clue_id"]),
            str(spec["clue_name"]),
            str(spec["pair_id"]),
            str(spec["target_column"]),
            tuple(spec["control_columns"]),
            scales,
            feature_importance,
        )
        for spec in axis_specs
    )
    if any(not pool for pool in pair_pools):
        missing = [
            str(spec["pair_id"])
            for spec, pool in zip(axis_specs, pair_pools)
            if not pool
        ]
        raise ValueError(f"No eligible mechanistic pairs for: {', '.join(missing)}")
    chosen = _select_global_disjoint_panel(scored, pair_pools)

    selected_parts: list[pd.DataFrame] = []
    pair_audit: list[dict[str, object]] = []
    for pair in chosen:
        ordered_indices = _ordered_pair_indices(scored, pair)
        target_column = str(pair["target_column"])
        target_values = [float(scored.loc[index, target_column]) for index in ordered_indices]
        target_low, target_high = target_values
        for pair_role, index in zip(("lower_endpoint", "higher_endpoint"), ordered_indices):
            row = scored.loc[[index]].copy()
            row["clue_id"] = int(pair["clue_id"])
            row["clue_name"] = str(pair["clue_name"])
            row["pair_id"] = str(pair["pair_id"])
            row["pair_role"] = pair_role
            row["target_feature"] = str(pair["target_feature"])
            row["target_feature_rf_importance"] = float(pair["target_rf_importance"])
            row["target_pair_contrast"] = float(pair["target_difference"])
            row["target_pair_contrast_normalized"] = float(
                pair["target_difference_normalized"]
            )
            row["pair_rf_weighted_match_score"] = float(
                pair["rf_weighted_match_score"]
            )
            row["pair_max_control_difference_normalized"] = float(
                pair["max_control_difference_normalized"]
            )
            row["pair_utility"] = float(pair["pair_utility"])
            row["pair_lower_endpoint"] = target_low
            row["pair_higher_endpoint"] = target_high
            row["pair_control_features"] = ",".join(pair["control_columns"])
            row["pair_control_raw_differences"] = "; ".join(
                f"{column}={float(pair['control_raw_differences'][column]):.3f}"
                for column in pair["control_columns"]
            )
            row["selection_role"] = "mechanistic_pair_endpoint"
            row["selection_rule"] = "three_markov_rf_clues_two_endpoints_each"
            if str(pair["pair_id"]) == "HETEROTYPIC":
                mechanism = "异型相互作用"
                axis_text = "delta_eps"
            elif str(pair["pair_id"]) == "HOMOTYPIC":
                mechanism = "同型堆叠"
                axis_text = "-delta_stack"
            else:
                mechanism = "二阶序列上下文"
                axis_text = "C_markov"
            row["selection_reason"] = (
                f"{mechanism}线索：{axis_text} 从 {target_low:.3f} 变到 {target_high:.3f}，"
                f"跨度为 {float(pair['target_difference_normalized']):.3f} 个训练集 IQR；"
                f"其余三个冻结 RF 特征的最大差异为 "
                f"{float(pair['max_control_difference_normalized']):.3f} IQR，"
                f"RF 加权背景失配为 {float(pair['rf_weighted_match_score']):.3f}，"
                f"配对效用为 {float(pair['pair_utility']):.3f}。"
            )
            selected_parts.append(row)
        pair_audit.append(
            {
                **pair,
                "lower_endpoint": target_low,
                "higher_endpoint": target_high,
            }
        )

    selected = pd.concat(selected_parts, ignore_index=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected["selected"] = True
    screening = scored.copy()
    screening["selected"] = screening["Sequence"].isin(selected["Sequence"])
    screening["selection_rank"] = screening["Sequence"].map(
        selected.set_index("Sequence")["selection_rank"]
    )
    for column in (
        "clue_id",
        "clue_name",
        "pair_id",
        "pair_role",
        "target_feature",
        "target_pair_contrast",
        "target_pair_contrast_normalized",
        "pair_rf_weighted_match_score",
        "pair_max_control_difference_normalized",
        "pair_utility",
        "selection_reason",
    ):
        screening[column] = screening["Sequence"].map(
            selected.set_index("Sequence")[column]
        )
    metadata.update(
        {
            "pair_audit": pair_audit,
            "pair_pool_counts": {
                str(spec["pair_id"]): len(pool)
                for spec, pool in zip(axis_specs, pair_pools)
            },
            "panel_total_utility": float(
                sum(float(pair["pair_utility"]) for pair in chosen)
            ),
            "panel_min_pair_utility": float(
                min(float(pair["pair_utility"]) for pair in chosen)
            ),
        }
    )
    return selected, screening, pair_audit, metadata


def write_three_mechanistic_clues_report(
    selected: pd.DataFrame,
    screening: pd.DataFrame,
    pair_audit: list[dict[str, object]],
    input_path: Path,
    report_path: Path,
    feature_importance: dict[str, float],
    metadata: dict[str, object],
) -> None:
    """Write the auditable rationale for the Markov-RF three-clue panel."""
    scales = dict(metadata["pair_scales"])
    lines = [
        "# Sequence-only six-sequence validation panel: three physics_markov_rf clues",
        "",
        f"Input: `{input_path}`",
        "",
        "## Why exactly six sequences",
        "",
        "外部候选表在选择阶段只读取 `Sequence`；Name、ID、Label、source、group 和 variant_type 均未读取。",
        "实验问题被预先拆成三个与冻结模型输入直接对应的机制线索，每条线索需要一对低/高端点，因此总数固定为 3 × 2 = 6。",
        "这不是按预测概率取前六名，也不是看到实验标签后反向挑选。",
        "",
        "三条线索为：",
        "",
        "1. `delta_eps`：异型 PLL–RNA/DNA 相互作用驱动；",
        "2. `-delta_stack`：同型堆叠驱动；",
        "3. `C_markov`：二阶、顺序敏感的序列上下文。",
        "",
        "`stack_mean` 保留为配对背景变量，而不拆成第四条线索：它描述平均堆叠背景，与同型堆叠机制重叠；单独列出会把同一物理层面的堆叠信息人为拆成两条机制。",
        "",
        "## Frozen scoring model",
        "",
        "冻结模型为 `physics_markov_rf`，输入仅为 `delta_eps`、`delta_stack`、`stack_mean` 和 `C_markov`，输出 `P(core-shell)`；冻结阈值为 0.50。",
        "下表中的 RF importance 和 IQR 均由冻结模型及其训练序列计算，外部标签没有参与。",
        "",
        "| frozen RF feature | role in paired design | RF importance | training IQR |",
        "|---|---|---:|---:|",
        f"| `delta_eps` | 异型目标轴；其他配对中的控制量 | {feature_importance['delta_eps']:.3f} | {scales['delta_eps']:.3f} |",
        f"| `delta_stack` / `-delta_stack` | 同型目标轴；其他配对中的控制量 | {feature_importance['delta_stack']:.3f} | {scales['delta_stack']:.3f} |",
        f"| `stack_mean` | 所有三对中的匹配背景 | {feature_importance['stack_mean']:.3f} | {scales['stack_mean']:.3f} |",
        f"| `C_markov` | 二阶上下文目标轴；其他配对中的控制量 | {feature_importance['C_markov']:.3f} | {scales['C_markov']:.3f} |",
        "",
        "## Predeclared pair rule",
        "",
        f"1. 候选必须通过序列可接受性、训练物理分布容差和最长同碱基跑段 ≤ {MAX_HOMOPOLYMER_RUN} 的硬约束。",
        f"2. 每一对在目标轴上的跨度必须 ≥ {MECHANISTIC_TARGET_MIN_IQR:.2f} 个训练集 IQR。",
        f"3. 另外三个冻结 RF 特征中，每一个的差异都必须 ≤ {MECHANISTIC_CONTROL_MAX_IQR:.2f} 个训练集 IQR。",
        "4. 背景失配为三个控制特征标准化差异的 RF-importance 加权平均。",
        "5. 配对效用 = 目标轴标准化跨度 / (1 + 背景失配)。",
        "6. 在所有可行组合中，全局选择三对互不重叠的序列，使三对效用之和最大；若并列，优先最弱一对效用更高者，再按序列索引确定性破除并列。",
        "",
        f"本次三个可行配对池大小为：{metadata['pair_pool_counts']}；最终总效用为 {float(metadata['panel_total_utility']):.3f}，最弱一对效用为 {float(metadata['panel_min_pair_utility']):.3f}。",
        "",
        "## Three selected paired contrasts",
        "",
        "| clue | target axis | endpoints | target contrast (IQR) | weighted background mismatch | max control difference (IQR) | utility |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for pair in pair_audit:
        lines.append(
            f"| {pair['clue_name']} | `{pair['target_feature']}` | "
            f"{float(pair['lower_endpoint']):.3f} → {float(pair['higher_endpoint']):.3f} | "
            f"{float(pair['target_difference_normalized']):.3f} | "
            f"{float(pair['rf_weighted_match_score']):.3f} | "
            f"{float(pair['max_control_difference_normalized']):.3f} | "
            f"{float(pair['pair_utility']):.3f} |"
        )
    lines += [
        "",
        "### Control-variable audit",
        "",
        "| clue | normalized control differences (training IQR) | raw control differences |",
        "|---|---|---|",
    ]
    for pair in pair_audit:
        normalized = "; ".join(
            f"{column}={float(pair['control_differences'][column]):.3f}"
            for column in pair["control_columns"]
        )
        raw = "; ".join(
            f"{column}={float(pair['control_raw_differences'][column]):.3f}"
            for column in pair["control_columns"]
        )
        lines.append(f"| {pair['pair_id']} | {normalized} | {raw} |")
    lines += [
        "",
        "## Selected sequences",
        "",
        "| rank | clue | endpoint | sequence | length | delta_eps | -delta_stack | stack_mean | C_markov | physics_markov_rf P(core-shell) | predicted class |",
        "|---:|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in selected.iterrows():
        predicted = "core-shell" if float(row["probability"]) >= 0.50 else "non-core-shell"
        lines.append(
            f"| {int(row['selection_rank'])} | {row['clue_name']} | {row['pair_role']} | "
            f"`{row['Sequence']}` | {int(row['length'])} | {row['delta_eps']:.3f} | "
            f"{row['homotypic_drive']:.3f} | {row['stack_mean']:.3f} | "
            f"{row['C_markov']:.3f} | {row['probability']:.3f} | {predicted} |"
        )
    lines += ["", "## Row-level selection reasons", ""]
    for _, row in selected.iterrows():
        lines.append(f"- `{row['Sequence']}`：{row['selection_reason']}")
    lines += [
        "",
        "## All-sequence label-blind audit",
        "",
        "| sequence index | sequence | length | delta_eps | -delta_stack | stack_mean | C_markov | P(core-shell) | selected |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, row in screening.sort_values("sequence_index").iterrows():
        lines.append(
            f"| {int(row['sequence_index'])} | `{row['Sequence']}` | {int(row['length'])} | "
            f"{row['delta_eps']:.3f} | {row['homotypic_drive']:.3f} | "
            f"{row['stack_mean']:.3f} | {row['C_markov']:.3f} | {row['probability']:.3f} | "
            f"{'selected' if bool(row['selected']) else 'not selected'} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "这六条构成的是机制导向的 paired validation panel。配对规则提高了‘主要改变一个模型线索、同时控制其余输入’的可解释性，但不能单独证明因果关系。",
        "实验标签只能在六条序列已经冻结之后用于事后检验预测是否正确，不能回流到选择算法。",
        "如果论文要声称这些候选来自随机生成的大池，还应同时保存生成参数、随机种子和完整候选 manifest；本报告只审计当前外部候选表中的序列级选择。",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_report(
    selected: pd.DataFrame,
    screening: pd.DataFrame,
    input_path: Path,
    report_path: Path,
    include_negative_control: bool,
) -> None:
    lines = [
        "# Sequence-only external classification",
        "",
        f"Input: `{input_path}`",
        "",
        "## Classification objective",
        "",
        "只把每一行的 nucleotide Sequence 输入冻结的 `physics_markov_rf` 模型。",
        "Name、ID、source、group、variant_type 和实验 Label 均未被读取，也未参与分类、排序或选择。",
        "",
        "## Fixed rules",
        "",
        f"1. 阳性主候选必须满足 `P(core-shell) >= {POSITIVE_THRESHOLD:.2f}`。",
        f"2. 四个冻结分支（physics / grammar / Markov / residual-context）必须全部 `>= {POSITIVE_THRESHOLD:.2f}`。",
        "3. 物理特征必须位于训练分布容差内，且最长同碱基跑段不超过 4。",
        "4. 满足门槛的阳性候选按模型概率降序、uncertainty 升序排序，取前 5 条。",
    ]
    if include_negative_control:
        lines.append(
            f"5. 第 6 条为严格阴性对照：`P(core-shell) <= {NEGATIVE_THRESHOLD:.2f}` 且四个分支均低于 0.50。"
        )
    lines += [
        "",
        "## Selected sequences",
        "",
        "| rank | role | sequence | P(core-shell) | branch consensus | uncertainty |",
        "|---:|---|---|---:|---|---:|",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {int(row['selection_rank'])} | {row['selection_role']} | `{row['Sequence']}` | "
            f"{row['probability']:.3f} | {int(row['positive_branch_count'])}/4 positive | "
            f"{row['uncertainty']:.3f} |"
        )
    lines += ["", "### Why each row was selected", ""]
    for _, row in selected.iterrows():
        lines.append(f"- `{row['Sequence']}`：{row['selection_reason']}")

    lines += [
        "",
        "## All-sequence audit",
        "",
        "| sequence | P(core-shell) | phase | positive branches | uncertainty | selection status |",
        "|---|---:|---|---:|---:|---|",
    ]
    audit = screening.sort_values("probability", ascending=False)
    for _, row in audit.iterrows():
        status = "selected" if bool(row["selected"]) else "not selected"
        lines.append(
            f"| `{row['Sequence']}` | {row['probability']:.3f} | {row['phase']} | "
            f"{int(row['positive_branch_count'])}/4 | {row['uncertainty']:.3f} | {status} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "这不是重新训练，也不是用外部标签优化阈值。它只回答：在模型冻结后，哪些 nucleotide sequences 最符合当前模型的高置信度分类规则。",
        "分类结果是模型预测，不等同于新的实验测量。",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_rf_cell_report(
    selected: pd.DataFrame,
    screening: pd.DataFrame,
    occupancy: pd.DataFrame,
    input_path: Path,
    report_path: Path,
    rf_feature_importance: dict[str, float],
) -> None:
    """Write the paper-facing rationale for the six-sequence RF-cell panel."""
    lines = [
        "# Sequence-only six-sequence RF-cell validation panel",
        "",
        f"Input: `{input_path}`",
        "",
        "## Selection rationale",
        "",
        "在正式设计流程中，候选序列由随机采样/突变搜索产生，再由冻结的 `physics_markov_rf` 评分。",
        "本表中的 10 条序列是外部待选序列；下面把同一套序列盲 RF-cell 规则应用于这 10 条序列。",
        "因此，这个审计表本身不证明这 10 条序列的原始来源，原始来源应由候选池 manifest 另行记录。",
        "实验 panel 不是按 P(core-shell) 简单取前六名，而是覆盖 RF 决策空间中训练数据支持最充分的六个特征单元。",
        "",
        "采用的 RF 输入及冻结模型中的 impurity-based feature importance 为：",
        "",
        "| RF feature | importance |",
        "|---|---:|",
    ]
    for name, importance in rf_feature_importance.items():
        lines.append(f"| `{name}` | {importance:.3f} |")
    lines += [
        "",
        "因此，候选空间用 `delta_eps` 的 low/mid/high 与 `C_markov` 的 negative/neutral/positive 组成 3×3 网格。",
        "训练集实际支持九个单元中的六个最高占用单元；每个单元选择一条代表序列，所以实验序列数严格等于 6。",
        "",
        "## Why six cells",
        "",
        "| RF design cell | interpretation | training count | selected |",
        "|---|---|---:|---|",
    ]
    for _, row in occupancy.sort_values("occupancy_rank").iterrows():
        selected_flag = "yes" if bool(row["selected_for_representative_search"]) else "no"
        lines.append(
            f"| `{row['design_cell']}` | {RF_CELL_ROLES.get(row['design_cell'], '未预设单元')} | "
            f"{int(row['training_count'])} | {selected_flag} |"
        )
    lines += [
        "",
        "训练集占用度决定哪些 RF 区域有足够经验支持；外部序列的名称、ID、标签、来源和实验分组均未参与选择。",
        "",
        "## Within-cell rule",
        "",
        "每个 RF 单元内，先要求物理特征在训练分布容差内且最长同碱基跑段不超过 4；",
        "然后按四维 RF 特征向量到该单元训练支持中心的标准化距离排序，",
        "并用低不确定性和较高新颖度作为次级判据。",
        "",
        "## Selected sequences",
        "",
        "| rank | sequence | length | RF cell | interpretation | P(core-shell) | uncertainty | distance to cell center |",
        "|---:|---|---:|---|---|---:|---:|---:|",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {int(row['selection_rank'])} | `{row['Sequence']}` | {int(row['length'])} | "
            f"`{row['design_cell']}` | {row['rf_cell_role']} | {row['probability']:.3f} | "
            f"{row['uncertainty']:.3f} | {row['distance_to_rf_cell_center']:.3f} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "这六条序列是 RF 特征空间的代表性验证 panel，不是六条最高概率序列。",
        "因此 panel 同时包含高置信度阳性、边界序列和模型预测的低相分离倾向序列，",
        "可以检验 RF 在不同物理强度和局部序列语法区域中的分类是否稳定。",
        "所有分类与选择结论均为模型预测；实验结果需要独立验证。",
        "",
        "## All-sequence audit",
        "",
        "| sequence | RF cell | P(core-shell) | uncertainty | distance | selected |",
        "|---|---|---:|---:|---:|---|",
    ]
    for _, row in screening.sort_values(
        ["design_cell", "rf_cell_representative_score"],
        ascending=[True, False],
    ).iterrows():
        lines.append(
            f"| `{row['Sequence']}` | `{row['design_cell']}` | "
            f"{row['probability']:.3f} | {row['uncertainty']:.3f} | "
            f"{row['distance_to_rf_cell_center']:.3f} | "
            f"{'selected' if bool(row['selected']) else 'not selected'} |"
        )
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_pss_pww_report(
    selected: pd.DataFrame,
    screening: pd.DataFrame,
    occupancy: pd.DataFrame,
    input_path: Path,
    report_path: Path,
    feature_importance: dict[str, float],
    metadata: dict[str, object],
) -> None:
    """Write a sequence-only audit report for the PSS/PWW panel."""
    pss_bounds = metadata["pss_boundaries"]
    pww_bounds = metadata["pww_boundaries"]
    lines = [
        "# Sequence-only six-sequence PSS/PWW validation panel",
        "",
        f"Input: `{input_path}`",
        "",
        "## Selection rationale",
        "",
        "只读取 nucleotide Sequence；外部表中的 Name、ID、Label、source、group 和 variant_type 均未进入筛选逻辑。",
        "PSS/PWW 使用此前的 canonical grammar_features，并与 delta_eps、delta_stack、stack_mean、length 一起输入三状态 RF（No / Yes / Precipitates）。",
        "该模型是辅助性的 grammar-informed exploratory model，不替代当前正式二分类 physics_markov_rf。",
        "",
        "RF feature importance:",
        "",
        "| feature | importance |",
        "|---|---:|",
    ]
    for name, importance in feature_importance.items():
        lines.append(f"| `{name}` | {importance:.3f} |")
    lines += [
        "",
        "## Why six sequences",
        "",
        f"PSS/PWW 单元边界完全由训练集 tertile 定义：P_SS = {pss_bounds[0]:.3f}, {pss_bounds[1]:.3f}; P_WW = {pww_bounds[0]:.3f}, {pww_bounds[1]:.3f}。",
        "先覆盖当前外部序列表中实际出现的 PSS/PWW 单元；再在 RF importance 加权的六维特征空间中用 farthest-first 规则补足到六条。",
        "当前这张外部表只占据四个 PSS/PWW 单元，因此不能诚实地声称存在六个不同的 PSS/PWW 单元；后两条是为六个实验名额提供额外模型空间覆盖，而不是人为凑出两个不存在的单元。",
        "",
        "## PSS/PWW cell occupancy",
        "",
        "| cell | training count | external count | training occupancy rank | representative selected |",
        "|---|---:|---:|---:|---|",
    ]
    for _, row in occupancy.sort_values(
        ["training_count", "pss_pww_cell"], ascending=[False, True]
    ).iterrows():
        lines.append(
            f"| `{row['pss_pww_cell']}` | {int(row['training_count'])} | "
            f"{int(row['external_count'])} | {int(row['training_occupancy_rank'])} | "
            f"{'yes' if bool(row['selected_cell_representative']) else 'no'} |"
        )
    lines += [
        "",
        "## Selected sequences",
        "",
        "| rank | sequence | length | PSS | PWW | cell | predicted state | P(No) | P(Yes) | P(Precipitates) | entropy | stage |",
        "|---:|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in selected.iterrows():
        lines.append(
            f"| {int(row['selection_rank'])} | `{row['Sequence']}` | {int(row['length'])} | "
            f"{row['P_SS']:.3f} | {row['P_WW']:.3f} | `{row['pss_pww_cell']}` | "
            f"{row['pss_pww_predicted_phase']} | {row['pss_pww_probability_No']:.3f} | "
            f"{row['pss_pww_probability_Yes']:.3f} | "
            f"{row['pss_pww_probability_Precipitates']:.3f} | "
            f"{row['pss_pww_entropy']:.3f} | {row['pss_pww_selection_stage']} |"
        )
    lines += ["", "## Why each sequence was selected", ""]
    for _, row in selected.iterrows():
        lines.append(f"- `{row['Sequence']}`：{row['selection_reason']}")
    lines += [
        "",
        "## All-sequence audit",
        "",
        "| sequence | length | PSS | PWW | cell | predicted state | P(No) | P(Yes) | P(Precipitates) | entropy | selected |",
        "|---|---:|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for _, row in screening.sort_values(
        ["pss_pww_cell", "pss_pww_cell_distance", "Sequence"],
        ascending=[True, True, True],
    ).iterrows():
        lines.append(
            f"| `{row['Sequence']}` | {len(row['Sequence'])} | {row['P_SS']:.3f} | "
            f"{row['P_WW']:.3f} | `{row['pss_pww_cell']}` | "
            f"{row['pss_pww_predicted_phase']} | {row['pss_pww_probability_No']:.3f} | "
            f"{row['pss_pww_probability_Yes']:.3f} | "
            f"{row['pss_pww_probability_Precipitates']:.3f} | "
            f"{row['pss_pww_entropy']:.3f} | "
            f"{'selected' if bool(row['selected']) else 'not selected'} |"
        )
    lines += [
        "",
        "## Interpretation boundary",
        "",
        "六条序列是模型空间覆盖 panel，不是六条最高概率序列。三状态 RF 的输出是模型预测，不能替代实验测量。",
        "如果论文需要一个更干净的‘六条 = 六个训练支持 RF 单元’故事线，上一版 physics_markov_rf-cell panel 比 PSS/PWW-only 更合适；PSS/PWW 版本应作为敏感性分析或辅助筛选结果。",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--selected-output", type=Path, default=None)
    parser.add_argument("--screening-output", type=Path, default=None)
    parser.add_argument("--report-output", type=Path, default=None)
    parser.add_argument("--include-negative-control", action="store_true")
    parser.add_argument(
        "--selection-strategy",
        choices=("probability", "rf_cells", "pss_pww", "three_mechanistic_clues"),
        default="three_mechanistic_clues",
        help="probability ranking, six-cell RF coverage, PSS/PWW panel, or three mechanistic clue pairs",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.selected_output is None:
        args.selected_output = {
            "probability": DEFAULT_SELECTED_OUTPUT,
            "rf_cells": RF_CELL_SELECTED_OUTPUT,
            "pss_pww": PSS_PWW_SELECTED_OUTPUT,
            "three_mechanistic_clues": THREE_MECHANISTIC_SELECTED_OUTPUT,
        }[args.selection_strategy]
    if args.screening_output is None:
        args.screening_output = {
            "probability": DEFAULT_SCREENING_OUTPUT,
            "rf_cells": RF_CELL_SCREENING_OUTPUT,
            "pss_pww": PSS_PWW_SCREENING_OUTPUT,
            "three_mechanistic_clues": THREE_MECHANISTIC_SCREENING_OUTPUT,
        }[args.selection_strategy]
    if args.report_output is None:
        args.report_output = {
            "probability": DEFAULT_REPORT_OUTPUT,
            "rf_cells": RF_CELL_REPORT_OUTPUT,
            "pss_pww": PSS_PWW_REPORT_OUTPUT,
            "three_mechanistic_clues": THREE_MECHANISTIC_REPORT_OUTPUT,
        }[args.selection_strategy]

    frame = _read_external(args.input)
    bundle = load_bundle()
    scored = score_external_table(frame, bundle)
    metadata = None
    if args.selection_strategy == "rf_cells":
        selected, screening, occupancy = select_rf_cell_panel(scored, bundle)
    elif args.selection_strategy == "pss_pww":
        selected, screening, occupancy, metadata = select_pss_pww_panel(scored)
    elif args.selection_strategy == "three_mechanistic_clues":
        selected, screening, pair_audit, metadata = select_three_mechanistic_clues_panel(scored, bundle)
        occupancy = None
    else:
        selected, screening = select_sequences(
            scored,
            include_negative_control=args.include_negative_control,
        )
        occupancy = None
    args.selected_output.parent.mkdir(parents=True, exist_ok=True)
    args.screening_output.parent.mkdir(parents=True, exist_ok=True)
    args.report_output.parent.mkdir(parents=True, exist_ok=True)
    selected.to_csv(args.selected_output, index=False)
    screening.to_csv(args.screening_output, index=False)
    if args.selection_strategy == "rf_cells":
        write_rf_cell_report(
            selected,
            screening,
            occupancy,
            args.input,
            args.report_output,
            {
                name: float(value)
                for name, value in zip(
                    RF_CELL_DISTANCE_FEATURES,
                    bundle["markov_model"].feature_importances_,
                )
            },
        )
    elif args.selection_strategy == "pss_pww":
        write_pss_pww_report(
            selected,
            screening,
            occupancy,
            args.input,
            args.report_output,
            metadata["feature_importance"],
            metadata,
        )
    elif args.selection_strategy == "three_mechanistic_clues":
        write_three_mechanistic_clues_report(
            selected,
            screening,
            pair_audit,
            args.input,
            args.report_output,
            metadata["feature_importance"],
            metadata,
        )
    else:
        write_report(
            selected,
            screening,
            args.input,
            args.report_output,
            include_negative_control=args.include_negative_control,
        )
    print(f"Selected {len(selected)} sequences: {args.selected_output}")
    print(f"Screening table: {args.screening_output}")
    print(f"Report: {args.report_output}")
    columns = ["selection_rank", "Sequence", "selection_role"]
    if args.selection_strategy == "pss_pww":
        columns += ["pss_pww_cell", "pss_pww_predicted_phase", "pss_pww_entropy"]
    elif args.selection_strategy == "three_mechanistic_clues":
        columns += ["clue_name", "pair_id", "target_feature", "target_pair_contrast"]
    else:
        columns += ["probability"]
    print(selected[columns].to_string(index=False))


if __name__ == "__main__":
    main()
