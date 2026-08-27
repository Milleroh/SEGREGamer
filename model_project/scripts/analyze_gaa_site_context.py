"""Site-anchored analysis of the five overlapping windows around real GAA sites.

This analysis deliberately does *not* rearrange GAA into AGA/AAG.  Each true
GAA occurrence is treated as the center of a local ``XXGAAXX`` context, whose
five overlapping trimer windows are ``XXG, XGA, GAA, AAX, AXX``.  The script
uses out-of-fold Markov tables for the 86 training sequences so that a
sequence is not scored by a Markov table fitted on that same sequence.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, mannwhitneyu, t as student_t

from .data import load_seg_data, load_training_data, sequence_family_groups
from .markov import (
    BASE_INDEX,
    CONTEXT_INDEX,
    SecondOrderMarkovContext,
    fit_second_order_markov,
)
from .pipeline import _inner_splits, load_bundle, predict_with_bundle


PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "gaa_site_context_analysis"
RANDOM_SEED = 20260728
N_BOOTSTRAP = 20_000
RELATIVE_POSITIONS = (-2, -1, 0, 1, 2)
POSITION_LABELS = {
    -2: "XXG",
    -1: "XGA",
    0: "GAA",
    1: "AAX",
    2: "AXX",
}


@dataclass(frozen=True)
class SiteWindow:
    """One relative trimer window around one real GAA site."""

    gaa_start: int
    relative_position: int
    window_start: int
    trimer: str
    log_odds: float


def trimer_log_odds(model: SecondOrderMarkovContext, trimer: str) -> float:
    """Return the class log-likelihood ratio for a concrete trimer."""
    context_index = CONTEXT_INDEX[trimer[:2]]
    base_index = BASE_INDEX[trimer[2]]
    return float(
        np.log(
            model.probabilities[1, context_index, base_index]
            / model.probabilities[0, context_index, base_index]
        )
    )


def sequence_transition_log_odds(
    sequence: str,
    model: SecondOrderMarkovContext,
) -> np.ndarray:
    """Return one Markov log-odds value per overlapping trimer."""
    return np.asarray(
        [
            trimer_log_odds(model, sequence[index : index + 3])
            for index in range(max(len(sequence) - 2, 0))
        ],
        dtype=float,
    )


def gaa_starts(sequence: str) -> list[int]:
    """Return 0-based starts of all exact GAA occurrences."""
    return [
        index
        for index in range(max(len(sequence) - 2, 0))
        if sequence[index : index + 3] == "GAA"
    ]


def site_windows(
    sequence: str,
    model: SecondOrderMarkovContext,
) -> list[SiteWindow]:
    """Extract the valid five windows around every exact GAA site."""
    values = sequence_transition_log_odds(sequence, model)
    rows: list[SiteWindow] = []
    for start in gaa_starts(sequence):
        for relative_position in RELATIVE_POSITIONS:
            window_start = start + relative_position
            if 0 <= window_start < len(values):
                rows.append(
                    SiteWindow(
                        gaa_start=start,
                        relative_position=relative_position,
                        window_start=window_start,
                        trimer=sequence[window_start : window_start + 3],
                        log_odds=float(values[window_start]),
                    )
                )
    return rows


def _fraction(values: list[str], predicate) -> float:
    return float(np.mean([predicate(value) for value in values])) if values else np.nan


def sequence_site_metrics(
    sequence: str,
    model: SecondOrderMarkovContext,
) -> dict[str, float | int]:
    """Compute exact-GAA and site-anchored five-window metrics for one sequence.

    ``five_window_contribution`` is the sum of log-odds from the union of all
    GAA-anchored windows divided by the total number of trimer transitions.
    It is therefore an exactly additive component of the full mean Markov
    score.  A sequence with no GAA site receives contribution 0 rather than a
    missing value.  Conditional means remain missing when no relevant site or
    window exists.
    """
    values = sequence_transition_log_odds(sequence, model)
    n_windows = len(values)
    if n_windows == 0:
        raise ValueError("Sequences must contain at least one trimer")

    starts = gaa_starts(sequence)
    rows = site_windows(sequence, model)
    relative_indices = {
        relative_position: {
            row.window_start
            for row in rows
            if row.relative_position == relative_position
        }
        for relative_position in RELATIVE_POSITIONS
    }
    relative_values = {
        relative_position: [
            row.log_odds
            for row in rows
            if row.relative_position == relative_position
        ]
        for relative_position in RELATIVE_POSITIONS
    }
    center_indices = set(starts)
    five_indices = set().union(*relative_indices.values()) if rows else set()
    flank_indices = five_indices - center_indices
    non_gaa_indices = set(range(n_windows)) - five_indices

    upstream_indices = relative_indices[-2] | relative_indices[-1]
    downstream_indices = relative_indices[1] | relative_indices[2]

    def contribution(indices: set[int]) -> float:
        return float(values[list(indices)].sum() / n_windows) if indices else 0.0

    def mean_value(indices: set[int]) -> float:
        return float(values[list(indices)].mean()) if indices else np.nan

    pre1 = [sequence[start - 1] for start in starts if start >= 1]
    pre2 = [sequence[start - 2] for start in starts if start >= 2]
    post1 = [sequence[start + 3] for start in starts if start + 3 < len(sequence)]
    post2 = [sequence[start + 4] for start in starts if start + 4 < len(sequence)]

    result: dict[str, float | int] = {
        "sequence_length": len(sequence),
        "n_trimer_windows": n_windows,
        "gaa_site_count": len(starts),
        "gaa_present": int(bool(starts)),
        "gaa_rate": len(starts) / n_windows,
        "five_window_unique_count": len(five_indices),
        "five_window_coverage": len(five_indices) / n_windows,
        "C_markov_oof": float(values.mean()),
        "five_window_mean_log_odds": mean_value(five_indices),
        "exact_gaa_mean_log_odds": mean_value(center_indices),
        "flank_mean_log_odds": mean_value(flank_indices),
        "non_gaa_mean_log_odds": mean_value(non_gaa_indices),
        "five_window_contribution": contribution(five_indices),
        "exact_gaa_contribution": contribution(center_indices),
        "flank_contribution": contribution(flank_indices),
        "non_gaa_contribution": contribution(non_gaa_indices),
        "upstream_contribution": contribution(upstream_indices),
        "downstream_contribution": contribution(downstream_indices),
        "pre1_AG_fraction": _fraction(pre1, lambda base: base in "AG"),
        "pre2_AG_fraction": _fraction(pre2, lambda base: base in "AG"),
        "post1_AG_fraction": _fraction(post1, lambda base: base in "AG"),
        "post2_AG_fraction": _fraction(post2, lambda base: base in "AG"),
        "post1_C_fraction": _fraction(post1, lambda base: base == "C"),
        "post2_C_fraction": _fraction(post2, lambda base: base == "C"),
    }
    for relative_position in RELATIVE_POSITIONS:
        slot_values = relative_values[relative_position]
        label = POSITION_LABELS[relative_position]
        result[f"position_{label}_mean_log_odds"] = (
            float(np.mean(slot_values)) if slot_values else np.nan
        )
        result[f"position_{label}_site_windows"] = len(slot_values)
    return result


def assign_oof_markov_models(
    labels: np.ndarray,
    models: list[SecondOrderMarkovContext],
) -> list[SecondOrderMarkovContext]:
    """Map each canonical training row to its frozen five-fold Markov model."""
    splits = _inner_splits(labels, seed=91_001)
    if len(splits) != len(models):
        raise ValueError("Frozen Markov model count does not match the CV split count")
    assigned: list[SecondOrderMarkovContext | None] = [None] * len(labels)
    for fold, (_, validation) in enumerate(splits):
        for index in validation:
            assigned[int(index)] = models[fold]
    if any(model is None for model in assigned):
        raise RuntimeError("Not every training sequence received an OOF Markov model")
    return [model for model in assigned if model is not None]


def fit_family_grouped_oof_markov_models(
    frame: pd.DataFrame,
) -> list[SecondOrderMarkovContext]:
    """Fit five Markov tables with sequence families kept in separate folds."""
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    groups = frame["family_group"].to_numpy(dtype=int)
    splits = _inner_splits(labels, seed=91_001, groups=groups)
    assigned: list[SecondOrderMarkovContext | None] = [None] * len(frame)
    for train, validation in splits:
        model = fit_second_order_markov(sequences[train], labels[train], alpha=1.0)
        for index in validation:
            assigned[int(index)] = model
    if any(model is None for model in assigned):
        raise RuntimeError("Not every sequence received a family-grouped OOF model")
    return [model for model in assigned if model is not None]


def _metric_frame(
    frame: pd.DataFrame,
    models: list[SecondOrderMarkovContext],
) -> pd.DataFrame:
    metrics = pd.DataFrame(
        [
            sequence_site_metrics(sequence, model)
            for sequence, model in zip(frame["Sequence"], models)
        ]
    )
    output = pd.concat([frame.reset_index(drop=True), metrics], axis=1)
    if not np.allclose(
        output["C_markov_oof"],
        output["five_window_contribution"] + output["non_gaa_contribution"],
        atol=1e-12,
    ):
        raise RuntimeError("GAA-window and non-GAA contributions do not partition C_markov")
    if not np.allclose(
        output["five_window_contribution"],
        output["exact_gaa_contribution"] + output["flank_contribution"],
        atol=1e-12,
    ):
        raise RuntimeError("Exact GAA and flank contributions do not partition five windows")
    return output


def build_training_metrics() -> tuple[
    pd.DataFrame,
    list[SecondOrderMarkovContext],
    pd.DataFrame,
]:
    """Return primary family-grouped OOF and frozen stratified-OOF metrics."""
    frame = load_training_data()
    frame["family_group"] = sequence_family_groups(frame["Sequence"].to_numpy())

    family_models = fit_family_grouped_oof_markov_models(frame)
    family_output = _metric_frame(frame, family_models)

    bundle = load_bundle()
    frozen_models = assign_oof_markov_models(
        frame["target"].to_numpy(dtype=int),
        bundle["markov_cv_models"],
    )
    frozen_output = _metric_frame(frame, frozen_models)
    frozen_oof = np.asarray(bundle["markov_oof"], dtype=float)
    if not np.allclose(frozen_output["C_markov_oof"], frozen_oof, atol=1e-12):
        raise RuntimeError("Recomputed stratified OOF scores do not match the frozen bundle")
    return family_output, family_models, frozen_output

def averaged_external_model(models: Iterable[SecondOrderMarkovContext]) -> SecondOrderMarkovContext:
    """Average fold probabilities for external descriptive scoring."""
    models = list(models)
    probabilities = np.mean([model.probabilities for model in models], axis=0)
    counts = np.sum([model.counts for model in models], axis=0)
    return SecondOrderMarkovContext(
        alpha=float(np.mean([model.alpha for model in models])),
        counts=counts,
        probabilities=probabilities,
    )


def build_seg_metrics(models: list[SecondOrderMarkovContext]) -> pd.DataFrame:
    frame = load_seg_data()
    bundle = load_bundle()
    external_model = averaged_external_model(models)
    metrics = pd.DataFrame(
        [sequence_site_metrics(sequence, external_model) for sequence in frame["Sequence"]]
    )
    predictions = predict_with_bundle(bundle, frame["Sequence"])
    return pd.concat(
        [
            frame.reset_index(drop=True),
            metrics,
            predictions[["probability", "C_markov", "uncertainty"]],
        ],
        axis=1,
    )


def build_site_instance_table(
    frame: pd.DataFrame,
    models: list[SecondOrderMarkovContext],
) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for (_, record), model in zip(frame.iterrows(), models):
        sequence = record["Sequence"]
        window_rows = site_windows(sequence, model)
        by_site: dict[int, list[SiteWindow]] = {}
        for row in window_rows:
            by_site.setdefault(row.gaa_start, []).append(row)
        for start, site_rows in by_site.items():
            row_out: dict[str, float | int | str] = {
                "ID": record["ID"],
                "Name": record["Name"],
                "Label": record["Label"],
                "family_group": record["family_group"],
                "gaa_start_1based": start + 1,
                "centered_7mer": "".join(
                    sequence[position] if 0 <= position < len(sequence) else ("^" if position < 0 else "$" )
                    for position in range(start - 2, start + 5)
                ),
                "pre2_base": sequence[start - 2] if start >= 2 else "^",
                "pre1_base": sequence[start - 1] if start >= 1 else "^",
                "post1_base": sequence[start + 3] if start + 3 < len(sequence) else "$",
                "post2_base": sequence[start + 4] if start + 4 < len(sequence) else "$",
            }
            site_lookup = {item.relative_position: item for item in site_rows}
            for relative_position in RELATIVE_POSITIONS:
                label = POSITION_LABELS[relative_position]
                item = site_lookup.get(relative_position)
                row_out[f"{label}_trimer"] = item.trimer if item else ""
                row_out[f"{label}_log_odds"] = item.log_odds if item else np.nan
            rows.append(row_out)
    return pd.DataFrame(rows)


def rank_biserial_from_u(u_statistic: float, n_yes: int, n_no: int) -> float:
    return 2.0 * u_statistic / (n_yes * n_no) - 1.0


def benjamini_hochberg(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    ranked = p_values[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)
    result = np.empty_like(adjusted)
    result[order] = adjusted
    return result


def cluster_bootstrap_class_means(
    frame: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> tuple[np.ndarray, np.ndarray]:
    """Bootstrap family clusters and return valid Yes/No class means."""
    work = frame[["Label", "family_group", metric]].dropna()
    groups = np.unique(work["family_group"])
    yes_sums = np.zeros(len(groups), dtype=float)
    yes_counts = np.zeros(len(groups), dtype=float)
    no_sums = np.zeros(len(groups), dtype=float)
    no_counts = np.zeros(len(groups), dtype=float)
    for index, group in enumerate(groups):
        subset = work.loc[work["family_group"] == group]
        yes_values = subset.loc[subset["Label"] == "Yes", metric].to_numpy(float)
        no_values = subset.loc[subset["Label"] == "No", metric].to_numpy(float)
        yes_sums[index] = yes_values.sum()
        yes_counts[index] = len(yes_values)
        no_sums[index] = no_values.sum()
        no_counts[index] = len(no_values)

    weights = rng.multinomial(
        len(groups),
        np.repeat(1.0 / len(groups), len(groups)),
        size=n_bootstrap,
    )
    weighted_yes_counts = weights @ yes_counts
    weighted_no_counts = weights @ no_counts
    valid = (weighted_yes_counts > 0) & (weighted_no_counts > 0)
    yes_means = (weights[valid] @ yes_sums) / weighted_yes_counts[valid]
    no_means = (weights[valid] @ no_sums) / weighted_no_counts[valid]
    return yes_means, no_means


def metric_test_table(
    frame: pd.DataFrame,
    metrics: list[tuple[str, str, str]],
    seed: int,
) -> pd.DataFrame:
    """Class comparisons with sequence-level tests and family bootstrap CIs."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | int | str]] = []
    for metric, display_name, analysis_population in metrics:
        yes = frame.loc[frame["Label"] == "Yes", metric].dropna().to_numpy(float)
        no = frame.loc[frame["Label"] == "No", metric].dropna().to_numpy(float)
        u_statistic, p_value = mannwhitneyu(yes, no, alternative="two-sided")
        boot_yes, boot_no = cluster_bootstrap_class_means(frame, metric, rng)
        difference = boot_yes - boot_no
        rows.append(
            {
                "metric": metric,
                "display_name": display_name,
                "analysis_population": analysis_population,
                "n_yes": len(yes),
                "n_no": len(no),
                "yes_mean": yes.mean(),
                "yes_median": np.median(yes),
                "no_mean": no.mean(),
                "no_median": np.median(no),
                "mean_difference_yes_minus_no": yes.mean() - no.mean(),
                "family_bootstrap_yes_mean_ci_low": np.quantile(boot_yes, 0.025),
                "family_bootstrap_yes_mean_ci_high": np.quantile(boot_yes, 0.975),
                "family_bootstrap_no_mean_ci_low": np.quantile(boot_no, 0.025),
                "family_bootstrap_no_mean_ci_high": np.quantile(boot_no, 0.975),
                "family_bootstrap_difference_ci_low": np.quantile(difference, 0.025),
                "family_bootstrap_difference_ci_high": np.quantile(difference, 0.975),
                "mann_whitney_u": u_statistic,
                "mann_whitney_p": p_value,
                "rank_biserial": rank_biserial_from_u(
                    u_statistic, len(yes), len(no)
                ),
            }
        )
    result = pd.DataFrame(rows)
    result["mann_whitney_fdr_bh"] = benjamini_hochberg(
        result["mann_whitney_p"].to_numpy()
    )
    return result


def presence_test(frame: pd.DataFrame) -> pd.DataFrame:
    yes_present = int(((frame["Label"] == "Yes") & (frame["gaa_present"] == 1)).sum())
    yes_absent = int(((frame["Label"] == "Yes") & (frame["gaa_present"] == 0)).sum())
    no_present = int(((frame["Label"] == "No") & (frame["gaa_present"] == 1)).sum())
    no_absent = int(((frame["Label"] == "No") & (frame["gaa_present"] == 0)).sum())
    odds_ratio, p_value = fisher_exact(
        [[yes_present, yes_absent], [no_present, no_absent]],
        alternative="two-sided",
    )
    log_se = np.sqrt(
        1 / yes_present + 1 / yes_absent + 1 / no_present + 1 / no_absent
    )
    ci_low, ci_high = np.exp(np.log(odds_ratio) + np.asarray([-1, 1]) * 1.96 * log_se)
    return pd.DataFrame(
        [
            {
                "yes_present": yes_present,
                "yes_absent": yes_absent,
                "no_present": no_present,
                "no_absent": no_absent,
                "yes_presence_fraction": yes_present / (yes_present + yes_absent),
                "no_presence_fraction": no_present / (no_present + no_absent),
                "odds_ratio": odds_ratio,
                "odds_ratio_ci_low": ci_low,
                "odds_ratio_ci_high": ci_high,
                "fisher_exact_p": p_value,
            }
        ]
    )


def markov_gap_decomposition(frame: pd.DataFrame) -> pd.DataFrame:
    components = [
        ("C_markov_oof", "全部 C_markov"),
        ("five_window_contribution", "真实GAA五窗口"),
        ("exact_gaa_contribution", "其中：精确GAA中心"),
        ("flank_contribution", "其中：GAA侧翼四窗口"),
        ("non_gaa_contribution", "非GAA五窗口区域"),
    ]
    rows: list[dict[str, float | str]] = []
    full_gap = (
        frame.loc[frame["Label"] == "Yes", "C_markov_oof"].mean()
        - frame.loc[frame["Label"] == "No", "C_markov_oof"].mean()
    )
    five_gap = (
        frame.loc[frame["Label"] == "Yes", "five_window_contribution"].mean()
        - frame.loc[frame["Label"] == "No", "five_window_contribution"].mean()
    )
    for metric, display_name in components:
        yes_mean = frame.loc[frame["Label"] == "Yes", metric].mean()
        no_mean = frame.loc[frame["Label"] == "No", metric].mean()
        gap = yes_mean - no_mean
        rows.append(
            {
                "metric": metric,
                "display_name": display_name,
                "yes_mean": yes_mean,
                "no_mean": no_mean,
                "class_gap_yes_minus_no": gap,
                "fraction_of_total_C_markov_gap": gap / full_gap,
                "fraction_of_GAA_five_window_gap": (
                    gap / five_gap
                    if metric in {"exact_gaa_contribution", "flank_contribution"}
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)



def cv_scheme_robustness(
    family_grouped: pd.DataFrame,
    frozen_stratified: pd.DataFrame,
) -> pd.DataFrame:
    """Compare key conclusions across family-grouped and frozen OOF schemes."""
    rows: list[dict[str, float | int | str]] = []
    for scheme, frame, family_isolated in (
        ("family_grouped_oof", family_grouped, 1),
        ("frozen_stratified_oof", frozen_stratified, 0),
    ):
        gap = markov_gap_decomposition(frame).set_index("metric")
        relative_p: dict[str, float] = {}
        relative_gap: dict[str, float] = {}
        for position in RELATIVE_POSITIONS:
            metric = f"position_{POSITION_LABELS[position]}_mean_log_odds"
            yes = frame.loc[frame["Label"] == "Yes", metric].dropna().to_numpy(float)
            no = frame.loc[frame["Label"] == "No", metric].dropna().to_numpy(float)
            relative_p[metric] = float(
                mannwhitneyu(yes, no, alternative="two-sided").pvalue
            )
            relative_gap[metric] = float(yes.mean() - no.mean())
        relative_fdr_values = benjamini_hochberg(
            np.asarray([
                relative_p[f"position_{POSITION_LABELS[position]}_mean_log_odds"]
                for position in RELATIVE_POSITIONS
            ])
        )
        relative_fdr = {
            f"position_{POSITION_LABELS[position]}_mean_log_odds": float(value)
            for position, value in zip(RELATIVE_POSITIONS, relative_fdr_values)
        }
        five_yes = frame.loc[frame["Label"] == "Yes", "five_window_contribution"]
        five_no = frame.loc[frame["Label"] == "No", "five_window_contribution"]
        rows.append(
            {
                "cv_scheme": scheme,
                "sequence_families_isolated_between_folds": family_isolated,
                "full_C_markov_class_gap": gap.loc[
                    "C_markov_oof", "class_gap_yes_minus_no"
                ],
                "five_window_class_gap": gap.loc[
                    "five_window_contribution", "class_gap_yes_minus_no"
                ],
                "five_window_fraction_of_full_gap": gap.loc[
                    "five_window_contribution", "fraction_of_total_C_markov_gap"
                ],
                "five_window_mann_whitney_p": mannwhitneyu(
                    five_yes, five_no, alternative="two-sided"
                ).pvalue,
                "exact_gaa_center_class_gap": gap.loc[
                    "exact_gaa_contribution", "class_gap_yes_minus_no"
                ],
                "flank_class_gap": gap.loc[
                    "flank_contribution", "class_gap_yes_minus_no"
                ],
                "AAX_class_gap": relative_gap["position_AAX_mean_log_odds"],
                "AAX_mann_whitney_p": relative_p["position_AAX_mean_log_odds"],
                "AAX_fdr_bh_across_five_positions": relative_fdr[
                    "position_AAX_mean_log_odds"
                ],
                "AXX_class_gap": relative_gap["position_AXX_mean_log_odds"],
                "AXX_mann_whitney_p": relative_p["position_AXX_mean_log_odds"],
                "AXX_fdr_bh_across_five_positions": relative_fdr[
                    "position_AXX_mean_log_odds"
                ],
            }
        )
    return pd.DataFrame(rows)

def cluster_robust_linear_probability(
    frame: pd.DataFrame,
    metric: str,
) -> dict[str, float | int | str]:
    """Exploratory composition-adjusted linear probability association."""
    work = frame.dropna(subset=[metric]).copy()
    lengths = work["Sequence"].str.len().to_numpy(float)
    for base in "ACG":
        work[f"{base}_fraction"] = (
            work["Sequence"].str.count(base).to_numpy(float) / lengths
        )
    work["log_length"] = np.log(lengths)
    columns = ["log_length", "A_fraction", "C_fraction", "G_fraction", metric]
    raw = work[columns].to_numpy(float)
    standard_deviations = raw.std(axis=0, ddof=0)
    if np.any(standard_deviations == 0):
        raise ValueError(f"A predictor has zero variance for metric {metric}")
    standardized = (raw - raw.mean(axis=0)) / standard_deviations
    design = np.column_stack([np.ones(len(work)), standardized])
    target = work["target"].to_numpy(float)

    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residuals = target - design @ coefficients
    bread = np.linalg.pinv(design.T @ design)
    meat = np.zeros((design.shape[1], design.shape[1]), dtype=float)
    groups = work["family_group"].to_numpy()
    unique_groups = np.unique(groups)
    for group in unique_groups:
        mask = groups == group
        cluster_score = design[mask].T @ residuals[mask]
        meat += np.outer(cluster_score, cluster_score)

    n_observations = len(work)
    n_parameters = design.shape[1]
    n_groups = len(unique_groups)
    correction = (n_groups / (n_groups - 1)) * (
        (n_observations - 1) / (n_observations - n_parameters)
    )
    covariance = bread @ meat @ bread * correction
    standard_error = float(np.sqrt(np.diag(covariance))[-1])
    coefficient = float(coefficients[-1])
    t_value = coefficient / standard_error
    p_value = float(2.0 * student_t.sf(abs(t_value), df=n_groups - 1))
    return {
        "metric": metric,
        "standardized_coefficient": coefficient,
        "cluster_robust_se": standard_error,
        "t_value": t_value,
        "degrees_of_freedom": n_groups - 1,
        "p_value": p_value,
        "n_sequences": n_observations,
        "n_family_clusters": n_groups,
        "covariates": "log_length + A_fraction + C_fraction + G_fraction",
    }


def adjusted_associations(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "gaa_rate",
        "five_window_coverage",
        "five_window_contribution",
        "exact_gaa_contribution",
        "flank_contribution",
        "post1_AG_fraction",
        "post1_C_fraction",
    ]
    result = pd.DataFrame(
        [cluster_robust_linear_probability(frame, metric) for metric in metrics]
    )
    result["fdr_bh"] = benjamini_hochberg(result["p_value"].to_numpy())
    return result


def create_figure(
    frame: pd.DataFrame,
    relative_tests: pd.DataFrame,
    decomposition: pd.DataFrame,
    output_path: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = {"Yes": "#D55E00", "No": "#0072B2"}
    rng = np.random.default_rng(RANDOM_SEED)
    fig, axes = plt.subplots(2, 2, figsize=(11.0, 8.0), constrained_layout=True)

    def strip_box(ax, metric: str, ylabel: str, title: str) -> None:
        values = [
            frame.loc[frame["Label"] == label, metric].dropna().to_numpy(float)
            for label in ("No", "Yes")
        ]
        box = ax.boxplot(
            values,
            positions=[0, 1],
            widths=0.52,
            patch_artist=True,
            showfliers=False,
            medianprops={"color": "black", "linewidth": 1.4},
        )
        for patch, label in zip(box["boxes"], ("No", "Yes")):
            patch.set_facecolor(colors[label])
            patch.set_alpha(0.28)
            patch.set_edgecolor(colors[label])
        for position, (label, data) in enumerate(zip(("No", "Yes"), values)):
            jitter = rng.normal(0, 0.055, len(data))
            ax.scatter(
                np.full(len(data), position) + jitter,
                data,
                s=18,
                color=colors[label],
                alpha=0.75,
                edgecolor="white",
                linewidth=0.3,
                zorder=3,
            )
        ax.set_xticks([0, 1], ["single-phase\n(No)", "core-shell\n(Yes)"])
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.axhline(0, color="#777777", linewidth=0.7, alpha=0.65)

    strip_box(
        axes[0, 0],
        "gaa_rate",
        "GAA / all trimer windows",
        "A  Exact GAA occurrence",
    )
    strip_box(
        axes[0, 1],
        "five_window_contribution",
        "Family-grouped OOF contribution to mean C_markov",
        "B  Real-GAA five-window contribution",
    )

    ax = axes[1, 0]
    x = np.arange(5)
    for label, offset in (("No", -0.08), ("Yes", 0.08)):
        subset = relative_tests.set_index("metric")
        means = []
        lows = []
        highs = []
        for relative_position in RELATIVE_POSITIONS:
            metric = f"position_{POSITION_LABELS[relative_position]}_mean_log_odds"
            row = subset.loc[metric]
            means.append(row[f"{label.lower()}_mean"])
            lows.append(row[f"family_bootstrap_{label.lower()}_mean_ci_low"])
            highs.append(row[f"family_bootstrap_{label.lower()}_mean_ci_high"])
        means_array = np.asarray(means)
        error = np.vstack([means_array - np.asarray(lows), np.asarray(highs) - means_array])
        ax.errorbar(
            x + offset,
            means_array,
            yerr=error,
            marker="o",
            markersize=5,
            linewidth=1.5,
            capsize=3,
            color=colors[label],
            label="core-shell (Yes)" if label == "Yes" else "single-phase (No)",
        )
    ax.axhline(0, color="#777777", linewidth=0.7)
    ax.set_xticks(x, [POSITION_LABELS[position] for position in RELATIVE_POSITIONS])
    ax.set_ylabel("Family-grouped OOF mean trimer log-odds")
    ax.set_title("C  Five positions around each real GAA site", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.text(
        3,
        ax.get_ylim()[1] * 0.86,
        "AAX and AXX:\nBH-FDR < 0.05",
        ha="center",
        va="top",
        fontsize=8,
        color="#333333",
    )

    ax = axes[1, 1]
    order = [
        "C_markov_oof",
        "five_window_contribution",
        "exact_gaa_contribution",
        "flank_contribution",
        "non_gaa_contribution",
    ]
    lookup = decomposition.set_index("metric")
    gaps = [lookup.loc[metric, "class_gap_yes_minus_no"] for metric in order]
    labels = [
        "All C_markov",
        "Real-GAA 5 windows",
        "Exact GAA center",
        "Four flanking windows",
        "Other windows",
    ]
    bar_colors = ["#4C4C4C", "#E69F00", "#999999", "#CC79A7", "#56B4E9"]
    y = np.arange(len(order))
    ax.barh(y, gaps, color=bar_colors, alpha=0.88)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.axvline(0, color="#777777", linewidth=0.7)
    ax.set_xlabel("core-shell minus single-phase mean contribution")
    ax.set_title("D  Additive decomposition of the family-grouped OOF gap", loc="left", fontweight="bold")
    for position, value in enumerate(gaps):
        ax.text(
            value + (0.012 if value >= 0 else -0.012),
            position,
            f"{value:.3f}",
            va="center",
            ha="left" if value >= 0 else "right",
            fontsize=8,
        )
    five_fraction = lookup.loc[
        "five_window_contribution", "fraction_of_total_C_markov_gap"
    ]
    ax.text(
        0.98,
        0.70,
        f"GAA-centered windows = {five_fraction:.1%}\nof the total Markov class gap",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.5,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#BBBBBB"},
    )

    fig.suptitle(
        "Real-GAA-site analysis: five overlapping windows in XXGAAXX",
        fontsize=13,
        fontweight="bold",
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    output_path: Path,
    sequence_tests: pd.DataFrame,
    relative_tests: pd.DataFrame,
    context_tests: pd.DataFrame,
    presence: pd.DataFrame,
    decomposition: pd.DataFrame,
    adjusted: pd.DataFrame,
    seg: pd.DataFrame,
    robustness: pd.DataFrame,
) -> None:
    def row(table: pd.DataFrame, metric: str) -> pd.Series:
        return table.loc[table["metric"] == metric].iloc[0]

    gaa_rate = row(sequence_tests, "gaa_rate")
    coverage = row(sequence_tests, "five_window_coverage")
    five = row(sequence_tests, "five_window_contribution")
    center = row(sequence_tests, "exact_gaa_contribution")
    flank = row(sequence_tests, "flank_contribution")
    aax = row(relative_tests, "position_AAX_mean_log_odds")
    axx = row(relative_tests, "position_AXX_mean_log_odds")
    post1_ag = row(context_tests, "post1_AG_fraction")
    post1_c = row(context_tests, "post1_C_fraction")
    present = presence.iloc[0]
    gap = decomposition.set_index("metric")
    adjusted_lookup = adjusted.set_index("metric")
    robustness_lookup = robustness.set_index("cv_scheme")
    frozen_check = robustness_lookup.loc["frozen_stratified_oof"]

    seg_lines = []
    for record in seg.itertuples():
        seg_lines.append(
            f"- {record.Name}（{record.Label}）：GAA={record.gaa_site_count}，"
            f"五窗口 coverage={record.five_window_coverage:.3f}，"
            f"五窗口 family-fold-ensemble contribution={record.five_window_contribution:.3f}，"
            f"冻结模型 P(core-shell)={record.probability:.3f}。"
        )

    report = f"""# 真实 GAA 位点的五窗口统计结果

## 本次修正的统计对象

本报告**不重排 GAA，也不比较 `GAA/AGA/AAG` 的排列顺序**。统计锚点是每条序列中真实出现的 `GAA`。对每个 GAA 位点提取 `XXGAAXX`，并计算其中五个重叠三联体窗口：

`XXG → XGA → GAA → AAX → AXX`

同一条序列中多个 GAA 的重叠窗口在计算“总贡献”时取并集，避免重复计数；分析五个相对位置时则保留每个真实 GAA 位点。训练集中的 Markov 分值全部来自五折 **family-grouped out-of-fold（OOF）** 模型：相似序列家族不会同时进入训练折和验证折，每条序列均由未使用该序列及其同家族序列拟合的 Markov 表评分。

- 训练集：86 条非沉淀序列，core-shell（Yes）47 条，single-phase（No）39 条。
- 独立统计单位是序列；重复序列家族通过 family-cluster bootstrap 计算 95% CI。
- Seg1–Seg6 不参与模型拟合，只作描述性核查。

## 主要结果

### 1. GAA 在 core-shell 序列中更常出现

- 至少含一个真实 GAA：Yes = **{present.yes_present}/47 ({present.yes_presence_fraction:.1%})**，No = **{present.no_present}/39 ({present.no_presence_fraction:.1%})**；Fisher exact OR = **{present.odds_ratio:.2f}**，95% CI `[{present.odds_ratio_ci_low:.2f}, {present.odds_ratio_ci_high:.2f}]`，`p = {present.fisher_exact_p:.3g}`。
- 每条序列 GAA 占全部三联体窗口的比例：Yes = **{gaa_rate.yes_mean:.4f}**，No = **{gaa_rate.no_mean:.4f}**，差值 = **{gaa_rate.mean_difference_yes_minus_no:.4f}**；Mann–Whitney `p = {gaa_rate.mann_whitney_p:.3g}`，BH-FDR = `{gaa_rate.mann_whitney_fdr_bh:.3g}`；family-cluster bootstrap 95% CI `[{gaa_rate.family_bootstrap_difference_ci_low:.4f}, {gaa_rate.family_bootstrap_difference_ci_high:.4f}]`。
- 真实 GAA 的 ±2 三联体窗口覆盖比例：Yes = **{coverage.yes_mean:.4f}**，No = **{coverage.no_mean:.4f}**，`p = {coverage.mann_whitney_p:.3g}`。

### 2. 真实 GAA 五窗口对 family-grouped OOF Markov 分值有可加和的贡献

定义“五窗口贡献”为真实 GAA 所覆盖窗口的 log-odds 总和除以该序列全部三联体窗口数；没有 GAA 的序列贡献记为 0。该指标与非 GAA 窗口贡献严格相加得到完整 `C_markov`。

- 五窗口贡献：Yes = **{five.yes_mean:.4f}**，No = **{five.no_mean:.4f}**，差值 = **{five.mean_difference_yes_minus_no:.4f}**；Mann–Whitney `p = {five.mann_whitney_p:.3g}`，BH-FDR = `{five.mann_whitney_fdr_bh:.3g}`；family-cluster bootstrap 95% CI `[{five.family_bootstrap_difference_ci_low:.4f}, {five.family_bootstrap_difference_ci_high:.4f}]`。
- 完整 family-grouped OOF `C_markov` 的 Yes–No 均值差为 **{gap.loc['C_markov_oof', 'class_gap_yes_minus_no']:.4f}**。其中真实 GAA 五窗口贡献差为 **{gap.loc['five_window_contribution', 'class_gap_yes_minus_no']:.4f}**，即描述性地占总 Markov 类别差异的 **{gap.loc['five_window_contribution', 'fraction_of_total_C_markov_gap']:.1%}**。
- 因而，真实 GAA 邻域确实承载了模型判别信号，但并非全部信号；其余窗口仍贡献 **{gap.loc['non_gaa_contribution', 'fraction_of_total_C_markov_gap']:.1%}**。

### 3. 信号主要不在单独的 GAA 转移，而在 GAA 两侧，尤其下游

- 精确 GAA 中心贡献的类别差仅 **{center.mean_difference_yes_minus_no:.4f}**，约占完整 Markov 类别差异的 **{gap.loc['exact_gaa_contribution', 'fraction_of_total_C_markov_gap']:.2%}**。
- GAA 两侧四个窗口的贡献差为 **{flank.mean_difference_yes_minus_no:.4f}**，约占完整 Markov 类别差异的 **{gap.loc['flank_contribution', 'fraction_of_total_C_markov_gap']:.1%}**，并占 GAA 五窗口贡献差的 **{gap.loc['flank_contribution', 'fraction_of_GAA_five_window_gap']:.1%}**。
- 五个位置中，最清楚的类别差异出现在 GAA 后第一个窗口 `AAX`：Yes 平均 log-odds = **{aax.yes_mean:.3f}**，No = **{aax.no_mean:.3f}**，Mann–Whitney `p = {aax.mann_whitney_p:.3g}`，五位置 BH-FDR = `{aax.mann_whitney_fdr_bh:.3g}`。
- 下一窗口 `AXX` 也有同方向差异：Yes = **{axx.yes_mean:.3f}**，No = **{axx.no_mean:.3f}**，`p = {axx.mann_whitney_p:.3g}`，BH-FDR = `{axx.mann_whitney_fdr_bh:.3g}`。

这说明最合适的解释不是“单独 `P(A|GA)` 决定相态”，而是：**GAA 是局部序列环境的锚点；GAA 出现频率及其后续碱基共同形成与 core-shell 相关的五窗口语法。**

### 4. 原始碱基组成支持下游窗口的解释

仅在含 GAA 且有下游碱基的序列中，以“序列”为统计单位：

- GAA 后第一个碱基为 A/G 的比例：Yes = **{post1_ag.yes_mean:.3f}**（n={int(post1_ag.n_yes)}），No = **{post1_ag.no_mean:.3f}**（n={int(post1_ag.n_no)}），`p = {post1_ag.mann_whitney_p:.3g}`。
- GAA 后第一个碱基为 C 的比例：Yes = **{post1_c.yes_mean:.3f}**，No = **{post1_c.no_mean:.3f}**，`p = {post1_c.mann_whitney_p:.3g}`，上下游组成指标 BH-FDR = `{post1_c.mann_whitney_fdr_bh:.3g}`。

因此 `AAX` 的 Markov 差异有可读的序列基础：single-phase 序列的 GAA 后更常接 C，而 core-shell 序列更常接 A/G。该结果是关联，不等同于单碱基因果效应。

## 组成与家族混杂的限制

在探索性线性概率模型中控制 `log(length) + A_fraction + C_fraction + G_fraction`，并以序列家族计算 cluster-robust SE：

- 五窗口贡献的调整后 `p = {adjusted_lookup.loc['five_window_contribution', 'p_value']:.3g}`；
- GAA 侧翼贡献的调整后 `p = {adjusted_lookup.loc['flank_contribution', 'p_value']:.3g}`；
- GAA 后第一个碱基为 C 的比例，条件分析调整后 `p = {adjusted_lookup.loc['post1_C_fraction', 'p_value']:.3g}`。

这些调整后结果未达到 0.05，说明现有 86 条序列仍不足以把 GAA 邻域作用与总体 A/G/C 组成、长度及重复家族完全分离。严格 family-grouped OOF 已降低同家族信息泄漏，但不能替代组成匹配的独立实验。因此可以把本结果作为**比“32 种通配三联体总和”更直接、更符合真实 GAA 位点的证据**，但不宜写成独立因果证明。

## 两种 OOF 方案的稳健性核查

主分析采用更严格的 family-grouped OOF。作为敏感性分析，原冻结模型使用的普通分层 OOF 得到同方向结果：五窗口贡献差 = **{frozen_check.five_window_class_gap:.4f}**，Mann–Whitney `p = {frozen_check.five_window_mann_whitney_p:.3g}`，约占其完整 Markov 类别差异的 **{frozen_check.five_window_fraction_of_full_gap:.1%}**。因此“真实 GAA 五窗口承载一部分分类信号”的结论对折分方案是稳健的；family-grouped OOF 给出的效应更保守，应作为正文值。

## Seg1–Seg6 描述性核查

{chr(10).join(seg_lines)}

六条 Seg 的五窗口贡献并未按标签完全分离，因此它们不构成独立显著性验证；它们更适合说明冻结模型还同时使用 GAA 之外的物理量和非 GAA 上下文。

## 建议论文表述

> Exact GAA sites were used as anchors to quantify five overlapping trimer windows spanning the local XXGAAXX context. Core-shell sequences showed a higher GAA frequency and a larger family-grouped out-of-fold Markov contribution from these GAA-centered windows than single-phase sequences. Additive decomposition indicated that the GAA-centered windows accounted for approximately {gap.loc['five_window_contribution', 'fraction_of_total_C_markov_gap']:.1%} of the mean Markov-score separation between classes. The isolated GAA transition contributed little to this difference; most GAA-associated signal arose from the flanking windows, particularly the downstream AAX window. These findings support GAA as an anchor of a distributed local sequence context rather than as a stand-alone trimer determinant. Because composition- and family-adjusted associations remained uncertain, the analysis is interpreted as sequence-level association rather than causal evidence.

## 文件说明

- `sequence_site_context_metrics.csv`：86 条训练序列的全部指标。
- `site_instances.csv`：每个真实 GAA 位点的 `XXGAAXX`、五个具体三联体和 family-grouped OOF log-odds。
- `sequence_level_tests.csv`：全体序列指标的类别检验。
- `relative_position_tests.csv`：`XXG/XGA/GAA/AAX/AXX` 五位置检验。
- `flanking_base_tests.csv`：GAA 上下游碱基组成检验。
- `markov_gap_decomposition.csv`：完整 `C_markov` 的可加和分解。
- `composition_adjusted_associations.csv`：长度、组成和家族调整后的探索性结果。
- `seg1_seg6_site_context.csv`：Seg1–Seg6 描述性结果。
- `cv_scheme_robustness.csv`：family-grouped OOF 与冻结分层 OOF 的敏感性比较。
"""
    output_path.write_text(report, encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training, models, frozen_training = build_training_metrics()
    site_instances = build_site_instance_table(training, models)

    all_sequence_metrics = [
        ("gaa_site_count", "GAA site count", "all 86 sequences"),
        ("gaa_rate", "GAA rate", "all 86 sequences"),
        ("five_window_coverage", "GAA five-window coverage", "all 86 sequences"),
        ("C_markov_oof", "full OOF C_markov", "all 86 sequences"),
        (
            "five_window_contribution",
            "real-GAA five-window contribution",
            "all 86 sequences; 0 when GAA absent",
        ),
        (
            "exact_gaa_contribution",
            "exact GAA center contribution",
            "all 86 sequences; 0 when GAA absent",
        ),
        (
            "flank_contribution",
            "four flanking-window contribution",
            "all 86 sequences; 0 when GAA absent",
        ),
        (
            "non_gaa_contribution",
            "non-GAA-window contribution",
            "all 86 sequences",
        ),
    ]
    relative_metrics = [
        (
            f"position_{POSITION_LABELS[position]}_mean_log_odds",
            f"relative position {POSITION_LABELS[position]}",
            "sequences with a valid real-GAA relative window",
        )
        for position in RELATIVE_POSITIONS
    ]
    context_metrics = [
        ("pre1_AG_fraction", "A/G fraction one base before GAA", "GAA-positive sequences with valid flank"),
        ("pre2_AG_fraction", "A/G fraction two bases before GAA", "GAA-positive sequences with valid flank"),
        ("post1_AG_fraction", "A/G fraction one base after GAA", "GAA-positive sequences with valid flank"),
        ("post2_AG_fraction", "A/G fraction two bases after GAA", "GAA-positive sequences with valid flank"),
        ("post1_C_fraction", "C fraction one base after GAA", "GAA-positive sequences with valid flank"),
        ("post2_C_fraction", "C fraction two bases after GAA", "GAA-positive sequences with valid flank"),
    ]

    sequence_tests = metric_test_table(training, all_sequence_metrics, RANDOM_SEED)
    relative_tests = metric_test_table(training, relative_metrics, RANDOM_SEED + 1)
    context_tests = metric_test_table(training, context_metrics, RANDOM_SEED + 2)
    presence = presence_test(training)
    decomposition = markov_gap_decomposition(training)
    adjusted = adjusted_associations(training)
    seg = build_seg_metrics(models)
    robustness = cv_scheme_robustness(training, frozen_training)

    training.to_csv(OUTPUT_DIR / "sequence_site_context_metrics.csv", index=False)
    site_instances.to_csv(OUTPUT_DIR / "site_instances.csv", index=False)
    sequence_tests.to_csv(OUTPUT_DIR / "sequence_level_tests.csv", index=False)
    relative_tests.to_csv(OUTPUT_DIR / "relative_position_tests.csv", index=False)
    context_tests.to_csv(OUTPUT_DIR / "flanking_base_tests.csv", index=False)
    presence.to_csv(OUTPUT_DIR / "gaa_presence_test.csv", index=False)
    decomposition.to_csv(OUTPUT_DIR / "markov_gap_decomposition.csv", index=False)
    adjusted.to_csv(OUTPUT_DIR / "composition_adjusted_associations.csv", index=False)
    seg.to_csv(OUTPUT_DIR / "seg1_seg6_site_context.csv", index=False)
    robustness.to_csv(OUTPUT_DIR / "cv_scheme_robustness.csv", index=False)

    create_figure(
        training,
        relative_tests,
        decomposition,
        OUTPUT_DIR / "gaa_site_context_analysis.png",
    )
    write_report(
        OUTPUT_DIR / "GAA真实位点五窗口统计结果.md",
        sequence_tests,
        relative_tests,
        context_tests,
        presence,
        decomposition,
        adjusted,
        seg,
        robustness,
    )

    print(f"Wrote GAA site-context analysis to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
