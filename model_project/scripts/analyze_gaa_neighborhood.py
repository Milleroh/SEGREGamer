"""Analyze five-window sequence neighborhoods centered on candidate trimers.

The motivating GAA neighborhood is represented by five relative trimer slots::

    XXG, XGA, GAA, AAX, AXX

Two related summaries are intentionally kept separate:

1. ``positional_entry_mean`` expands the five wildcard slots to 41
   trimer-position entries (16 + 4 + 1 + 4 + 16). A trimer can appear in more
   than one relative slot, so this score retains positional double counting.
2. ``unique_set_mass`` deduplicates the wildcard expansion to 32 unique
   trimers. Because unconditional trimer frequencies sum to one, this mass has
   a valid 32-trimer complement and can be used for the proposed group-versus-
   remainder comparison.

The existing second-order Markov table contains conditional probabilities
P(next base | previous two bases). Its 64 values sum to 16, not one. Therefore
``1 - group_sum`` is not a valid complement for that table. Markov results are
reported as mean probabilities/log-odds over the group versus its complement.
"""

from __future__ import annotations

import argparse
from collections import Counter
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, t as student_t, wilcoxon

from .data import (
    PROJECT_DIR,
    load_seg_data,
    load_training_data,
    sequence_family_groups,
)
from .markov import fit_second_order_markov

BASES = "ACGT"
TRIMERS = tuple("".join(parts) for parts in product(BASES, repeat=3))
MOTIFS = ("GAA", "CCT", "CTT")
POSITION_NAMES = ("minus2", "minus1", "center", "plus1", "plus2")
POSITION_SIZES = (16, 4, 1, 4, 16)
N_BOOTSTRAP = 20_000
RANDOM_SEED = 20260728


def position_labels(motif: str) -> tuple[str, ...]:
    """Return labels for XXa, Xab, abc, bcX, and cXX."""
    a, b, c = motif
    return (f"XX{a}", f"X{a}{b}", motif, f"{b}{c}X", f"{c}XX")


def position_memberships(motif: str) -> tuple[set[str], ...]:
    """Expand the five wildcard positions into concrete trimer sets."""
    a, b, c = motif
    return (
        {trimer for trimer in TRIMERS if trimer[2] == a},
        {trimer for trimer in TRIMERS if trimer[1:] == a + b},
        {motif},
        {trimer for trimer in TRIMERS if trimer[:2] == b + c},
        {trimer for trimer in TRIMERS if trimer[0] == c},
    )


def unique_neighborhood(motif: str) -> set[str]:
    positions = position_memberships(motif)
    return set().union(*positions)


def trimer_windows(sequence: str) -> list[str]:
    return [sequence[index : index + 3] for index in range(len(sequence) - 2)]


def sequence_motif_metrics(sequence: str, motif: str) -> dict[str, float | int]:
    windows = trimer_windows(sequence)
    n_windows = len(windows)
    if n_windows == 0:
        raise ValueError("all sequences must contain at least one trimer")

    position_sets = position_memberships(motif)
    position_rates = [
        sum(window in membership for window in windows) / n_windows
        for membership in position_sets
    ]
    neighborhood = set().union(*position_sets)
    exact_starts = [
        index for index, window in enumerate(windows) if window == motif
    ]

    # Actual motif-anchored windows. The unique version remains bounded by one;
    # the slot version counts a window again if multiple motif anchors cover it.
    unique_covered: set[int] = set()
    valid_slot_count = 0
    for start in exact_starts:
        for window_start in range(start - 2, start + 3):
            if 0 <= window_start < n_windows:
                unique_covered.add(window_start)
                valid_slot_count += 1

    positional_sum = float(sum(position_rates))
    unique_mass = float(sum(window in neighborhood for window in windows) / n_windows)
    result: dict[str, float | int] = {
        "n_trimer_windows": n_windows,
        "exact_count": len(exact_starts),
        "exact_rate": len(exact_starts) / n_windows,
        "positional_sum": positional_sum,
        "positional_entry_mean": positional_sum / sum(POSITION_SIZES),
        "unique_set_mass": unique_mass,
        "unique_set_mean": unique_mass / len(neighborhood),
        "complement_mean": (1.0 - unique_mass) / (len(TRIMERS) - len(neighborhood)),
        "anchored_unique_window_count": len(unique_covered),
        "anchored_unique_fraction": len(unique_covered) / n_windows,
        "anchored_slot_count": valid_slot_count,
        "anchored_slot_fraction": valid_slot_count / n_windows,
    }
    for name, label, rate in zip(POSITION_NAMES, position_labels(motif), position_rates):
        result[f"position_{name}_label"] = label
        result[f"position_{name}_rate"] = float(rate)
    return result


def add_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    output = frame.copy()
    output["family_group"] = sequence_family_groups(
        output["Sequence"].to_numpy()
    )
    for motif in MOTIFS:
        metric_rows = [
            sequence_motif_metrics(sequence, motif)
            for sequence in output["Sequence"]
        ]
        metric_frame = pd.DataFrame(metric_rows, index=output.index)
        for column in metric_frame:
            output[f"{motif}_{column}"] = metric_frame[column]
    return output


def pooled_class_summary(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for motif in MOTIFS:
        position_sets = position_memberships(motif)
        neighborhood = unique_neighborhood(motif)
        for label in ("Yes", "No"):
            subset = frame.loc[frame["Label"] == label]
            counts: Counter[str] = Counter()
            for sequence in subset["Sequence"]:
                counts.update(trimer_windows(sequence))
            total = sum(counts.values())
            probabilities = {trimer: counts[trimer] / total for trimer in TRIMERS}
            position_masses = [
                sum(probabilities[trimer] for trimer in membership)
                for membership in position_sets
            ]
            positional_sum = float(sum(position_masses))
            unique_mass = float(
                sum(probabilities[trimer] for trimer in neighborhood)
            )
            row: dict[str, float | int | str] = {
                "motif": motif,
                "class": label,
                "n_sequences": len(subset),
                "n_trimer_windows": total,
                "position_entry_count": sum(POSITION_SIZES),
                "unique_trimer_count": len(neighborhood),
                "complement_trimer_count": len(TRIMERS) - len(neighborhood),
                "exact_motif_probability": probabilities[motif],
                "positional_sum": positional_sum,
                "positional_entry_mean": positional_sum / sum(POSITION_SIZES),
                "positional_enrichment_vs_all64": (
                    positional_sum / sum(POSITION_SIZES)
                ) / (1.0 / len(TRIMERS)),
                "unique_set_mass": unique_mass,
                "unique_set_mean": unique_mass / len(neighborhood),
                "all64_mean": 1.0 / len(TRIMERS),
                "unique_enrichment_vs_all64": (
                    unique_mass / len(neighborhood)
                ) / (1.0 / len(TRIMERS)),
                "complement_mean": (1.0 - unique_mass)
                / (len(TRIMERS) - len(neighborhood)),
                "group_to_complement_mean_ratio": (
                    unique_mass / len(neighborhood)
                )
                / (
                    (1.0 - unique_mass)
                    / (len(TRIMERS) - len(neighborhood))
                ),
            }
            for name, display_label, mass in zip(
                POSITION_NAMES, position_labels(motif), position_masses
            ):
                row[f"position_{name}_label"] = display_label
                row[f"position_{name}_mass"] = float(mass)
            rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_mean_difference(
    yes: np.ndarray,
    no: np.ndarray,
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> tuple[float, float]:
    yes_indices = rng.integers(0, len(yes), size=(n_bootstrap, len(yes)))
    no_indices = rng.integers(0, len(no), size=(n_bootstrap, len(no)))
    differences = yes[yes_indices].mean(axis=1) - no[no_indices].mean(axis=1)
    return tuple(np.quantile(differences, [0.025, 0.975]))


def cluster_bootstrap_mean_difference(
    frame: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
    n_bootstrap: int = N_BOOTSTRAP,
) -> tuple[float, float]:
    groups = np.sort(frame["family_group"].unique())
    group_index = {group: index for index, group in enumerate(groups)}
    yes_sums = np.zeros(len(groups), dtype=float)
    yes_counts = np.zeros(len(groups), dtype=float)
    no_sums = np.zeros(len(groups), dtype=float)
    no_counts = np.zeros(len(groups), dtype=float)

    for group, subset in frame.groupby("family_group"):
        index = group_index[group]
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
    boot_yes_counts = weights @ yes_counts
    boot_no_counts = weights @ no_counts
    valid = (boot_yes_counts > 0) & (boot_no_counts > 0)
    differences = (
        (weights[valid] @ yes_sums) / boot_yes_counts[valid]
        - (weights[valid] @ no_sums) / boot_no_counts[valid]
    )
    return tuple(np.quantile(differences, [0.025, 0.975]))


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


def sequence_level_tests(frame: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED)
    metric_suffixes = (
        "exact_rate",
        "positional_entry_mean",
        "unique_set_mass",
        "anchored_unique_fraction",
    )
    rows: list[dict[str, float | int | str]] = []
    for motif in MOTIFS:
        for suffix in metric_suffixes:
            metric = f"{motif}_{suffix}"
            yes = frame.loc[frame["Label"] == "Yes", metric].to_numpy(float)
            no = frame.loc[frame["Label"] == "No", metric].to_numpy(float)
            u_statistic, p_value = mannwhitneyu(yes, no, alternative="two-sided")
            ci_low, ci_high = bootstrap_mean_difference(yes, no, rng)
            cluster_low, cluster_high = cluster_bootstrap_mean_difference(
                frame, metric, rng
            )
            rows.append(
                {
                    "motif": motif,
                    "metric": suffix,
                    "n_yes": len(yes),
                    "n_no": len(no),
                    "yes_mean": yes.mean(),
                    "yes_median": np.median(yes),
                    "no_mean": no.mean(),
                    "no_median": np.median(no),
                    "mean_difference_yes_minus_no": yes.mean() - no.mean(),
                    "bootstrap_ci_low": ci_low,
                    "bootstrap_ci_high": ci_high,
                    "family_cluster_bootstrap_ci_low": cluster_low,
                    "family_cluster_bootstrap_ci_high": cluster_high,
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


def safe_wilcoxon(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    differences = left - right
    if np.allclose(differences, 0.0):
        return 0.0, 1.0
    statistic, p_value = wilcoxon(
        left,
        right,
        alternative="two-sided",
        zero_method="wilcox",
    )
    return float(statistic), float(p_value)


def control_comparisons(frame: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_SEED + 1)
    metric_suffixes = (
        "exact_rate",
        "positional_entry_mean",
        "unique_set_mass",
        "anchored_unique_fraction",
    )
    rows: list[dict[str, float | int | str]] = []
    for control in ("CCT", "CTT"):
        for suffix in metric_suffixes:
            difference_column = f"GAA_minus_{control}_{suffix}"
            frame[difference_column] = (
                frame[f"GAA_{suffix}"] - frame[f"{control}_{suffix}"]
            )
            yes = frame.loc[
                frame["Label"] == "Yes", difference_column
            ].to_numpy(float)
            no = frame.loc[
                frame["Label"] == "No", difference_column
            ].to_numpy(float)
            u_statistic, p_value = mannwhitneyu(
                yes, no, alternative="two-sided"
            )
            ci_low, ci_high = bootstrap_mean_difference(yes, no, rng)
            cluster_low, cluster_high = cluster_bootstrap_mean_difference(
                frame, difference_column, rng
            )
            row: dict[str, float | int | str] = {
                "control_motif": control,
                "metric": suffix,
                "yes_mean_GAA_minus_control": yes.mean(),
                "no_mean_GAA_minus_control": no.mean(),
                "difference_in_differences": yes.mean() - no.mean(),
                "bootstrap_ci_low": ci_low,
                "bootstrap_ci_high": ci_high,
                "family_cluster_bootstrap_ci_low": cluster_low,
                "family_cluster_bootstrap_ci_high": cluster_high,
                "mann_whitney_u": u_statistic,
                "mann_whitney_p": p_value,
                "rank_biserial": rank_biserial_from_u(
                    u_statistic, len(yes), len(no)
                ),
            }
            for label in ("Yes", "No"):
                subset = frame.loc[frame["Label"] == label]
                statistic, paired_p = safe_wilcoxon(
                    subset[f"GAA_{suffix}"].to_numpy(float),
                    subset[f"{control}_{suffix}"].to_numpy(float),
                )
                row[f"{label.lower()}_paired_wilcoxon_statistic"] = statistic
                row[f"{label.lower()}_paired_wilcoxon_p"] = paired_p
            rows.append(row)
    result = pd.DataFrame(rows)
    result["mann_whitney_fdr_bh"] = benjamini_hochberg(
        result["mann_whitney_p"].to_numpy()
    )
    return result


def cluster_robust_linear_probability(
    frame: pd.DataFrame,
    metric: str,
) -> dict[str, float | int | str]:
    """Composition-adjusted exploratory association with cluster-robust SE.

    The binary target is modeled with an OLS linear-probability model to keep
    the cluster sandwich estimator transparent and dependency-light. All
    predictors are standardized; the reported motif coefficient is therefore
    the target change associated with a one-SD increase in the motif metric.
    """
    work = frame.copy()
    lengths = work["Sequence"].str.len().to_numpy(float)
    for base in "ACG":  # T is the reference composition to avoid exact collinearity.
        work[f"{base}_fraction"] = (
            work["Sequence"].str.count(base).to_numpy(float) / lengths
        )
    work["log_length"] = np.log(lengths)
    columns = ["log_length", "A_fraction", "C_fraction", "G_fraction", metric]
    raw = work[columns].to_numpy(float)
    means = raw.mean(axis=0)
    standard_deviations = raw.std(axis=0, ddof=0)
    standardized = (raw - means) / standard_deviations
    design = np.column_stack([np.ones(len(work)), standardized])
    target = work["target"].to_numpy(float)

    coefficients = np.linalg.lstsq(design, target, rcond=None)[0]
    residuals = target - design @ coefficients
    bread = np.linalg.inv(design.T @ design)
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
    small_sample_correction = (
        n_groups / (n_groups - 1)
    ) * ((n_observations - 1) / (n_observations - n_parameters))
    covariance = bread @ meat @ bread * small_sample_correction
    standard_errors = np.sqrt(np.diag(covariance))
    coefficient = coefficients[-1]
    standard_error = standard_errors[-1]
    t_value = coefficient / standard_error
    p_value = 2.0 * student_t.sf(abs(t_value), df=n_groups - 1)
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
        "GAA_exact_rate",
        "GAA_positional_entry_mean",
        "GAA_unique_set_mass",
        "GAA_anchored_unique_fraction",
        "GAA_minus_CCT_unique_set_mass",
        "GAA_minus_CTT_unique_set_mass",
    ]
    rows = [cluster_robust_linear_probability(frame, metric) for metric in metrics]
    result = pd.DataFrame(rows)
    result["fdr_bh"] = benjamini_hochberg(result["p_value"].to_numpy())
    return result


def markov_bootstrap_summary(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    fitted = fit_second_order_markov(sequences, labels, alpha=1.0)
    table = pd.DataFrame(fitted.trimer_table())
    table["total_count"] = table["single_count"] + table["core_shell_count"]

    sequence_counts = np.zeros((len(frame), len(TRIMERS)), dtype=float)
    trimer_index = {trimer: index for index, trimer in enumerate(TRIMERS)}
    for row_index, sequence in enumerate(sequences):
        for window in trimer_windows(sequence):
            sequence_counts[row_index, trimer_index[window]] += 1.0
    single_counts = sequence_counts[labels == 0]
    core_counts = sequence_counts[labels == 1]
    rng = np.random.default_rng(RANDOM_SEED + 2)
    single_weights = rng.multinomial(
        len(single_counts),
        np.repeat(1.0 / len(single_counts), len(single_counts)),
        size=N_BOOTSTRAP,
    )
    core_weights = rng.multinomial(
        len(core_counts),
        np.repeat(1.0 / len(core_counts), len(core_counts)),
        size=N_BOOTSTRAP,
    )
    boot_single = (single_weights @ single_counts).reshape(
        N_BOOTSTRAP, 16, 4
    )
    boot_core = (core_weights @ core_counts).reshape(N_BOOTSTRAP, 16, 4)
    p_single = (boot_single + 1.0) / (boot_single + 1.0).sum(
        axis=2, keepdims=True
    )
    p_core = (boot_core + 1.0) / (boot_core + 1.0).sum(
        axis=2, keepdims=True
    )
    boot_log_odds = np.log(p_core / p_single).reshape(N_BOOTSTRAP, 64)

    summary_rows: list[dict[str, float | int | str]] = []
    position_rows: list[dict[str, float | int | str]] = []
    log_odds = table["log_odds_contribution"].to_numpy(float)
    p_single_point = table["P_next_given_context_single"].to_numpy(float)
    p_core_point = table["P_next_given_context_core_shell"].to_numpy(float)
    total_counts = table["total_count"].to_numpy(float)

    for motif in MOTIFS:
        neighborhood = unique_neighborhood(motif)
        mask = np.asarray([trimer in neighborhood for trimer in TRIMERS])
        group_boot = boot_log_odds[:, mask].mean(axis=1)
        complement_boot = boot_log_odds[:, ~mask].mean(axis=1)
        contrast_boot = group_boot - complement_boot
        group_weighted = np.average(log_odds[mask], weights=total_counts[mask])
        complement_weighted = np.average(
            log_odds[~mask], weights=total_counts[~mask]
        )
        summary_rows.append(
            {
                "motif": motif,
                "group_size": int(mask.sum()),
                "complement_size": int((~mask).sum()),
                "sum_all64_P_single": p_single_point.sum(),
                "sum_all64_P_core_shell": p_core_point.sum(),
                "group_mean_P_single": p_single_point[mask].mean(),
                "complement_mean_P_single": p_single_point[~mask].mean(),
                "group_mean_P_core_shell": p_core_point[mask].mean(),
                "complement_mean_P_core_shell": p_core_point[~mask].mean(),
                "group_mean_log_odds": log_odds[mask].mean(),
                "group_mean_log_odds_ci_low": np.quantile(group_boot, 0.025),
                "group_mean_log_odds_ci_high": np.quantile(group_boot, 0.975),
                "complement_mean_log_odds": log_odds[~mask].mean(),
                "complement_mean_log_odds_ci_low": np.quantile(
                    complement_boot, 0.025
                ),
                "complement_mean_log_odds_ci_high": np.quantile(
                    complement_boot, 0.975
                ),
                "group_minus_complement_log_odds": (
                    log_odds[mask].mean() - log_odds[~mask].mean()
                ),
                "contrast_bootstrap_ci_low": np.quantile(contrast_boot, 0.025),
                "contrast_bootstrap_ci_high": np.quantile(contrast_boot, 0.975),
                "contrast_bootstrap_two_sided_p": min(
                    1.0,
                    2.0
                    * min(
                        np.mean(contrast_boot <= 0.0),
                        np.mean(contrast_boot >= 0.0),
                    ),
                ),
                "count_weighted_group_mean_log_odds": group_weighted,
                "count_weighted_complement_mean_log_odds": complement_weighted,
                "exact_motif_log_odds": table.loc[
                    table["trimer"] == motif, "log_odds_contribution"
                ].iloc[0],
            }
        )

        for position_name, display_label, membership in zip(
            POSITION_NAMES,
            position_labels(motif),
            position_memberships(motif),
        ):
            position_mask = np.asarray(
                [trimer in membership for trimer in TRIMERS]
            )
            position_boot = boot_log_odds[:, position_mask].mean(axis=1)
            position_rows.append(
                {
                    "motif": motif,
                    "relative_position": position_name,
                    "wildcard_label": display_label,
                    "expanded_entry_count": int(position_mask.sum()),
                    "mean_P_single": p_single_point[position_mask].mean(),
                    "mean_P_core_shell": p_core_point[position_mask].mean(),
                    "mean_log_odds": log_odds[position_mask].mean(),
                    "bootstrap_ci_low": np.quantile(position_boot, 0.025),
                    "bootstrap_ci_high": np.quantile(position_boot, 0.975),
                    "count_weighted_mean_log_odds": np.average(
                        log_odds[position_mask],
                        weights=total_counts[position_mask],
                    ),
                }
            )
    return pd.DataFrame(summary_rows), pd.DataFrame(position_rows)


def membership_table() -> pd.DataFrame:
    rows: list[dict[str, int | str]] = []
    for trimer in TRIMERS:
        row: dict[str, int | str] = {"trimer": trimer}
        for motif in MOTIFS:
            memberships = position_memberships(motif)
            row[f"{motif}_unique_set"] = int(
                any(trimer in membership for membership in memberships)
            )
            for position_name, membership in zip(POSITION_NAMES, memberships):
                row[f"{motif}_{position_name}"] = int(trimer in membership)
        rows.append(row)
    return pd.DataFrame(rows)


def create_figure(
    metrics: pd.DataFrame,
    markov_summary: pd.DataFrame,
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
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)

    def distribution_panel(ax, suffix: str, ylabel: str, title: str) -> None:
        positions = np.arange(len(MOTIFS), dtype=float)
        offsets = {"No": -0.16, "Yes": 0.16}
        for label in ("No", "Yes"):
            for motif_index, motif in enumerate(MOTIFS):
                values = metrics.loc[
                    metrics["Label"] == label, f"{motif}_{suffix}"
                ].to_numpy(float)
                x_center = positions[motif_index] + offsets[label]
                jitter = rng.normal(0.0, 0.035, size=len(values))
                ax.scatter(
                    np.repeat(x_center, len(values)) + jitter,
                    values,
                    s=18,
                    alpha=0.48,
                    color=colors[label],
                    edgecolor="none",
                )
                q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
                ax.vlines(x_center, q1, q3, color=colors[label], linewidth=5)
                ax.hlines(
                    median,
                    x_center - 0.07,
                    x_center + 0.07,
                    color="black",
                    linewidth=1.4,
                )
        ax.set_xticks(positions, MOTIFS)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontweight="bold")
        ax.grid(axis="y", alpha=0.2)

    distribution_panel(
        axes[0, 0],
        "exact_rate",
        "Fraction of all trimer windows",
        "A  Exact motif frequency",
    )
    distribution_panel(
        axes[0, 1],
        "unique_set_mass",
        "Fraction of all trimer windows",
        "B  Deduplicated five-window neighborhood mass",
    )

    ax = axes[1, 0]
    controls = ("CCT", "CTT")
    x_positions = np.arange(len(controls), dtype=float)
    for label in ("No", "Yes"):
        offset = -0.16 if label == "No" else 0.16
        for index, control in enumerate(controls):
            values = (
                metrics.loc[metrics["Label"] == label, "GAA_unique_set_mass"]
                - metrics.loc[
                    metrics["Label"] == label, f"{control}_unique_set_mass"
                ]
            ).to_numpy(float)
            x_center = x_positions[index] + offset
            jitter = rng.normal(0.0, 0.035, size=len(values))
            ax.scatter(
                np.repeat(x_center, len(values)) + jitter,
                values,
                s=18,
                alpha=0.48,
                color=colors[label],
                edgecolor="none",
            )
            q1, median, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.vlines(x_center, q1, q3, color=colors[label], linewidth=5)
            ax.hlines(
                median,
                x_center - 0.07,
                x_center + 0.07,
                color="black",
                linewidth=1.4,
            )
    ax.axhline(0.0, color="#666666", linewidth=0.8, linestyle="--")
    ax.set_xticks(x_positions, ["GAA - CCT", "GAA - CTT"])
    ax.set_ylabel("Neighborhood-mass difference")
    ax.set_title("C  Sequence-level negative-control contrasts", loc="left", fontweight="bold")
    ax.grid(axis="y", alpha=0.2)

    ax = axes[1, 1]
    width = 0.34
    positions = np.arange(len(MOTIFS), dtype=float)
    group_values = markov_summary.set_index("motif").loc[
        list(MOTIFS), "group_mean_log_odds"
    ].to_numpy(float)
    complement_values = markov_summary.set_index("motif").loc[
        list(MOTIFS), "complement_mean_log_odds"
    ].to_numpy(float)
    ax.bar(
        positions - width / 2,
        group_values,
        width=width,
        color="#CC79A7",
        label="Five-window set",
    )
    ax.bar(
        positions + width / 2,
        complement_values,
        width=width,
        color="#999999",
        label="Complement",
    )
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_xticks(positions, MOTIFS)
    ax.set_ylabel("Mean Markov log-odds")
    ax.set_title("D  Conditional Markov context summary", loc="left", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.2)

    handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["Yes"], label="Core-shell (Yes)", markersize=6),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=colors["No"], label="Single-phase (No)", markersize=6),
    ]
    axes[0, 0].legend(
        handles=handles,
        loc="upper right",
        frameon=False,
        fontsize=8,
    )
    fig.suptitle(
        "GAA five-window neighborhood analysis",
        fontsize=13,
        fontweight="bold",
        y=1.015,
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_report(
    output_path: Path,
    class_summary: pd.DataFrame,
    tests: pd.DataFrame,
    controls: pd.DataFrame,
    markov_summary: pd.DataFrame,
    adjusted: pd.DataFrame,
) -> None:
    def class_row(motif: str, label: str) -> pd.Series:
        return class_summary.loc[
            (class_summary["motif"] == motif)
            & (class_summary["class"] == label)
        ].iloc[0]

    gaa_yes = class_row("GAA", "Yes")
    gaa_no = class_row("GAA", "No")
    gaa_exact = tests.loc[
        (tests["motif"] == "GAA") & (tests["metric"] == "exact_rate")
    ].iloc[0]
    gaa_mass = tests.loc[
        (tests["motif"] == "GAA") & (tests["metric"] == "unique_set_mass")
    ].iloc[0]
    gaa_anchor = tests.loc[
        (tests["motif"] == "GAA")
        & (tests["metric"] == "anchored_unique_fraction")
    ].iloc[0]
    cct_contrast = controls.loc[
        (controls["control_motif"] == "CCT")
        & (controls["metric"] == "unique_set_mass")
    ].iloc[0]
    ctt_contrast = controls.loc[
        (controls["control_motif"] == "CTT")
        & (controls["metric"] == "unique_set_mass")
    ].iloc[0]
    markov_gaa = markov_summary.loc[markov_summary["motif"] == "GAA"].iloc[0]
    adjusted_exact = adjusted.loc[
        adjusted["metric"] == "GAA_exact_rate"
    ].iloc[0]
    adjusted_mass = adjusted.loc[
        adjusted["metric"] == "GAA_unique_set_mass"
    ].iloc[0]

    report = f"""# GAA 五窗口序列统计结果

分析日期：2026-07-28

## 数据范围

- 推断统计使用 canonical 训练集 86 条序列：core-shell（Yes）47 条、single-phase（No）39 条。
- Precipitates 未纳入二分类统计。
- Fig. 4c 的 Seg1–Seg6 未混入训练集检验，另行输出描述性结果。

## 先纠正两个计数/概率口径

1. `XXG + XGA + GAA + AAX + AXX` 展开后是 **41 个“位置-三联体条目”**（16+4+1+4+16），不是 16 个。由于同一个三联体可能落入多个位置类别，去重后是 **32 种唯一三联体**。
2. 现有 Markov 图中的概率是 `P(next base | previous two bases, class)`。每个二碱基 context 下四种 next base 的概率和为 1，因此 64 个条件概率总和为 16，而不是 1。故不能在 Markov 条件概率表上使用 `1 - [P(XXG)+...]`。本报告用**无条件三联体频率**完成“总和与剩余组”的比较；Markov 表只比较组内/组外的平均条件概率和平均 log-odds。

## 主要结果

### 1. 精确 GAA 本身已经富集，但效应不是只落在 GAA 一个三联体上

- 每条序列中 GAA 占全部三联体窗口的平均比例：Yes = **{gaa_exact['yes_mean']:.4f}**，No = **{gaa_exact['no_mean']:.4f}**，差值 = **{gaa_exact['mean_difference_yes_minus_no']:.4f}**。
- Mann–Whitney `p = {gaa_exact['mann_whitney_p']:.3g}`，BH-FDR = `{gaa_exact['mann_whitney_fdr_bh']:.3g}`，rank-biserial effect size = `{gaa_exact['rank_biserial']:.3f}`。
- 家族聚类 bootstrap 的均值差 95% CI：`[{gaa_exact['family_cluster_bootstrap_ci_low']:.4f}, {gaa_exact['family_cluster_bootstrap_ci_high']:.4f}]`。

### 2. 去重后的 GAA 五窗口集合比单独 GAA 分得更开

- 32 种唯一 GAA-neighborhood 三联体的序列级 mass：Yes = **{gaa_mass['yes_mean']:.4f}**，No = **{gaa_mass['no_mean']:.4f}**，差值 = **{gaa_mass['mean_difference_yes_minus_no']:.4f}**。
- Mann–Whitney `p = {gaa_mass['mann_whitney_p']:.3g}`，BH-FDR = `{gaa_mass['mann_whitney_fdr_bh']:.3g}`，rank-biserial = `{gaa_mass['rank_biserial']:.3f}`。
- 家族聚类 bootstrap 95% CI：`[{gaa_mass['family_cluster_bootstrap_ci_low']:.4f}, {gaa_mass['family_cluster_bootstrap_ci_high']:.4f}]`。
- 以实际 GAA 出现位置为锚点，±2 个三联体窗口的唯一覆盖比例：Yes = **{gaa_anchor['yes_mean']:.4f}**，No = **{gaa_anchor['no_mean']:.4f}**，`p = {gaa_anchor['mann_whitney_p']:.3g}`。

按类别汇总全部窗口时：

- Yes：GAA 五窗口唯一集合的总概率 mass = **{gaa_yes['unique_set_mass']:.4f}**；组内每种三联体平均概率 = **{gaa_yes['unique_set_mean']:.5f}**；相对 64 种三联体总体平均值 `1/64` 的 enrichment = **{gaa_yes['unique_enrichment_vs_all64']:.3f}×**；组内/剩余组平均概率比 = **{gaa_yes['group_to_complement_mean_ratio']:.3f}×**。
- No：对应 mass = **{gaa_no['unique_set_mass']:.4f}**；组内平均概率 = **{gaa_no['unique_set_mean']:.5f}**；相对 `1/64` enrichment = **{gaa_no['unique_enrichment_vs_all64']:.3f}×**；组内/剩余组平均概率比 = **{gaa_no['group_to_complement_mean_ratio']:.3f}×**。

### 3. 与 CCT/CTT 阴性 motif 的同构比较

- `GAA set mass - CCT set mass`：Yes 平均 = **{cct_contrast['yes_mean_GAA_minus_control']:.4f}**，No 平均 = **{cct_contrast['no_mean_GAA_minus_control']:.4f}**；difference-in-differences = **{cct_contrast['difference_in_differences']:.4f}**，`p = {cct_contrast['mann_whitney_p']:.3g}`。
- `GAA set mass - CTT set mass`：Yes 平均 = **{ctt_contrast['yes_mean_GAA_minus_control']:.4f}**，No 平均 = **{ctt_contrast['no_mean_GAA_minus_control']:.4f}**；difference-in-differences = **{ctt_contrast['difference_in_differences']:.4f}**，`p = {ctt_contrast['mann_whitney_p']:.3g}`。

### 4. Markov 点估计与“效应分布在邻域”一致，但不应作为独立显著性证据

- 精确 GAA 的单个 Markov log-odds = **{markov_gaa['exact_motif_log_odds']:.4f}**，接近中性。
- GAA 五窗口 32-trimer 集合的平均 log-odds = **{markov_gaa['group_mean_log_odds']:.4f}**，其余 32 种为 **{markov_gaa['complement_mean_log_odds']:.4f}**；差值 = **{markov_gaa['group_minus_complement_log_odds']:.4f}**。
- bootstrap 95% CI：`[{markov_gaa['contrast_bootstrap_ci_low']:.4f}, {markov_gaa['contrast_bootstrap_ci_high']:.4f}]`，two-sided bootstrap `p = {markov_gaa['contrast_bootstrap_two_sided_p']:.3g}`。该区间跨过 0，因此这里只能作为方向一致的描述性结果。

这与文档中的直觉方向一致：如果只看 `P(A | GA)`，GAA 在两类里都可能很常见，因此单个 GAA 条目的 log-odds 不大；把它前后重叠窗口一起看，点估计显示 GAA-like sequence-neighborhood enrichment。不过，Markov 组对比的 bootstrap 不确定性仍较大，不能据此单独宣称该邻域具有显著独立作用。

## 重要限制

这些新指标**非常适合做描述性展示**，但暂时不能单独证明 GAA 的特异因果作用：

- 在用序列家族作为 cluster、并控制 `log(length) + A_fraction + C_fraction + G_fraction` 的探索性线性概率模型中，GAA exact rate 的调整后 `p = {adjusted_exact['p_value']:.3g}`，GAA 五窗口 set mass 的调整后 `p = {adjusted_mass['p_value']:.3g}`。
- 说明五窗口指标与序列长度、A-rich/G-rich composition 和重复家族高度纠缠。CCT/CTT 也不是 composition-matched control，因此阴性对照差异可能被碱基组成放大。

## 建议用于论文/补充材料的表述

> Core-shell sequences were enriched not only in exact GAA trimers but also in the broader set of overlapping trimer contexts expected around a GAA motif. After deduplicating the five wildcard windows (XXG, XGA, GAA, AAX and AXX), the resulting 32-context set accounted for a substantially larger fraction of trimer windows in core-shell than in single-phase sequences. The point estimates of the corresponding Markov log-odds were positive for the GAA-neighborhood set but negative for its complement, whereas the isolated GAA transition itself was nearly neutral. Although the aggregate Markov contrast remained uncertain under sequence bootstrap, the sequence-frequency results support a distributed GAA-like local context rather than an independently measured energetic contribution of a single trimer.

不建议写成“GAA 已被证明是独立决定因素”。若要增强因果性，下一步应使用长度和 A/C/G/T 组成匹配的序列对，优先比较 `GAA→AGA/AAG`、位置打乱或同一家族内的单点/局部置换突变。
"""
    output_path.write_text(report, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_DIR / "outputs" / "gaa_neighborhood_analysis",
    )
    args = parser.parse_args()
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    training = add_metrics(load_training_data())
    class_summary = pooled_class_summary(training)
    tests = sequence_level_tests(training)
    controls = control_comparisons(training)
    adjusted = adjusted_associations(training)
    markov_summary, markov_positions = markov_bootstrap_summary(training)
    memberships = membership_table()

    # Seg1-Seg6 are descriptive only and get a fresh family label local to that table.
    seg = add_metrics(load_seg_data())

    training.to_csv(output_dir / "sequence_metrics.csv", index=False)
    seg.to_csv(output_dir / "seg1_seg6_metrics.csv", index=False)
    class_summary.to_csv(output_dir / "class_pooled_summary.csv", index=False)
    tests.to_csv(output_dir / "sequence_level_tests.csv", index=False)
    controls.to_csv(output_dir / "negative_control_comparisons.csv", index=False)
    adjusted.to_csv(output_dir / "composition_adjusted_associations.csv", index=False)
    markov_summary.to_csv(output_dir / "markov_neighborhood_summary.csv", index=False)
    markov_positions.to_csv(output_dir / "markov_position_summary.csv", index=False)
    memberships.to_csv(output_dir / "trimer_membership.csv", index=False)

    create_figure(
        training,
        markov_summary,
        output_dir / "gaa_neighborhood_analysis.png",
    )
    write_report(
        output_dir / "GAA五窗口统计结果.md",
        class_summary,
        tests,
        controls,
        markov_summary,
        adjusted,
    )
    print(f"Wrote GAA neighborhood analysis to: {output_dir}")


if __name__ == "__main__":
    main()
