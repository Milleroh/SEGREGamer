"""Plot ROC, PR, and cross-fitted SHAP summaries for Physics + C_local_phys RF.

The figure uses the canonical 86-row non-precipitate training set.  ROC and PR
curves use repeated-stratified OOF probabilities aggregated per sequence. SHAP
values are generated from each held-out validation fold and then aggregated per
sequence, so the explanatory panels do not use an in-sample fitted model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .data import load_training_data, sequence_family_groups
from .physical_context_candidate import (
    RF_KWARGS,
    _feature_matrix,
    _inner_splits,
    _oof_context_scores,
    _split_iterator,
)
from .physics import PHYSICS_NAMES, feature_matrix
from .physical_window_context import fit_physical_window_context


FEATURE_NAMES = ("Delta epsilon", "Delta stack", "stack_mean", "C_local_phys")
FEATURE_COLUMNS = ("delta_eps", "delta_stack", "stack_mean", "C_local_phys")
OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs" / "viz"
SEED = 20260714
N_BOOTSTRAP = 2000


def _aggregate_repeated_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    selected = predictions.loc[
        (predictions["cv_scheme"] == "repeated_stratified")
        & (predictions["model"] == "physics_local_context_rf")
    ].copy()
    if selected.empty:
        raise RuntimeError("No repeated-stratified C_local_phys predictions found")
    grouped = (
        selected.groupby(["sample_index", "ID", "Name", "label"], as_index=False)["probability"]
        .mean()
        .rename(columns={"probability": "mean_probability"})
    )
    return grouped.sort_values("sample_index").reset_index(drop=True)


def _roc_curve(labels: np.ndarray, probabilities: np.ndarray, grid: np.ndarray) -> np.ndarray:
    from sklearn.metrics import roc_curve

    fpr, tpr, _ = roc_curve(labels, probabilities)
    order = np.argsort(fpr)
    return np.interp(grid, fpr[order], tpr[order], left=tpr[order][0], right=tpr[order][-1])


def _pr_curve(labels: np.ndarray, probabilities: np.ndarray, grid: np.ndarray) -> np.ndarray:
    from sklearn.metrics import precision_recall_curve

    precision, recall, _ = precision_recall_curve(labels, probabilities)
    order = np.argsort(recall)
    return np.interp(grid, recall[order], precision[order], left=precision[order][0], right=precision[order][-1])


def _bootstrap_curves(
    labels: np.ndarray,
    probabilities: np.ndarray,
    seed: int = SEED,
    n_bootstrap: int = N_BOOTSTRAP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    from sklearn.metrics import auc, average_precision_score, roc_auc_score

    rng = np.random.default_rng(seed)
    roc_grid = np.linspace(0.0, 1.0, 201)
    pr_grid = np.linspace(0.0, 1.0, 201)
    roc_boot = []
    pr_boot = []
    auc_values = []
    ap_values = []
    n = len(labels)
    for _ in range(n_bootstrap):
        indices = rng.integers(0, n, size=n)
        boot_labels = labels[indices]
        if len(np.unique(boot_labels)) < 2:
            continue
        boot_probabilities = probabilities[indices]
        roc_boot.append(_roc_curve(boot_labels, boot_probabilities, roc_grid))
        pr_boot.append(_pr_curve(boot_labels, boot_probabilities, pr_grid))
        auc_values.append(roc_auc_score(boot_labels, boot_probabilities))
        ap_values.append(average_precision_score(boot_labels, boot_probabilities))

    roc_boot_array = np.asarray(roc_boot)
    pr_boot_array = np.asarray(pr_boot)
    roc_mean = _roc_curve(labels, probabilities, roc_grid)
    pr_mean = _pr_curve(labels, probabilities, pr_grid)
    roc_frame = pd.DataFrame(
        {
            "fpr": roc_grid,
            "tpr": roc_mean,
            "tpr_low_95": np.quantile(roc_boot_array, 0.025, axis=0),
            "tpr_high_95": np.quantile(roc_boot_array, 0.975, axis=0),
        }
    )
    pr_frame = pd.DataFrame(
        {
            "recall": pr_grid,
            "precision": pr_mean,
            "precision_low_95": np.quantile(pr_boot_array, 0.025, axis=0),
            "precision_high_95": np.quantile(pr_boot_array, 0.975, axis=0),
        }
    )
    roc_frame.attrs["auc"] = float(roc_auc_score(labels, probabilities))
    roc_frame.attrs["auc_low_95"] = float(np.quantile(auc_values, 0.025))
    roc_frame.attrs["auc_high_95"] = float(np.quantile(auc_values, 0.975))
    pr_frame.attrs["average_precision"] = float(average_precision_score(labels, probabilities))
    pr_frame.attrs["average_precision_low_95"] = float(np.quantile(ap_values, 0.025))
    pr_frame.attrs["average_precision_high_95"] = float(np.quantile(ap_values, 0.975))
    return roc_frame, pr_frame


def _positive_class_shap_values(explainer, values: np.ndarray) -> np.ndarray:
    shap_values = explainer(values)
    raw = shap_values.values if hasattr(shap_values, "values") else shap_values
    if isinstance(raw, list):
        raw = raw[1]
    raw = np.asarray(raw)
    if raw.ndim == 3:
        # SHAP versions differ between (n, features, classes) and
        # (n, classes, features); select the positive class robustly.
        if raw.shape[1] == values.shape[1]:
            raw = raw[:, :, 1]
        else:
            raw = raw[:, 1, :]
    return np.asarray(raw, dtype=float)


def _cross_fitted_shap(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap
    from sklearn.ensemble import RandomForestClassifier

    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, float | int]] = []

    for repeat, fold, train, validation in _split_iterator(
        labels,
        groups,
        "repeated_stratified",
        repeats=5,
        seed=42,
    ):
        local_sequences = sequences[train]
        local_labels = labels[train]
        local_groups = sequence_family_groups(local_sequences)
        inner = _inner_splits(
            local_labels,
            local_groups,
            "repeated_stratified",
            seed=1000 + repeat * 5 + fold,
        )
        context_train = _oof_context_scores(local_sequences, local_labels, inner)
        fitted_context = fit_physical_window_context(local_sequences, local_labels, order=1)
        context_validation = fitted_context.score_many(sequences[validation])
        train_x = _feature_matrix(physics[train], context_train)
        validation_x = _feature_matrix(physics[validation], context_validation)

        model = RandomForestClassifier(
            random_state=1000 + repeat * 5 + fold + 1,
            **RF_KWARGS,
        )
        model.fit(train_x, local_labels)
        explainer = shap.TreeExplainer(model)
        shap_values = _positive_class_shap_values(explainer, validation_x)
        for local_index, row_index in enumerate(validation):
            record = {
                "repeat": int(repeat),
                "fold": int(fold),
                "sample_index": int(row_index),
                "ID": frame.iloc[row_index]["ID"],
                "Name": frame.iloc[row_index]["Name"],
                "label": int(labels[row_index]),
            }
            record.update(
                {
                    feature: float(shap_values[local_index, feature_index])
                    for feature_index, feature in enumerate(FEATURE_COLUMNS)
                }
            )
            record.update(
                {
                    f"value_{feature}": float(validation_x[local_index, feature_index])
                    for feature_index, feature in enumerate(FEATURE_COLUMNS)
                }
            )
            rows.append(record)

    shap_long = pd.DataFrame(rows)
    shap_mean = (
        shap_long.groupby(["sample_index", "ID", "Name", "label"], as_index=False)[list(FEATURE_COLUMNS)]
        .mean()
    )
    value_columns = [f"value_{feature}" for feature in FEATURE_COLUMNS]
    value_mean = (
        shap_long.groupby(["sample_index", "ID", "Name", "label"], as_index=False)[value_columns]
        .mean()
        .rename(columns={f"value_{feature}": feature for feature in FEATURE_COLUMNS})
    )
    return (
        shap_mean.sort_values("sample_index").reset_index(drop=True),
        value_mean.sort_values("sample_index").reset_index(drop=True),
    )


def _plot_roc_pr_shap(
    roc_frame: pd.DataFrame,
    pr_frame: pd.DataFrame,
    shap_values: pd.DataFrame,
    feature_values: pd.DataFrame,
    labels: np.ndarray,
    probabilities: np.ndarray,
) -> None:
    import matplotlib as mpl

    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib import colormaps
    from sklearn.metrics import average_precision_score, roc_auc_score

    mpl.rcParams.update(
        {
            "font.family": "Arial",
            "font.sans-serif": ["Arial"],
            "font.size": 10,
            "axes.titlesize": 10,
            "axes.labelsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
        }
    )

    navy = "#173F5F"
    blue = "#2166AC"
    red = "#B2182B"
    gold = "#D98C00"
    gray = "#8A949E"
    light_blue = "#DCEAF7"
    ink = "#20252B"

    fig, axes = plt.subplots(2, 2, figsize=(7.25, 6.65), dpi=160)
    fig.subplots_adjust(left=0.12, right=0.95, bottom=0.10, top=0.94, wspace=0.34, hspace=0.38)

    # Panel A: ROC.
    ax = axes[0, 0]
    ax.plot(roc_frame["fpr"], roc_frame["tpr"], color=blue, lw=1.8, label=f"C_local_phys RF (AUC = {roc_frame.attrs['auc']:.3f})")
    ax.fill_between(roc_frame["fpr"], roc_frame["tpr_low_95"], roc_frame["tpr_high_95"], color=light_blue, alpha=0.65, linewidth=0)
    ax.plot([0, 1], [0, 1], color=red, lw=1.2, ls="--", label="Chance")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="False-positive rate", ylabel="True-positive rate", title="ROC curve")
    ax.legend(loc="lower right", frameon=False, handlelength=2.3)
    ax.text(-0.17, 1.05, "a", transform=ax.transAxes, fontweight="bold", va="bottom", color=ink)

    # Panel B: PR.
    ax = axes[0, 1]
    prevalence = float(np.mean(labels))
    ax.plot(pr_frame["recall"], pr_frame["precision"], color=blue, lw=1.8, label=f"C_local_phys RF (AP = {pr_frame.attrs['average_precision']:.3f})")
    ax.fill_between(pr_frame["recall"], pr_frame["precision_low_95"], pr_frame["precision_high_95"], color=light_blue, alpha=0.65, linewidth=0)
    ax.plot([0, 1], [prevalence, prevalence], color=red, lw=1.2, ls="--", label=f"Prevalence ({prevalence:.2f})")
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Recall", ylabel="Precision", title="Precision-recall curve")
    ax.legend(loc="lower left", frameon=False, handlelength=2.3)
    ax.text(-0.17, 1.05, "b", transform=ax.transAxes, fontweight="bold", va="bottom", color=ink)

    # SHAP aggregation.
    matrix = shap_values[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    order = np.argsort(np.mean(np.abs(matrix), axis=0))[::-1]
    ordered_names = [FEATURE_NAMES[index] for index in order]
    ordered_columns = [FEATURE_COLUMNS[index] for index in order]
    mean_abs = np.mean(np.abs(matrix), axis=0)[order]

    # Panel C: mean absolute SHAP bar.
    ax = axes[1, 0]
    y = np.arange(len(ordered_names))
    ax.barh(y, mean_abs, color=navy, height=0.62)
    ax.set_yticks(y, ordered_names)
    ax.invert_yaxis()
    ax.set_xlabel("mean(|SHAP value|)\n(RF log-odds scale)")
    ax.set_title("SHAP feature importance")
    ax.grid(axis="x", color="#E3E8ED", linewidth=0.7)
    ax.set_axisbelow(True)
    for yi, value in zip(y, mean_abs):
        ax.text(value + max(mean_abs) * 0.025, yi, f"{value:.3f}", va="center", fontsize=9, color=ink)
    ax.text(-0.17, 1.05, "c", transform=ax.transAxes, fontweight="bold", va="bottom", color=ink)

    # Panel D: SHAP beeswarm.
    ax = axes[1, 1]
    rng = np.random.default_rng(SEED)
    cmap = colormaps["coolwarm"]
    full_feature_matrix = feature_values[list(FEATURE_COLUMNS)].to_numpy(dtype=float)
    for row_index, (feature, column) in enumerate(zip(ordered_names, ordered_columns)):
        feature_index = FEATURE_COLUMNS.index(column)
        values = matrix[:, feature_index]
        colors = full_feature_matrix[:, feature_index]
        color_min = float(np.nanmin(colors))
        color_max = float(np.nanmax(colors))
        color_norm = Normalize(vmin=color_min, vmax=color_max if color_max > color_min else color_min + 1.0)
        jitter = rng.uniform(-0.20, 0.20, size=len(values))
        ax.scatter(values, np.full(len(values), row_index) + jitter, c=colors, cmap=cmap, norm=color_norm, s=17, alpha=0.80, linewidths=0)
    ax.axvline(0, color=gray, lw=0.9)
    ax.set_yticks(np.arange(len(ordered_names)), ordered_names)
    ax.invert_yaxis()
    ax.set_xlabel("SHAP value\n(impact on RF log-odds)")
    ax.set_title("SHAP beeswarm")
    ax.grid(axis="x", color="#E3E8ED", linewidth=0.7)
    ax.set_axisbelow(True)
    sm = ScalarMappable(norm=Normalize(vmin=0, vmax=1), cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["low", "high"])
    cbar.set_label("feature value", fontsize=10)
    ax.text(-0.17, 1.05, "d", transform=ax.transAxes, fontweight="bold", va="bottom", color=ink)

    fig.text(0.5, 0.015, "86 non-precipitate training sequences; repeated stratified OOF evaluation; shaded bands show 95% bootstrap intervals.", ha="center", va="bottom", fontsize=9, color=gray)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_DIR / "c_local_phys_model_roc_pr_shap"
    fig.savefig(f"{stem}.svg", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.png", dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    predictions = pd.read_csv(OUTPUT_DIR.parent / "physical_context_cv_predictions.csv")
    aggregated = _aggregate_repeated_predictions(predictions)
    labels = aggregated["label"].to_numpy(dtype=int)
    probabilities = aggregated["mean_probability"].to_numpy(dtype=float)

    roc_frame, pr_frame = _bootstrap_curves(labels, probabilities)
    shap_values, feature_values = _cross_fitted_shap(training)

    roc_frame.to_csv(OUTPUT_DIR / "c_local_phys_roc_curve.csv", index=False)
    pr_frame.to_csv(OUTPUT_DIR / "c_local_phys_pr_curve.csv", index=False)
    shap_values.to_csv(OUTPUT_DIR / "c_local_phys_shap_values.csv", index=False)
    importance = pd.DataFrame(
        {
            "feature": FEATURE_NAMES,
            "mean_abs_shap": [float(np.mean(np.abs(shap_values[column]))) for column in FEATURE_COLUMNS],
        }
    ).sort_values("mean_abs_shap", ascending=False)
    importance.to_csv(OUTPUT_DIR / "c_local_phys_shap_importance.csv", index=False)

    feature_values.to_csv(OUTPUT_DIR / "c_local_phys_shap_feature_values.csv", index=False)
    _plot_roc_pr_shap(roc_frame, pr_frame, shap_values, feature_values, labels, probabilities)
    print("Saved C_local_phys ROC, PR, SHAP figure and source data to", OUTPUT_DIR)
    print(f"ROC-AUC = {roc_frame.attrs['auc']:.4f} (95% CI {roc_frame.attrs['auc_low_95']:.4f}-{roc_frame.attrs['auc_high_95']:.4f})")
    print(f"PR-AUC = {pr_frame.attrs['average_precision']:.4f} (95% CI {pr_frame.attrs['average_precision_low_95']:.4f}-{pr_frame.attrs['average_precision_high_95']:.4f})")


if __name__ == "__main__":
    main()
