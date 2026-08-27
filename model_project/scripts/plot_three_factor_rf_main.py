"""Export four standalone validation figures for the three-factor physics RF.

ROC, precision-recall, and confusion-matrix panels use the existing aggregated
family-grouped OOF predictions. SHAP values are computed fold by fold on held-
out sequence families and averaged once per sequence across five repeats.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_training_data, sequence_family_groups
from .physics import PHYSICS_NAMES, feature_matrix


SEED = 20260715
N_BOOTSTRAP = 1200
FEATURE_LABELS = {
    "delta_eps": r"$\Delta\epsilon$",
    "delta_stack": r"$\Delta$stack",
    "stack_mean": "Stacking mean",
}
BLUE = "#2F6B9A"
RED = "#C44E52"
INK = "#1F2933"
MID = "#66737F"
GRID = "#DDE3E8"
PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs" / "three_factor_rf_main_figures"
SOURCE_DIR = OUTPUT_DIR / "source_data"


mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 9,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    base = OUTPUT_DIR / stem
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.05)
    fig.savefig(base.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(
        base.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.05,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def clean_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def load_oof_table(training: pd.DataFrame) -> pd.DataFrame:
    path = PROJECT_DIR / "outputs" / "context_cv_predictions.csv"
    table = pd.read_csv(path)
    table = table.loc[
        (table["cv_scheme"] == "family_grouped")
        & (table["model"] == "physics_rf")
    ].copy()
    table = table.sort_values("sample_index").reset_index(drop=True)
    if len(table) != 86 or table["sample_index"].nunique() != 86:
        raise ValueError("Expected 86 aggregated family-grouped physics-RF predictions")
    expected_labels = training["target"].to_numpy(dtype=int)
    if not np.array_equal(table["label"].to_numpy(dtype=int), expected_labels):
        raise ValueError("OOF labels are not aligned with the canonical training table")
    table["family_group"] = sequence_family_groups(
        training["Sequence"].to_numpy()
    )
    return table


def cluster_bootstrap_indices(
    groups: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    unique_groups = np.unique(groups)
    sampled = rng.choice(unique_groups, size=len(unique_groups), replace=True)
    return np.concatenate(
        [np.flatnonzero(groups == group) for group in sampled]
    )


def bootstrap_curves(table: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = table["label"].to_numpy(dtype=int)
    probabilities = table["probability"].to_numpy(dtype=float)
    groups = table["family_group"].to_numpy(dtype=int)
    roc_grid = np.linspace(0, 1, 201)
    pr_grid = np.linspace(0, 1, 201)
    roc_boot: list[np.ndarray] = []
    pr_boot: list[np.ndarray] = []
    auc_boot: list[float] = []
    ap_boot: list[float] = []
    rng = np.random.default_rng(SEED)

    for _ in range(N_BOOTSTRAP):
        indices = cluster_bootstrap_indices(groups, rng)
        sampled_labels = labels[indices]
        if len(np.unique(sampled_labels)) < 2:
            continue
        sampled_probabilities = probabilities[indices]
        fpr, tpr, _ = roc_curve(sampled_labels, sampled_probabilities)
        precision, recall, _ = precision_recall_curve(
            sampled_labels, sampled_probabilities
        )
        order = np.argsort(recall)
        roc_boot.append(np.interp(roc_grid, fpr, tpr))
        pr_boot.append(np.interp(pr_grid, recall[order], precision[order]))
        auc_boot.append(roc_auc_score(sampled_labels, sampled_probabilities))
        ap_boot.append(
            average_precision_score(sampled_labels, sampled_probabilities)
        )

    fpr, tpr, _ = roc_curve(labels, probabilities)
    precision, recall, _ = precision_recall_curve(labels, probabilities)
    order = np.argsort(recall)
    roc_values = np.asarray(roc_boot)
    pr_values = np.asarray(pr_boot)
    roc_frame = pd.DataFrame(
        {
            "false_positive_rate": roc_grid,
            "true_positive_rate": np.interp(roc_grid, fpr, tpr),
            "ci_low": np.quantile(roc_values, 0.025, axis=0),
            "ci_high": np.quantile(roc_values, 0.975, axis=0),
        }
    )
    pr_frame = pd.DataFrame(
        {
            "recall": pr_grid,
            "precision": np.interp(pr_grid, recall[order], precision[order]),
            "ci_low": np.quantile(pr_values, 0.025, axis=0),
            "ci_high": np.quantile(pr_values, 0.975, axis=0),
        }
    )
    summary = pd.DataFrame(
        [
            {
                "metric": "ROC-AUC",
                "estimate": roc_auc_score(labels, probabilities),
                "ci_low": np.quantile(auc_boot, 0.025),
                "ci_high": np.quantile(auc_boot, 0.975),
            },
            {
                "metric": "PR-AUC",
                "estimate": average_precision_score(labels, probabilities),
                "ci_low": np.quantile(ap_boot, 0.025),
                "ci_high": np.quantile(ap_boot, 0.975),
            },
        ]
    )
    return pd.concat(
        [
            roc_frame.assign(curve="ROC"),
            pr_frame.assign(curve="PR"),
        ],
        ignore_index=True,
    ), summary


def plot_roc(curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    data = curves.loc[curves["curve"] == "ROC"]
    metric = summary.loc[summary["metric"] == "ROC-AUC"].iloc[0]
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.fill_between(
        data["false_positive_rate"],
        data["ci_low"],
        data["ci_high"],
        color=BLUE,
        alpha=0.16,
        linewidth=0,
    )
    ax.plot(
        data["false_positive_rate"],
        data["true_positive_rate"],
        color=BLUE,
        linewidth=2.2,
        label=(
            f"Three-factor RF\nROC-AUC {metric.estimate:.3f} "
            f"({metric.ci_low:.3f}-{metric.ci_high:.3f})"
        ),
    )
    ax.plot([0, 1], [0, 1], linestyle="--", color="#A7B0B8", linewidth=1)
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title="Family-grouped OOF ROC",
    )
    ax.legend(loc="lower right")
    clean_axis(ax)
    save_figure(fig, "01_three_factor_rf_roc")


def plot_pr(
    curves: pd.DataFrame, summary: pd.DataFrame, table: pd.DataFrame
) -> None:
    data = curves.loc[curves["curve"] == "PR"]
    metric = summary.loc[summary["metric"] == "PR-AUC"].iloc[0]
    prevalence = float(table["label"].mean())
    fig, ax = plt.subplots(figsize=(5.4, 4.8))
    ax.fill_between(
        data["recall"],
        data["ci_low"],
        data["ci_high"],
        color=BLUE,
        alpha=0.16,
        linewidth=0,
    )
    ax.plot(
        data["recall"],
        data["precision"],
        color=BLUE,
        linewidth=2.2,
        label=(
            f"Three-factor RF\nPR-AUC {metric.estimate:.3f} "
            f"({metric.ci_low:.3f}-{metric.ci_high:.3f})"
        ),
    )
    ax.axhline(
        prevalence,
        linestyle="--",
        color="#A7B0B8",
        linewidth=1,
        label=f"Prevalence {prevalence:.3f}",
    )
    ax.set(
        xlim=(0, 1),
        ylim=(0, 1),
        xlabel="Recall",
        ylabel="Precision",
        title="Family-grouped OOF precision-recall",
    )
    ax.legend(loc="lower left")
    clean_axis(ax)
    save_figure(fig, "02_three_factor_rf_pr")


def plot_confusion(table: pd.DataFrame) -> pd.DataFrame:
    labels = table["label"].to_numpy(dtype=int)
    predicted = (table["probability"].to_numpy(dtype=float) >= 0.5).astype(int)
    matrix = confusion_matrix(labels, predicted, labels=[0, 1])
    correct = int(np.trace(matrix))
    cmap = LinearSegmentedColormap.from_list(
        "three_factor_cm", ["#F7FAFC", "#9DBCD3", BLUE]
    )
    fig, ax = plt.subplots(figsize=(5.0, 4.5))
    ax.imshow(matrix, cmap=cmap, vmin=0, vmax=matrix.max())
    for row in range(2):
        for column in range(2):
            percent = matrix[row, column] / matrix[row].sum() * 100
            ax.text(
                column,
                row,
                f"{matrix[row, column]}\n{percent:.1f}%",
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() * 0.55 else INK,
            )
        ax.set_xticks([0, 1], ["Single-phase", "Multiphase"])
        ax.set_yticks([0, 1], ["Single-phase", "Multiphase"])
    ax.set_xlabel("Predicted phase")
    ax.set_ylabel("Observed phase")
    ax.set_title(
        f"Family-grouped OOF confusion matrix\n"
        f"Threshold = 0.5; accuracy = {correct}/86 ({correct / 86:.1%})"
    )
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save_figure(fig, "03_three_factor_rf_confusion_matrix")
    return pd.DataFrame(
        matrix,
        index=["Observed single-phase", "Observed core-shell"],
        columns=["Predicted single-phase", "Predicted core-shell"],
    )


def positive_class_shap(explainer, values: np.ndarray) -> np.ndarray:
    explained = explainer(values)
    raw = explained.values if hasattr(explained, "values") else explained
    if isinstance(raw, list):
        raw = raw[1]
    raw = np.asarray(raw)
    if raw.ndim == 3:
        raw = raw[:, :, 1] if raw.shape[1] == values.shape[1] else raw[:, 1, :]
    return np.asarray(raw, dtype=float)


def cross_fitted_shap(
    training: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap

    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    features = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    rows: list[dict[str, object]] = []
    for repeat in range(5):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        for fold, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            model = make_rf().fit(features[train], labels[train])
            probabilities = model.predict_proba(features[validation])[:, 1]
            explainer = shap.TreeExplainer(model)
            shap_values = positive_class_shap(explainer, features[validation])
            for local_index, sample_index in enumerate(validation):
                row: dict[str, object] = {
                    "repeat": repeat,
                    "fold": fold,
                    "sample_index": int(sample_index),
                    "ID": training.iloc[sample_index]["ID"],
                    "Name": training.iloc[sample_index]["Name"],
                    "label": int(labels[sample_index]),
                    "probability": float(probabilities[local_index]),
                }
                for feature_index, feature in enumerate(PHYSICS_NAMES):
                    row[f"shap_{feature}"] = float(
                        shap_values[local_index, feature_index]
                    )
                    row[f"value_{feature}"] = float(
                        features[sample_index, feature_index]
                    )
                rows.append(row)
    long = pd.DataFrame(rows)
    columns = (
        [f"shap_{feature}" for feature in PHYSICS_NAMES]
        + [f"value_{feature}" for feature in PHYSICS_NAMES]
        + ["probability"]
    )
    aggregated = (
        long.groupby(["sample_index", "ID", "Name", "label"], as_index=False)[
            columns
        ]
        .mean()
        .sort_values("sample_index")
        .reset_index(drop=True)
    )
    return long, aggregated


def plot_shap_beeswarm(aggregated: pd.DataFrame) -> None:
    mean_abs = {
        feature: float(np.mean(np.abs(aggregated[f"shap_{feature}"])))
        for feature in PHYSICS_NAMES
    }
    ordered = sorted(PHYSICS_NAMES, key=mean_abs.get, reverse=True)
    fig, ax = plt.subplots(figsize=(6.2, 4.5))
    cmap = mpl.colormaps["coolwarm"]
    rng = np.random.default_rng(SEED + 1)
    for row_index, feature in enumerate(ordered):
        shap_values = aggregated[f"shap_{feature}"].to_numpy(dtype=float)
        feature_values = aggregated[f"value_{feature}"].to_numpy(dtype=float)
        ranks = pd.Series(feature_values).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.20, 0.20, len(shap_values))
        ax.scatter(
            shap_values,
            row_index + jitter,
            c=ranks,
            cmap=cmap,
            vmin=0,
            vmax=1,
            s=29,
            alpha=0.84,
            linewidth=0,
        )
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(
        np.arange(len(ordered)), [FEATURE_LABELS[feature] for feature in ordered]
    )
    ax.invert_yaxis()
    ax.set_xlabel(r"SHAP value (impact on $P$(multiphase))")
    ax.set_title("Cross-fitted SHAP distribution")
    clean_axis(ax, "x")
    colorbar = fig.colorbar(
        mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        ax=ax,
        fraction=0.05,
        pad=0.03,
    )
    colorbar.set_ticks([0, 1])
    colorbar.set_ticklabels(["Low", "High"])
    colorbar.set_label("Feature value")
    save_figure(fig, "04_three_factor_rf_shap_beeswarm")


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    table = load_oof_table(training)
    curves, summary = bootstrap_curves(table)
    curves.to_csv(SOURCE_DIR / "roc_pr_curves.csv", index=False)
    summary.to_csv(SOURCE_DIR / "roc_pr_summary.csv", index=False)
    table.to_csv(SOURCE_DIR / "three_factor_rf_grouped_oof.csv", index=False)
    plot_roc(curves, summary)
    plot_pr(curves, summary, table)
    matrix = plot_confusion(table)
    matrix.to_csv(SOURCE_DIR / "confusion_matrix.csv")

    shap_long, shap_aggregated = cross_fitted_shap(training)
    shap_long.to_csv(SOURCE_DIR / "cross_fitted_shap_long.csv", index=False)
    shap_aggregated.to_csv(
        SOURCE_DIR / "cross_fitted_shap_aggregated.csv", index=False
    )
    expected_probability = table["probability"].to_numpy(dtype=float)
    observed_probability = shap_aggregated["probability"].to_numpy(dtype=float)
    if not np.allclose(expected_probability, observed_probability, atol=1e-12):
        difference = float(np.max(np.abs(expected_probability - observed_probability)))
        raise RuntimeError(f"SHAP OOF predictions differ from saved OOF data: {difference}")
    plot_shap_beeswarm(shap_aggregated)

    print(summary.to_string(index=False))
    print(matrix.to_string())
    print(f"Saved figures to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
