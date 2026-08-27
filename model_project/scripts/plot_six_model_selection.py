"""Plot the six-model selection comparison used for the frozen classifier.

The figure compares balanced accuracy and ROC-AUC from family-grouped,
out-of-fold predictions. Small jittered symbols are bootstrap resamples; large
symbols and vertical bars are the observed estimate and 95% bootstrap CI.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"
FIGURE_DIR = OUTPUT_DIR / "six_model_selection_figure"
FIGURE_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_FILE = OUTPUT_DIR / "context_cv_predictions.csv"
COMPARISON_FILE = OUTPUT_DIR / "model_comparison.csv"
SELECTION_FILE = OUTPUT_DIR / "model_selection.json"

SEED = 20260728
N_BOOTSTRAP = 2000
N_DISPLAY = 90

MODEL_ORDER = [
    "physics_rf",
    "physics_grammar_rf",
    "physics_markov_rf",
    "physics_residual_context_rf",
    "sequence_cnn",
    "physics_embedding_rf",
]
MODEL_LABELS = {
    "physics_rf": "Physics RF\n(3-feature baseline)",
    "physics_grammar_rf": "Physics +\nPSS/PWW RF",
    "physics_markov_rf": "Physics +\n$C_{\\mathrm{markov}}$ RF",
    "physics_residual_context_rf": "Physics + residual-\ncontext RF",
    "sequence_cnn": "Sequence-only\nCNN",
    "physics_embedding_rf": "Physics-embedding\nRF",
}
SELECTED_MODEL = "physics_markov_rf"
BASELINE_MODEL = "physics_grammar_rf"

BA_COLOR = "#E56B2F"
AUC_COLOR = "#1672B8"
SELECT_BG = "#EAF3FB"
INK = "#1D2733"
MID = "#68737D"
GRID = "#DDE3E8"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "font.size": 8.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 7.7,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)


def auc_from_ranks(labels: np.ndarray, scores: np.ndarray) -> float:
    """Binary ROC-AUC via the Mann-Whitney rank statistic."""
    n_pos = int(labels.sum())
    n_neg = len(labels) - n_pos
    ranks = rankdata(scores, method="average")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def bootstrap_metrics(labels: np.ndarray, probabilities: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return paired bootstrap arrays with shape (iterations, models)."""
    rng = np.random.default_rng(SEED)
    n_samples, n_models = probabilities.shape
    ba = np.empty((N_BOOTSTRAP, n_models), dtype=float)
    auc = np.empty((N_BOOTSTRAP, n_models), dtype=float)

    written = 0
    while written < N_BOOTSTRAP:
        idx = rng.integers(0, n_samples, n_samples)
        y = labels[idx]
        if np.unique(y).size < 2:
            continue
        p = probabilities[idx]
        pred = p >= 0.5
        pos = y[:, None] == 1
        neg = ~pos
        sensitivity = (pred & pos).sum(axis=0) / pos.sum(axis=0)
        specificity = ((~pred) & neg).sum(axis=0) / neg.sum(axis=0)
        ba[written] = 0.5 * (sensitivity + specificity)
        for col in range(n_models):
            auc[written, col] = auc_from_ranks(y, p[:, col])
        written += 1
    return ba, auc


def prepare_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = pd.read_csv(PREDICTION_FILE)
    grouped = predictions.loc[predictions["cv_scheme"].eq("family_grouped")].copy()
    pivot = (
        grouped.pivot(index="sample_index", columns="model", values="probability")
        .sort_index()
        .loc[:, MODEL_ORDER]
    )
    labels = (
        grouped.drop_duplicates("sample_index")
        .set_index("sample_index")
        .sort_index()
        .loc[pivot.index, "label"]
        .to_numpy(dtype=int)
    )
    ba_boot, auc_boot = bootstrap_metrics(labels, pivot.to_numpy(dtype=float))

    comparison = pd.read_csv(COMPARISON_FILE)
    summary = (
        comparison.loc[
            comparison["cv_scheme"].eq("family_grouped")
            & comparison["model"].isin(MODEL_ORDER)
        ]
        .set_index("model")
        .loc[MODEL_ORDER]
        .reset_index()
    )
    summary["display_label"] = summary["model"].map(MODEL_LABELS).str.replace("\n", " ", regex=False)
    summary["selected"] = summary["model"].eq(SELECTED_MODEL)

    rows: list[dict[str, object]] = []
    for col, model in enumerate(MODEL_ORDER):
        for iteration in range(N_BOOTSTRAP):
            rows.append(
                {
                    "bootstrap_iteration": iteration,
                    "model": model,
                    "metric": "Balanced accuracy",
                    "score": ba_boot[iteration, col],
                }
            )
            rows.append(
                {
                    "bootstrap_iteration": iteration,
                    "model": model,
                    "metric": "ROC-AUC",
                    "score": auc_boot[iteration, col],
                }
            )
    bootstrap = pd.DataFrame(rows)
    summary.to_csv(FIGURE_DIR / "six_model_grouped_cv_summary.csv", index=False)
    bootstrap.to_csv(FIGURE_DIR / "six_model_grouped_cv_bootstrap.csv", index=False)
    return summary, bootstrap


def draw_figure(summary: pd.DataFrame, bootstrap: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(7.20, 4.55))  # approximately 183 x 116 mm
    fig.subplots_adjust(left=0.10, right=0.985, top=0.79, bottom=0.30)

    x = np.arange(len(MODEL_ORDER), dtype=float)
    selected_idx = MODEL_ORDER.index(SELECTED_MODEL)
    ax.axvspan(selected_idx - 0.45, selected_idx + 0.45, color=SELECT_BG, zorder=0)

    rng = np.random.default_rng(SEED + 1)
    metric_specs = [
        ("Balanced accuracy", "balanced_accuracy", "balanced_accuracy_ci_low", "balanced_accuracy_ci_high", -0.13, "o", BA_COLOR),
        ("ROC-AUC", "roc_auc", "roc_auc_ci_low", "roc_auc_ci_high", 0.13, "D", AUC_COLOR),
    ]

    for metric_label, value_col, low_col, high_col, offset, marker, color in metric_specs:
        for i, model in enumerate(MODEL_ORDER):
            distribution = bootstrap.loc[
                bootstrap["model"].eq(model) & bootstrap["metric"].eq(metric_label),
                "score",
            ].to_numpy(dtype=float)
            display_idx = rng.choice(len(distribution), size=N_DISPLAY, replace=False)
            jitter = rng.uniform(-0.075, 0.075, size=N_DISPLAY)
            selected = model == SELECTED_MODEL
            ax.scatter(
                np.full(N_DISPLAY, i + offset) + jitter,
                distribution[display_idx],
                s=12 if selected else 10,
                marker=marker,
                color=color,
                alpha=0.30 if selected else 0.15,
                edgecolor="white",
                linewidth=0.25,
                zorder=2,
            )

            row = summary.loc[summary["model"].eq(model)].iloc[0]
            estimate = float(row[value_col])
            low = float(row[low_col])
            high = float(row[high_col])
            ax.errorbar(
                i + offset,
                estimate,
                yerr=[[estimate - low], [high - estimate]],
                fmt=marker,
                markersize=8.0 if selected else 6.5,
                markerfacecolor=color,
                markeredgecolor="white",
                markeredgewidth=1.0,
                ecolor=color,
                elinewidth=1.5 if selected else 1.1,
                capsize=3.0,
                capthick=1.2,
                zorder=5,
            )

    # Selected-model labels and concise rationale.
    selected = summary.loc[summary["model"].eq(SELECTED_MODEL)].iloc[0]
    baseline = summary.loc[summary["model"].eq(BASELINE_MODEL)].iloc[0]
    ba = float(selected["balanced_accuracy"])
    auc = float(selected["roc_auc"])
    ba_gain = 100 * (ba - float(baseline["balanced_accuracy"]))
    auc_gain = 100 * (auc - float(baseline["roc_auc"]))

    ax.text(
        selected_idx,
        0.975,
        "SELECTED",
        ha="center",
        va="top",
        fontsize=7.4,
        fontweight="bold",
        color=AUC_COLOR,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="white", edgecolor=AUC_COLOR, linewidth=0.8),
        zorder=8,
    )
    ax.annotate(
        f"BA {ba:.3f}",
        xy=(selected_idx - 0.13, ba),
        xytext=(selected_idx - 0.60, ba - 0.065),
        color=BA_COLOR,
        fontsize=7.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=BA_COLOR, lw=0.8),
        zorder=8,
    )
    ax.annotate(
        f"AUC {auc:.3f}",
        xy=(selected_idx + 0.13, auc),
        xytext=(selected_idx + 0.30, auc + 0.052),
        color=AUC_COLOR,
        fontsize=7.6,
        fontweight="bold",
        arrowprops=dict(arrowstyle="-", color=AUC_COLOR, lw=0.8),
        zorder=8,
    )

    ax.axhline(0.5, color=MID, linestyle=(0, (4, 3)), linewidth=0.8, zorder=1)
    ax.text(5.48, 0.508, "Chance", ha="right", va="bottom", color=MID, fontsize=7.2)
    ax.set_xlim(-0.55, len(MODEL_ORDER) - 0.45)
    ax.set_ylim(0.48, 0.99)
    ax.set_yticks(np.arange(0.5, 1.0, 0.1))
    ax.set_ylabel("Family-grouped cross-validation score")
    ax.set_xticks(x, [MODEL_LABELS[m] for m in MODEL_ORDER])
    ax.tick_params(axis="x", length=0, pad=7)
    for i, tick in enumerate(ax.get_xticklabels()):
        if i == selected_idx:
            tick.set_color(AUC_COLOR)
            tick.set_fontweight("bold")
    ax.yaxis.grid(True, color=GRID, linewidth=0.65, alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["left"].set_color(INK)
    ax.spines["bottom"].set_color(INK)

    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BA_COLOR, markeredgecolor="white", markersize=7, label="Balanced accuracy"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=AUC_COLOR, markeredgecolor="white", markersize=6.5, label="ROC-AUC"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.0, 1.015), ncol=2, handletextpad=0.5, columnspacing=1.4)

    fig.text(
        0.10,
        0.955,
        "Family-grouped validation favors the Physics + $C_{\\mathrm{markov}}$ RF",
        ha="left",
        va="top",
        fontsize=11.2,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.10,
        0.905,
        "The selected model leads both pre-specified grouped-CV metrics while limiting sequence-family leakage.",
        ha="left",
        va="top",
        fontsize=8.3,
        color=MID,
    )
    fig.text(
        0.10,
        0.078,
        f"Selection criterion versus Physics + PSS/PWW RF:  Δbalanced accuracy = +{ba_gain:.2f} pp;  "
        f"ΔROC-AUC = +{auc_gain:.2f} pp.",
        ha="left",
        va="bottom",
        fontsize=7.5,
        color=INK,
    )
    fig.text(
        0.10,
        0.036,
        "Small symbols: bootstrap resamples of grouped OOF predictions; large symbols: estimates with 95% bootstrap CIs.\n"
        "Intervals overlap; selection therefore follows the pre-specified rule rather than a claim of statistical superiority.",
        ha="left",
        va="bottom",
        fontsize=6.35,
        linespacing=1.25,
        color=MID,
    )

    stem = FIGURE_DIR / "six_model_family_grouped_selection"
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".png"), dpi=300)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main() -> None:
    required = [PREDICTION_FILE, COMPARISON_FILE, SELECTION_FILE]
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required source files: {missing}")
    summary, bootstrap = prepare_data()
    draw_figure(summary, bootstrap)
    print(f"Saved figure bundle to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
