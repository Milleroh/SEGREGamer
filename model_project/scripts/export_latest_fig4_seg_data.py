"""Export the Seg1–Seg6 data shown in Fig. 4H."""

from __future__ import annotations

import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
import shap
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from .physics import feature_matrix, normalize_sequence


# Nature-style publication defaults: editable vector text and a compact journal scale.
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']
plt.rcParams['svg.fonttype'] = 'none'
plt.rcParams['pdf.fonttype'] = 42
plt.rcParams['font.size'] = 15
plt.rcParams['axes.spines.right'] = False
plt.rcParams['axes.spines.top'] = False
plt.rcParams['axes.linewidth'] = 1.0
plt.rcParams['legend.frameon'] = False


PROJECT_DIR = Path(__file__).resolve().parents[1]
FIG_DIR = PROJECT_DIR / "outputs" / "physics_markov_rf_figures"
MAIN_DIR = FIG_DIR / "main"
SOURCE_DIR = FIG_DIR / "source_data"

SEGMENTS = [
    ("Seg1", "ACGCGCGAACTGAAACTGAACGA", "Yes"),
    ("Seg2", "GAGAACGGAAAGTAGTAGAATAC", "Yes"),
    ("Seg3", "TCGGAATAATCGAACAGAATC", "No"),
    ("Seg4", "GAGAACATGAACAGGAAATAGAAC", "Yes"),
    ("Seg5", "AGAAAGAAGCGAATCTGAAAA", "Yes"),
    ("Seg6", "ACTGAAATGGAATCTGAAGAGAATG", "No"),
]
FEATURES = ("delta_eps", "delta_stack", "stack_mean", "C_markov")
# Match the display order used by PPT Fig. 4F while keeping CSV/model order intact.
PLOT_FEATURES = ("stack_mean", "delta_eps", "C_markov", "delta_stack")
PLOT_LABELS = ("DNA stacking mean", "Δε", "C_markov", "Δstack")
PLOT_INDICES = tuple(FEATURES.index(feature) for feature in PLOT_FEATURES)


def load_markov_bundle() -> dict[str, object]:
    """Load only the frozen RF artifacts needed for the Fig. 4H export."""
    with (PROJECT_DIR / "artifacts" / "model_bundle.pkl").open("rb") as handle:
        return pickle.load(handle)


def predict_with_markov_bundle(
    bundle: dict[str, object], sequences: list[str]
) -> pd.DataFrame:
    """Score Seg1–Seg6 without importing the unrelated CNN runtime."""
    normalized = np.asarray([normalize_sequence(sequence) for sequence in sequences])
    physics = feature_matrix(normalized)
    markov_context = bundle["markov_context_model"].score_many(normalized)
    probability = bundle["markov_model"].predict_proba(
        np.column_stack([physics, markov_context])
    )[:, 1]
    return pd.DataFrame(
        {
            "Sequence": normalized,
            "probability": probability,
            "phase": np.where(probability >= 0.50, "core-shell", "single-phase"),
            "delta_eps": physics[:, 0],
            "delta_stack": physics[:, 1],
            "stack_mean": physics[:, 2],
            "C_markov": markov_context,
        }
    )


def positive_shap(explainer: shap.TreeExplainer, values: np.ndarray) -> np.ndarray:
    explained = explainer(values)
    raw = explained.values if hasattr(explained, "values") else explained
    if isinstance(raw, list):
        raw = raw[1]
    raw = np.asarray(raw)
    if raw.ndim == 3:
        raw = raw[:, :, 1] if raw.shape[1] == values.shape[1] else raw[:, 1, :]
    return np.asarray(raw, dtype=float)


def plot_local_shap(name: str, label: str, expected: float, probability: float, contributions: np.ndarray) -> None:
    cumulative = [expected]
    for value in contributions:
        cumulative.append(cumulative[-1] + value)
    fig, ax = plt.subplots(figsize=(7.0, 4.3))
    y = np.arange(4)
    segments = []
    for index, (start, end, value) in enumerate(zip(cumulative[:-1], cumulative[1:], contributions)):
        color = "#B64342" if end >= start else "#0F4D92"
        ax.barh(index, end - start, left=start, height=0.56, color=color, alpha=0.82)
        ax.annotate("", xy=(end, index), xytext=(start, index), arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.4})
        segments.append((index, start, end, value))
    ax.axvline(expected, color="#767676", linestyle="--", linewidth=1.0, label=f"Baseline {expected:.3f}")
    ax.axvline(probability, color="#272727", linewidth=1.5, label=f"Prediction {probability:.3f}")
    ax.set_yticks(y, PLOT_LABELS, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel("Contribution to P(multiphase)", fontsize=13)
    ax.set_title(f"{name}: Fig. 4H frozen-model SHAP ({label})", fontsize=15, fontweight="bold", pad=6)
    ax.tick_params(axis="both", labelsize=11, width=0.8, length=3)
    legend_locations = {
        "Seg1": "lower right",
        "Seg2": "lower left",
        "Seg3": "lower right",
        "Seg4": "lower left",
        "Seg5": "lower left",
        "Seg6": "lower right",
    }
    ax.legend(loc=legend_locations[name], fontsize=10, handlelength=2.0, borderaxespad=0.6)
    ax.grid(axis="x", color="#D8D8D8", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0.05)
    xmin, xmax = ax.get_xlim()
    for index, start, end, value in segments:
        if abs(end - start) > 0.07:
            ax.text((start + end) / 2, index, f"{value:+.3f}", ha="center", va="center", fontsize=12, color="white")
            continue
        edge = max(start, end)
        near_right = edge > xmax - 0.10 * (xmax - xmin)
        ax.annotate(
            f"{value:+.3f}",
            xy=(edge, index),
            xytext=(-5 if near_right else 5, 0),
            textcoords="offset points",
            ha="right" if near_right else "left",
            va="center",
            fontsize=12,
            color="#272727",
        )
    fig.tight_layout()
    output_base = MAIN_DIR / f"14_local_shap_fig4H_{name.lower()}"
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_workflow() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 4.4))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (0.05, 0.22, 0.27, 0.56, "Feature encoding", [r"$\Delta\varepsilon$", r"$\Delta$stack", "stack_mean", r"$C_{markov}$"], "#E8F1F8"),
        (0.38, 0.22, 0.24, 0.56, "Frozen random forest", ["300 trees", "max depth = 5", "balanced classes"], "#F6EBDD"),
        (0.70, 0.22, 0.25, 0.56, "Prediction", ["P(multiphase)", "threshold = 0.50", "Seg1–Seg6 scored after freezing"], "#E8F4EA"),
    ]
    for x, y, w, h, title, lines, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.015,rounding_size=0.02", facecolor=color, edgecolor="#7892A8", linewidth=1.5))
        ax.text(x + w / 2, y + h - 0.10, title, ha="center", va="center", fontsize=15, fontweight="bold", color="#243447")
        line_y = y + h - 0.22
        for line in lines:
            ax.text(x + w / 2, line_y, line, ha="center", va="center", fontsize=12, color="#243447")
            line_y -= 0.095
    for start, end in [((0.33, 0.50), (0.38, 0.50)), ((0.62, 0.50), (0.70, 0.50))]:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=18, linewidth=1.8, color="#6E879B"))
    ax.text(0.50, 0.10, "Family-grouped out-of-fold validation; C_markov fitted inside each training fold", ha="center", va="center", fontsize=11, color="#64748B")
    fig.tight_layout()
    output_base = MAIN_DIR / "01_latest_model_workflow"
    fig.savefig(output_base.with_suffix(".svg"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".tiff"), dpi=600, bbox_inches="tight")
    fig.savefig(output_base.with_suffix(".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    MAIN_DIR.mkdir(parents=True, exist_ok=True)
    plot_workflow()
    names = [row[0] for row in SEGMENTS]
    sequences = [row[1] for row in SEGMENTS]
    labels = [row[2] for row in SEGMENTS]
    bundle = load_markov_bundle()
    predictions = predict_with_markov_bundle(bundle, sequences)
    predictions.insert(0, "Name", names)
    predictions.insert(3, "Label", labels)
    predictions.insert(4, "target", [1 if label == "Yes" else 0 for label in labels])
    predictions.insert(0, "ID", [104, 105, 106, 107, 108, 109])
    predictions["correct"] = (predictions["phase"] == np.where(predictions["target"] == 1, "core-shell", "single-phase"))
    predictions.to_csv(SOURCE_DIR / "09_seg1_seg6_fig4H_predictions.csv", index=False)

    model = bundle["markov_model"]
    feature_values = np.column_stack([
        predictions["delta_eps"].to_numpy(float),
        predictions["delta_stack"].to_numpy(float),
        predictions["stack_mean"].to_numpy(float),
        predictions["C_markov"].to_numpy(float),
    ])
    explainer = shap.TreeExplainer(model)
    shap_values = positive_shap(explainer, feature_values)
    expected = explainer.expected_value
    if np.ndim(expected):
        expected = np.asarray(expected).ravel()[-1]
    shap_rows = []
    for index, (name, label) in enumerate(zip(names, labels)):
        row = {
            "Name": name,
            "Label": label,
            "expected_value": float(expected),
            "probability": float(model.predict_proba(feature_values[index:index + 1])[:, 1][0]),
        }
        for feature_index, feature in enumerate(FEATURES):
            row[feature] = float(feature_values[index, feature_index])
            row[f"shap_{feature}"] = float(shap_values[index, feature_index])
        row["shap_reconstruction"] = float(expected + shap_values[index].sum())
        shap_rows.append(row)
        plot_local_shap(
            name,
            label,
            float(expected),
            row["probability"],
            shap_values[index, list(PLOT_INDICES)],
        )
    pd.DataFrame(shap_rows).to_csv(SOURCE_DIR / "11_seg1_seg6_fig4H_shap.csv", index=False)


if __name__ == "__main__":
    main()
