"""Plot the selected model's aggregated OOF ROC with bootstrap confidence bands."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from .pipeline import OUTPUT_DIR


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictions = pd.read_csv(OUTPUT_DIR / "context_cv_predictions.csv")
    selected = predictions.loc[
        (predictions["cv_scheme"] == "repeated_stratified")
        & (predictions["model"] == "physics_grammar_rf")
    ]
    labels = selected["label"].to_numpy(dtype=int)
    probabilities = selected["probability"].to_numpy(dtype=float)
    grid = np.linspace(0.0, 1.0, 201)
    fpr, tpr, thresholds = roc_curve(labels, probabilities)
    point_auc = auc(fpr, tpr)

    rng = np.random.default_rng(42)
    curves = []
    for _ in range(2000):
        indices = rng.integers(0, len(labels), len(labels))
        if len(np.unique(labels[indices])) < 2:
            continue
        boot_fpr, boot_tpr, _ = roc_curve(labels[indices], probabilities[indices])
        curves.append(np.interp(grid, boot_fpr, boot_tpr))
    curve_matrix = np.vstack(curves)
    lower = np.percentile(curve_matrix, 2.5, axis=0)
    upper = np.percentile(curve_matrix, 97.5, axis=0)
    mean = np.interp(grid, fpr, tpr)

    roc_data = pd.DataFrame(
        {
            "false_positive_rate": grid,
            "true_positive_rate": mean,
            "ci_low": lower,
            "ci_high": upper,
        }
    )
    roc_data.to_csv(OUTPUT_DIR.parent / "viz" / "roc_curve.csv", index=False)

    figure, axis = plt.subplots(figsize=(8, 7))
    axis.plot(grid, mean, color="#2166AC", linewidth=2.5, label=f"RF (AUC={point_auc:.3f})")
    axis.fill_between(grid, lower, upper, color="#2166AC", alpha=0.20, label="95% bootstrap CI")
    axis.plot([0, 1], [0, 1], color="#B2182B", linestyle="--", linewidth=1.5, label="Random")
    axis.set(
        xlim=(-0.02, 1.02),
        ylim=(-0.02, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Core-shell vs Single-phase ROC",
    )
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.legend(loc="lower right")
    figure.tight_layout()
    path = OUTPUT_DIR.parent / "viz" / "roc_curve.png"
    figure.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
