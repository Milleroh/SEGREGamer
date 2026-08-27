"""Generate the complete publication figure set for Physics + C_markov RF.

All quantitative validation panels use family-grouped out-of-fold predictions.
The frozen full-data model is used only for model-response (ALE) and Seg1-Seg6
interpretation panels. Every figure is exported separately with editable Arial
10 pt text to SVG/PDF plus PNG and LZW-compressed 600-dpi TIFF.
"""

from __future__ import annotations

import json
import math
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedGroupKFold

from .data import load_seg_data, load_training_data, sequence_family_groups
from .markov import fit_second_order_markov
from .physics import feature_matrix


SEED = 20260714
N_BOOTSTRAP = 1200
N_TRIMER_BOOTSTRAP = 600
N_PERMUTATIONS = 80
FEATURE_COLUMNS = ("delta_eps", "delta_stack", "stack_mean", "C_markov")
FEATURE_LABELS = (
    r"$\Delta\epsilon$",
    r"$\Delta$stack",
    "DNA stacking mean",
    r"$C_{\mathrm{markov}}$",
)
MODEL_LABELS = {
    "physics_rf": "Physics RF",
    "physics_markov_rf": r"Physics + $C_{\mathrm{markov}}$ RF",
}
MODEL_COLORS = {
    "physics_rf": "#7E8A97",
    "physics_markov_rf": "#2F6B9A",
}
NEG = "#4C78A8"
POS = "#D55E5E"
ACCENT = "#D69E2E"
TEAL = "#2A9D8F"
INK = "#1F2933"
MID = "#65727E"
LIGHT = "#E8EDF2"
GRID = "#DDE3E8"
GREEN = "#2F855A"
PURPLE = "#8064A2"

MODEL_OUTPUT_DIR = Path(__file__).resolve().parents[1] / "outputs"
BASE_DIR = MODEL_OUTPUT_DIR / "physics_markov_rf_figures"
MAIN_DIR = BASE_DIR / "main"
SUPP_DIR = BASE_DIR / "supplementary"
DATA_DIR = BASE_DIR / "source_data"
PREVIEW_DIR = BASE_DIR / "previews"
for directory in (MAIN_DIR, SUPP_DIR, DATA_DIR, PREVIEW_DIR):
    directory.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Arial Unicode MS", "Helvetica", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 10,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "figure.titlesize": 10,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "figure.facecolor": "white",
    }
)

FIGURE_RECORDS: list[dict[str, object]] = []


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def _inner_splits(
    labels: np.ndarray,
    seed: int,
    groups: np.ndarray | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    if groups is None:
        groups = np.arange(len(labels))
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def _outer_splits(
    labels: np.ndarray,
    repeats: int,
    groups: np.ndarray,
):
    for repeat in range(repeats):
        splitter = StratifiedGroupKFold(
            n_splits=5, shuffle=True, random_state=42 + repeat
        )
        for fold, (train, validation) in enumerate(
            splitter.split(np.zeros(len(labels)), labels, groups)
        ):
            yield repeat, fold, train, validation


def _crossfit_markov(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray | None,
    alpha: float = 1.0,
):
    oof = np.zeros(len(labels), dtype=float)
    external_scores = []
    models = []
    for train, validation in splits:
        model = fit_second_order_markov(sequences[train], labels[train], alpha=alpha)
        oof[validation] = model.score_many(sequences[validation])
        if external_sequences is not None:
            external_scores.append(model.score_many(external_sequences))
        models.append(model)
    external = np.mean(external_scores, axis=0) if external_scores else None
    return oof, external, models


def _clean_axis(ax: plt.Axes, grid_axis: str | None = None) -> None:
    ax.tick_params(colors=INK)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.7, zorder=0)
        ax.set_axisbelow(True)


def save_figure(
    fig: plt.Figure,
    out_dir: Path,
    stem: str,
    role: str,
    source_data: Iterable[str] = (),
    conclusion: str = "",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / stem
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.04)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        path.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)
    FIGURE_RECORDS.append(
        {
            "figure": stem,
            "role": role,
            "directory": out_dir.name,
            "source_data": ";".join(source_data),
            "conclusion": conclusion,
            "formats": "svg;pdf;png;tiff",
            "font": "Arial 10 pt",
        }
    )


def save_source(frame: pd.DataFrame, name: str) -> Path:
    path = DATA_DIR / name
    frame.to_csv(path, index=False)
    return path


def metric_values(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    pred = (p >= 0.5).astype(int)
    result = {
        "Accuracy": accuracy_score(y, pred),
        "Balanced accuracy": balanced_accuracy_score(y, pred),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC-AUC": roc_auc_score(y, p) if len(np.unique(y)) == 2 else np.nan,
        "PR-AUC": average_precision_score(y, p),
        "Brier score": brier_score_loss(y, p),
    }
    return {key: float(value) for key, value in result.items()}


def get_grouped_predictions(training: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    aggregate = pd.read_csv(MODEL_OUTPUT_DIR / "context_cv_predictions.csv")
    long = pd.read_csv(MODEL_OUTPUT_DIR / "context_cv_predictions_long.csv")
    aggregate = aggregate.loc[
        (aggregate["cv_scheme"] == "family_grouped")
        & aggregate["model"].isin(MODEL_LABELS)
    ].copy()
    long = long.loc[
        (long["cv_scheme"] == "family_grouped")
        & long["model"].isin(MODEL_LABELS)
    ].copy()
    groups = sequence_family_groups(training["Sequence"].to_numpy())
    group_map = pd.DataFrame({"sample_index": np.arange(len(groups)), "family_group": groups})
    aggregate = aggregate.merge(group_map, on="sample_index", how="left")
    long = long.merge(group_map, on="sample_index", how="left")
    return aggregate, long, groups


def aligned_model_table(aggregate: pd.DataFrame) -> pd.DataFrame:
    meta = aggregate.drop_duplicates("sample_index")[[
        "sample_index", "ID", "Name", "Sequence", "label", "family_group"
    ]]
    prob = aggregate.pivot(index="sample_index", columns="model", values="probability")
    sd = aggregate.pivot(index="sample_index", columns="model", values="probability_sd")
    cmark = (
        aggregate.loc[aggregate["model"] == "physics_markov_rf"]
        .set_index("sample_index")["C_markov"]
        .rename("C_markov")
    )
    out = meta.set_index("sample_index").join(prob).join(cmark).reset_index()
    out["physics_markov_rf_sd"] = out["sample_index"].map(sd["physics_markov_rf"])
    return out.sort_values("sample_index").reset_index(drop=True)


def cluster_bootstrap_indices(groups: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    unique = np.unique(groups)
    sampled = rng.choice(unique, size=len(unique), replace=True)
    return np.concatenate([np.flatnonzero(groups == group) for group in sampled])


def bootstrap_model_curves(
    table: pd.DataFrame,
    groups: np.ndarray,
    iterations: int = N_BOOTSTRAP,
) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    rng = np.random.default_rng(SEED)
    roc_grid = np.linspace(0, 1, 201)
    pr_grid = np.linspace(0, 1, 201)
    curve_store: dict[str, dict[str, list[np.ndarray]]] = {
        model: {"roc": [], "pr": [], "auc": [], "ap": []} for model in MODEL_LABELS
    }
    for _ in range(iterations):
        idx = cluster_bootstrap_indices(groups, rng)
        y = table.loc[idx, "label"].to_numpy(dtype=int)
        if len(np.unique(y)) < 2:
            continue
        for model in MODEL_LABELS:
            p = table.loc[idx, model].to_numpy(dtype=float)
            fpr, tpr, _ = roc_curve(y, p)
            precision, recall, _ = precision_recall_curve(y, p)
            order = np.argsort(recall)
            curve_store[model]["roc"].append(np.interp(roc_grid, fpr, tpr))
            curve_store[model]["pr"].append(
                np.interp(pr_grid, recall[order], precision[order])
            )
            curve_store[model]["auc"].append(roc_auc_score(y, p))
            curve_store[model]["ap"].append(average_precision_score(y, p))

    curves: dict[str, pd.DataFrame] = {}
    summary_rows = []
    y = table["label"].to_numpy(dtype=int)
    for model in MODEL_LABELS:
        p = table[model].to_numpy(dtype=float)
        fpr, tpr, _ = roc_curve(y, p)
        precision, recall, _ = precision_recall_curve(y, p)
        recall_order = np.argsort(recall)
        roc_boot = np.asarray(curve_store[model]["roc"])
        pr_boot = np.asarray(curve_store[model]["pr"])
        roc_frame = pd.DataFrame(
            {
                "model": model,
                "x": roc_grid,
                "estimate": np.interp(roc_grid, fpr, tpr),
                "low": np.quantile(roc_boot, 0.025, axis=0),
                "high": np.quantile(roc_boot, 0.975, axis=0),
                "curve": "ROC",
            }
        )
        pr_frame = pd.DataFrame(
            {
                "model": model,
                "x": pr_grid,
                "estimate": np.interp(pr_grid, recall[recall_order], precision[recall_order]),
                "low": np.quantile(pr_boot, 0.025, axis=0),
                "high": np.quantile(pr_boot, 0.975, axis=0),
                "curve": "PR",
            }
        )
        curves[model] = pd.concat([roc_frame, pr_frame], ignore_index=True)
        summary_rows.extend(
            [
                {
                    "model": model,
                    "metric": "ROC-AUC",
                    "estimate": roc_auc_score(y, p),
                    "low": np.quantile(curve_store[model]["auc"], 0.025),
                    "high": np.quantile(curve_store[model]["auc"], 0.975),
                },
                {
                    "model": model,
                    "metric": "PR-AUC",
                    "estimate": average_precision_score(y, p),
                    "low": np.quantile(curve_store[model]["ap"], 0.025),
                    "high": np.quantile(curve_store[model]["ap"], 0.975),
                },
            ]
        )
    return curves, pd.DataFrame(summary_rows)


def bootstrap_metric_deltas(
    table: pd.DataFrame,
    groups: np.ndarray,
    iterations: int = N_BOOTSTRAP,
) -> pd.DataFrame:
    rng = np.random.default_rng(SEED + 1)
    y = table["label"].to_numpy(dtype=int)
    base = table["physics_rf"].to_numpy(dtype=float)
    markov = table["physics_markov_rf"].to_numpy(dtype=float)
    original_base = metric_values(y, base)
    original_markov = metric_values(y, markov)
    keys = list(original_base)
    values = {key: [] for key in keys}
    for _ in range(iterations):
        idx = cluster_bootstrap_indices(groups, rng)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        mb = metric_values(yy, base[idx])
        mm = metric_values(yy, markov[idx])
        for key in keys:
            if key == "Brier score":
                values[key].append(mb[key] - mm[key])  # positive is improvement
            else:
                values[key].append(mm[key] - mb[key])
    rows = []
    for key in keys:
        point = (
            original_base[key] - original_markov[key]
            if key == "Brier score"
            else original_markov[key] - original_base[key]
        )
        rows.append(
            {
                "metric": key,
                "markov_improvement": point,
                "ci_low": np.quantile(values[key], 0.025),
                "ci_high": np.quantile(values[key], 0.975),
                "physics_rf": original_base[key],
                "physics_markov_rf": original_markov[key],
                "definition": "Physics RF minus Markov RF" if key == "Brier score" else "Markov RF minus Physics RF",
            }
        )
    return pd.DataFrame(rows)


@dataclass
class FoldCache:
    repeat: int
    fold: int
    train_index: np.ndarray
    validation_index: np.ndarray
    train_x: np.ndarray
    validation_x: np.ndarray
    train_y: np.ndarray
    validation_y: np.ndarray
    model: RandomForestClassifier
    probability: np.ndarray


def build_fold_cache(training: pd.DataFrame) -> list[FoldCache]:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    caches: list[FoldCache] = []
    for repeat, fold, train, validation in _outer_splits(labels, repeats=5, groups=groups):
        inner = _inner_splits(
            labels[train],
            seed=10_000 + repeat * 100 + fold,
            groups=groups[train],
        )
        markov_oof, validation_markov, _ = _crossfit_markov(
            sequences[train], labels[train], inner, sequences[validation]
        )
        train_x = np.column_stack([physics[train], markov_oof])
        validation_x = np.column_stack([physics[validation], validation_markov])
        model = make_rf()
        model.fit(train_x, labels[train])
        probability = model.predict_proba(validation_x)[:, 1]
        caches.append(
            FoldCache(
                repeat=repeat,
                fold=fold,
                train_index=train,
                validation_index=validation,
                train_x=train_x,
                validation_x=validation_x,
                train_y=labels[train],
                validation_y=labels[validation],
                model=model,
                probability=probability,
            )
        )
    return caches


def positive_shap(explainer, x: np.ndarray) -> np.ndarray:
    explained = explainer(x)
    raw = explained.values if hasattr(explained, "values") else explained
    if isinstance(raw, list):
        raw = raw[1]
    raw = np.asarray(raw)
    if raw.ndim == 3:
        if raw.shape[1] == x.shape[1]:
            raw = raw[:, :, 1]
        else:
            raw = raw[:, 1, :]
    return np.asarray(raw, dtype=float)


def cross_fitted_explanations(
    training: pd.DataFrame,
    caches: list[FoldCache],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    import shap

    rng = np.random.default_rng(SEED + 2)
    permutation_rows = []
    shap_rows = []
    for cache in caches:
        baseline = balanced_accuracy_score(
            cache.validation_y, (cache.probability >= 0.5).astype(int)
        )
        for feature_index, feature in enumerate(FEATURE_COLUMNS):
            drops = []
            for _ in range(N_PERMUTATIONS):
                permuted = cache.validation_x.copy()
                permuted[:, feature_index] = rng.permutation(permuted[:, feature_index])
                probability = cache.model.predict_proba(permuted)[:, 1]
                score = balanced_accuracy_score(
                    cache.validation_y, (probability >= 0.5).astype(int)
                )
                drops.append(baseline - score)
            permutation_rows.append(
                {
                    "repeat": cache.repeat,
                    "fold": cache.fold,
                    "feature": feature,
                    "balanced_accuracy_drop": np.mean(drops),
                    "permutation_sd": np.std(drops, ddof=1),
                }
            )

        explainer = shap.TreeExplainer(cache.model)
        values = positive_shap(explainer, cache.validation_x)
        expected = explainer.expected_value
        if np.ndim(expected):
            expected = np.asarray(expected).ravel()[-1]
        for local_index, sample_index in enumerate(cache.validation_index):
            row = {
                "repeat": cache.repeat,
                "fold": cache.fold,
                "sample_index": int(sample_index),
                "ID": training.iloc[sample_index]["ID"],
                "Name": training.iloc[sample_index]["Name"],
                "label": int(cache.validation_y[local_index]),
                "expected_value": float(expected),
                "probability": float(cache.probability[local_index]),
            }
            for j, feature in enumerate(FEATURE_COLUMNS):
                row[f"shap_{feature}"] = float(values[local_index, j])
                row[f"value_{feature}"] = float(cache.validation_x[local_index, j])
            row["shap_reconstruction"] = float(expected + values[local_index].sum())
            shap_rows.append(row)
    permutation = pd.DataFrame(permutation_rows)
    shap_long = pd.DataFrame(shap_rows)
    return permutation, shap_long


def aggregate_shap(shap_long: pd.DataFrame) -> pd.DataFrame:
    columns = [f"shap_{feature}" for feature in FEATURE_COLUMNS] + [
        f"value_{feature}" for feature in FEATURE_COLUMNS
    ] + ["probability", "expected_value", "shap_reconstruction"]
    return (
        shap_long.groupby(["sample_index", "ID", "Name", "label"], as_index=False)[columns]
        .mean()
        .sort_values("sample_index")
        .reset_index(drop=True)
    )


def fit_frozen_markov_model(training: pd.DataFrame) -> tuple[RandomForestClassifier, np.ndarray, object]:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    groups = sequence_family_groups(sequences)
    inner = _inner_splits(labels, seed=42, groups=groups)
    markov_oof, _, _ = _crossfit_markov(sequences, labels, inner, None)
    x = np.column_stack([feature_matrix(sequences), markov_oof])
    model = make_rf().fit(x, labels)
    context_model = fit_second_order_markov(sequences, labels)
    return model, x, context_model


def ale_curve(
    model: RandomForestClassifier,
    x: np.ndarray,
    feature_index: int,
    bins: int = 10,
    bootstrap: int = 1000,
) -> pd.DataFrame:
    """First-order ALE with a fast nonparametric bootstrap of local effects."""
    values = x[:, feature_index]
    edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        raise ValueError("Not enough unique values for ALE")
    bin_id = np.clip(
        np.digitize(values, edges[1:-1], right=True),
        0,
        len(edges) - 2,
    )
    low_x = x.copy()
    high_x = x.copy()
    low_x[:, feature_index] = edges[bin_id]
    high_x[:, feature_index] = edges[bin_id + 1]
    local_effect = (
        model.predict_proba(high_x)[:, 1]
        - model.predict_proba(low_x)[:, 1]
    )
    centers = (edges[:-1] + edges[1:]) / 2

    def aggregate(indices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        effects = np.zeros(len(edges) - 1)
        counts = np.zeros(len(edges) - 1, dtype=int)
        local_bins = bin_id[indices]
        local_delta = local_effect[indices]
        for b in range(len(effects)):
            mask = local_bins == b
            counts[b] = int(mask.sum())
            effects[b] = float(local_delta[mask].mean()) if mask.any() else 0.0
        accumulated = np.cumsum(effects)
        accumulated -= np.average(accumulated, weights=np.maximum(counts, 1))
        return accumulated, counts

    estimate, counts = aggregate(np.arange(len(x)))
    rng = np.random.default_rng(SEED + 100 + feature_index)
    boot = np.empty((bootstrap, len(edges) - 1), dtype=float)
    for iteration in range(bootstrap):
        indices = rng.integers(0, len(x), size=len(x))
        boot[iteration], _ = aggregate(indices)
    return pd.DataFrame(
        {
            "feature": FEATURE_COLUMNS[feature_index],
            "feature_value": centers,
            "ale": estimate,
            "ci_low": np.quantile(boot, 0.025, axis=0),
            "ci_high": np.quantile(boot, 0.975, axis=0),
            "n_in_bin": counts,
        }
    )

def trimer_bootstrap(training: pd.DataFrame) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    fitted = fit_second_order_markov(sequences, labels)
    point = pd.DataFrame(fitted.trimer_table())
    rng = np.random.default_rng(SEED + 3)
    class_indices = {label: np.flatnonzero(labels == label) for label in (0, 1)}
    values = []
    for _ in range(N_TRIMER_BOOTSTRAP):
        idx = np.concatenate(
            [rng.choice(class_indices[label], size=len(class_indices[label]), replace=True) for label in (0, 1)]
        )
        model = fit_second_order_markov(sequences[idx], labels[idx])
        values.append([row["log_odds_contribution"] for row in model.trimer_table()])
    array = np.asarray(values)
    point["ci_low"] = np.quantile(array, 0.025, axis=0)
    point["ci_high"] = np.quantile(array, 0.975, axis=0)
    point["total_count"] = point["single_count"] + point["core_shell_count"]
    return point


def rf_from_params(seed: int = 42, **kwargs) -> RandomForestClassifier:
    params = {
        "n_estimators": 300,
        "max_depth": 5,
        "min_samples_leaf": 1,
        "class_weight": "balanced",
        "random_state": seed,
        "n_jobs": -1,
    }
    params.update(kwargs)
    return RandomForestClassifier(**params)


def aggregate_cache_predictions(
    caches: list[FoldCache],
    model_factory: Callable[[], RandomForestClassifier],
    n_samples: int,
) -> np.ndarray:
    per_sample: list[list[float]] = [[] for _ in range(n_samples)]
    for cache in caches:
        model = model_factory()
        model.fit(cache.train_x, cache.train_y)
        p = model.predict_proba(cache.validation_x)[:, 1]
        for sample_index, value in zip(cache.validation_index, p):
            per_sample[int(sample_index)].append(float(value))
    return np.asarray([np.mean(values) for values in per_sample])


def sensitivity_from_cache(
    caches: list[FoldCache],
    training: pd.DataFrame,
    parameter: str,
    values: list[object],
) -> pd.DataFrame:
    labels = training["target"].to_numpy(dtype=int)
    rows = []
    for value in values:
        kwargs = {parameter: value}
        p = aggregate_cache_predictions(
            caches,
            lambda kwargs=kwargs: rf_from_params(**kwargs),
            len(training),
        )
        metrics = metric_values(labels, p)
        for metric, score in metrics.items():
            rows.append({"parameter": parameter, "value": str(value), "value_raw": value if value is not None else np.nan, "metric": metric, "score": score})
    return pd.DataFrame(rows)


class GeneralMarkov:
    def __init__(self, order: int, alpha: float, probabilities: np.ndarray):
        self.order = order
        self.alpha = alpha
        self.probabilities = probabilities
        self.contexts = [""] if order == 0 else ["".join(chars) for chars in __import__("itertools").product("ACGT", repeat=order)]
        self.context_index = {context: index for index, context in enumerate(self.contexts)}
        self.base_index = {base: index for index, base in enumerate("ACGT")}

    def score_many(self, sequences: Iterable[str]) -> np.ndarray:
        results = []
        for sequence in sequences:
            seq = str(sequence).upper()
            total = 0.0
            transitions = max(len(seq) - self.order, 1)
            for i in range(self.order, len(seq)):
                context = "" if self.order == 0 else seq[i - self.order:i]
                c = self.context_index[context]
                b = self.base_index[seq[i]]
                total += math.log(self.probabilities[1, c, b] / self.probabilities[0, c, b])
            results.append(total / transitions)
        return np.asarray(results)


def fit_general_markov(sequences: np.ndarray, labels: np.ndarray, order: int, alpha: float) -> GeneralMarkov:
    contexts = [""] if order == 0 else ["".join(chars) for chars in __import__("itertools").product("ACGT", repeat=order)]
    context_index = {context: index for index, context in enumerate(contexts)}
    base_index = {base: index for index, base in enumerate("ACGT")}
    counts = np.zeros((2, len(contexts), 4), dtype=float)
    for sequence, label in zip(sequences, labels):
        seq = str(sequence).upper()
        for i in range(order, len(seq)):
            context = "" if order == 0 else seq[i - order:i]
            counts[int(label), context_index[context], base_index[seq[i]]] += 1
    smooth = counts + alpha
    probabilities = smooth / smooth.sum(axis=2, keepdims=True)
    return GeneralMarkov(order, alpha, probabilities)


def crossfit_general_markov(
    train_sequences: np.ndarray,
    train_labels: np.ndarray,
    inner: list[tuple[np.ndarray, np.ndarray]],
    external_sequences: np.ndarray,
    order: int,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray]:
    oof = np.zeros(len(train_sequences), dtype=float)
    external = []
    for train, validation in inner:
        model = fit_general_markov(train_sequences[train], train_labels[train], order, alpha)
        oof[validation] = model.score_many(train_sequences[validation])
        external.append(model.score_many(external_sequences))
    return oof, np.mean(external, axis=0)


def markov_sensitivity(
    training: pd.DataFrame,
    orders: list[int],
    alphas: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    outer = list(_outer_splits(labels, repeats=5, groups=groups))

    def evaluate(order: int, alpha: float) -> dict[str, float]:
        per_sample: list[list[float]] = [[] for _ in range(len(training))]
        for repeat, fold, train, validation in outer:
            inner = _inner_splits(
                labels[train], seed=10_000 + repeat * 100 + fold, groups=groups[train]
            )
            oof, external = crossfit_general_markov(
                sequences[train], labels[train], inner, sequences[validation], order, alpha
            )
            model = make_rf().fit(np.column_stack([physics[train], oof]), labels[train])
            p = model.predict_proba(np.column_stack([physics[validation], external]))[:, 1]
            for sample_index, value in zip(validation, p):
                per_sample[int(sample_index)].append(float(value))
        aggregated = np.asarray([np.mean(values) for values in per_sample])
        return metric_values(labels, aggregated)

    alpha_rows = []
    for alpha in alphas:
        for metric, score in evaluate(2, alpha).items():
            alpha_rows.append({"alpha": alpha, "metric": metric, "score": score})
    order_rows = []
    for order in orders:
        for metric, score in evaluate(order, 1.0).items():
            order_rows.append({"order": order, "metric": metric, "score": score})
    return pd.DataFrame(alpha_rows), pd.DataFrame(order_rows)


def choose_group_subset(
    train_index: np.ndarray,
    groups: np.ndarray,
    labels: np.ndarray,
    fraction: float,
    rng: np.random.Generator,
) -> np.ndarray:
    unique = np.unique(groups[train_index])
    target = max(8, int(math.ceil(len(unique) * fraction)))
    target = min(target, len(unique))
    best: np.ndarray | None = None
    best_min_class = -1
    for _ in range(300):
        chosen = rng.choice(unique, size=target, replace=False)
        selected = train_index[np.isin(groups[train_index], chosen)]
        counts = np.bincount(labels[selected], minlength=2)
        if counts.min() > best_min_class:
            best, best_min_class = selected, int(counts.min())
        if counts.min() >= 5 and len(np.unique(groups[selected])) >= 8:
            return selected
    if best is None or best_min_class < 2:
        raise RuntimeError("Could not form a balanced grouped learning-curve subset")
    return best


def learning_curve(training: pd.DataFrame) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences)
    fractions = [0.4, 0.6, 0.8, 1.0]
    rows = []
    rng = np.random.default_rng(SEED + 4)
    for repeat, fold, outer_train, validation in _outer_splits(labels, repeats=5, groups=groups):
        for fraction in fractions:
            selected = (
                outer_train
                if fraction == 1.0
                else choose_group_subset(outer_train, groups, labels, fraction, rng)
            )
            local_y = labels[selected]
            local_groups = groups[selected]
            n_splits = min(5, int(np.bincount(local_y, minlength=2).min()), len(np.unique(local_groups)))
            if n_splits < 2:
                continue
            splitter = StratifiedGroupKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=30_000 + repeat * 100 + fold,
            )
            inner = list(splitter.split(np.zeros(len(selected)), local_y, local_groups))
            markov_oof, val_markov, _ = _crossfit_markov(
                sequences[selected], local_y, inner, sequences[validation]
            )
            model = make_rf().fit(
                np.column_stack([physics[selected], markov_oof]), local_y
            )
            p = model.predict_proba(np.column_stack([physics[validation], val_markov]))[:, 1]
            metrics = metric_values(labels[validation], p)
            for metric, score in metrics.items():
                rows.append(
                    {
                        "repeat": repeat,
                        "fold": fold,
                        "fraction": fraction,
                        "n_sequences": len(selected),
                        "n_groups": len(np.unique(local_groups)),
                        "metric": metric,
                        "score": score,
                    }
                )
    return pd.DataFrame(rows)


def wilson_interval(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    z = norm.ppf(1 - alpha / 2)
    p = k / n
    den = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return center - half, center + half


def calibration_table(table: pd.DataFrame, bins: int = 5) -> pd.DataFrame:
    rows = []
    for model in MODEL_LABELS:
        selected = table[["label", model]].copy().sort_values(model)
        selected["bin"] = pd.qcut(selected[model], q=bins, labels=False, duplicates="drop")
        for bin_id, group in selected.groupby("bin"):
            observed = float(group["label"].mean())
            low, high = wilson_interval(int(group["label"].sum()), len(group))
            rows.append(
                {
                    "model": model,
                    "bin": int(bin_id),
                    "mean_predicted": float(group[model].mean()),
                    "observed_fraction": observed,
                    "ci_low": low,
                    "ci_high": high,
                    "n": len(group),
                }
            )
    return pd.DataFrame(rows)


def threshold_table(table: pd.DataFrame) -> pd.DataFrame:
    y = table["label"].to_numpy(dtype=int)
    p = table["physics_markov_rf"].to_numpy(dtype=float)
    rows = []
    for threshold in np.linspace(0, 1, 101):
        pred = (p >= threshold).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
        rows.append(
            {
                "threshold": threshold,
                "Sensitivity": tp / (tp + fn) if tp + fn else np.nan,
                "Specificity": tn / (tn + fp) if tn + fp else np.nan,
                "F1": f1_score(y, pred, zero_division=0),
                "Balanced accuracy": balanced_accuracy_score(y, pred),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------ plotting ------------------------------


def plot_workflow() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    ax.set_axis_off()
    box_positions = [(0.03, 0.30, 0.18, 0.40), (0.28, 0.16, 0.26, 0.68), (0.61, 0.30, 0.16, 0.40), (0.84, 0.30, 0.13, 0.40)]
    labels = [
        "DNA sequence",
        r"Physics + context features\n$\Delta\epsilon$   $\Delta$stack\nDNA stacking mean   $C_{markov}$",
        "Random forest\n300 trees; depth 5",
        r"$P$(core-shell)",
    ]
    colors = ["#EEF3F7", "#E8F0F7", "#F5EDE3", "#EAF4EE"]
    for (x, y, w, h), label, color in zip(box_positions, labels, colors):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.018", facecolor=color, edgecolor="#9AA8B4", linewidth=1.0))
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=INK)
    for left, right in zip(box_positions[:-1], box_positions[1:]):
        x1 = left[0] + left[2]
        x2 = right[0]
        ax.add_patch(FancyArrowPatch((x1 + 0.01, 0.5), (x2 - 0.01, 0.5), arrowstyle="-|>", mutation_scale=12, linewidth=1.1, color=MID))
    ax.text(0.5, 0.04, "Family-grouped out-of-fold validation; Seg1-Seg6 scored only after model freezing", ha="center", va="bottom", color=MID)
    save_figure(fig, MAIN_DIR, "01_model_workflow", "system", conclusion="Four interpretable sequence features feed the frozen random-forest classifier.")


def plot_oof_probability(table: pd.DataFrame) -> None:
    data = table.sort_values("physics_markov_rf", ascending=False).reset_index(drop=True)
    x = np.arange(1, len(data) + 1)
    y = data["physics_markov_rf"].to_numpy()
    sd = data["physics_markov_rf_sd"].to_numpy()
    label = data["label"].to_numpy(dtype=int)
    pred = (y >= 0.5).astype(int)
    mis = pred != label
    fig, ax = plt.subplots(figsize=(10.8, 4.7))
    ax.errorbar(x, y, yerr=sd, fmt="none", ecolor="#B8C2CC", elinewidth=0.8, capsize=0, zorder=1)
    ax.scatter(x[label == 0], y[label == 0], s=30, color=NEG, edgecolor="white", linewidth=0.4, label="Single-phase", zorder=3)
    ax.scatter(x[label == 1], y[label == 1], s=30, color=POS, edgecolor="white", linewidth=0.4, label="Core-shell", zorder=3)
    ax.scatter(x[mis], y[mis], s=70, facecolor="none", edgecolor=ACCENT, linewidth=1.4, label="Misclassified", zorder=4)
    ax.axhline(0.5, color=INK, linewidth=0.9, linestyle="--")
    fp_names = data.loc[(label == 0) & (pred == 1), "Name"].astype(str).tolist()
    fn_names = data.loc[(label == 1) & (pred == 0), "Name"].astype(str).tolist()
    ax.text(1.01, 0.94, "False positive", transform=ax.transAxes, color=NEG, va="top")
    ax.text(1.01, 0.86, "\n".join(textwrap.wrap(", ".join(fp_names), 24)), transform=ax.transAxes, color=INK, va="top")
    ax.text(1.01, 0.48, "False negative", transform=ax.transAxes, color=POS, va="top")
    ax.text(1.01, 0.40, "\n".join(textwrap.wrap(", ".join(fn_names), 24)), transform=ax.transAxes, color=INK, va="top")
    ax.set_xlim(0, len(data) + 1)
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel("Sequences ranked by grouped OOF probability (high to low)")
    ax.set_ylabel(r"$P$(core-shell)")
    ax.set_title("Family-grouped out-of-fold predictions")
    ax.legend(loc="upper left", ncol=3)
    _clean_axis(ax, "y")
    source = data.assign(predicted=pred, correct=~mis)
    save_source(source, "01_oof_probability.csv")
    save_figure(fig, MAIN_DIR, "02_grouped_oof_probability", "validation", ["01_oof_probability.csv"], "Most unseen sequence families are separated at the fixed 0.5 threshold, with uncertainty and errors visible.")


def plot_curves(curves: dict[str, pd.DataFrame], summary: pd.DataFrame, table: pd.DataFrame) -> None:
    all_curves = pd.concat(curves.values(), ignore_index=True)
    save_source(all_curves, "02_roc_pr_curves.csv")
    save_source(summary, "02_roc_pr_summary.csv")
    for curve_name, stem, xlabel, ylabel in [
        ("ROC", "03_roc_curve", "False-positive rate", "True-positive rate"),
        ("PR", "04_precision_recall_curve", "Recall", "Precision"),
    ]:
        fig, ax = plt.subplots(figsize=(5.6, 5.0))
        for model in MODEL_LABELS:
            frame = curves[model]
            frame = frame.loc[frame["curve"] == curve_name]
            metric = "ROC-AUC" if curve_name == "ROC" else "PR-AUC"
            s = summary.loc[(summary["model"] == model) & (summary["metric"] == metric)].iloc[0]
            ax.fill_between(frame["x"], frame["low"], frame["high"], color=MODEL_COLORS[model], alpha=0.12, linewidth=0)
            ax.plot(frame["x"], frame["estimate"], color=MODEL_COLORS[model], linewidth=2.0, label=f"{MODEL_LABELS[model]}\n{metric} {s.estimate:.3f} ({s.low:.3f}-{s.high:.3f})")
        if curve_name == "ROC":
            ax.plot([0, 1], [0, 1], linestyle="--", color="#A7B0B8", linewidth=1.0)
        else:
            prevalence = float(table["label"].mean())
            ax.axhline(prevalence, linestyle="--", color="#A7B0B8", linewidth=1.0, label=f"Prevalence {prevalence:.3f}")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel=xlabel, ylabel=ylabel)
        ax.set_title("Family-grouped out-of-fold evaluation")
        ax.legend(loc="lower right" if curve_name == "ROC" else "lower left")
        _clean_axis(ax, "both")
        save_figure(fig, MAIN_DIR, stem, "validation", ["02_roc_pr_curves.csv", "02_roc_pr_summary.csv"], "The Markov feature mainly improves precision-recall rather than ROC ranking.")


def plot_confusion(table: pd.DataFrame) -> None:
    y = table["label"].to_numpy(dtype=int)
    pred = (table["physics_markov_rf"].to_numpy() >= 0.5).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    frame = pd.DataFrame(cm, index=["Observed single-phase", "Observed core-shell"], columns=["Predicted single-phase", "Predicted core-shell"])
    save_source(frame.reset_index(names="observed"), "03_confusion_matrix.csv")
    fig, ax = plt.subplots(figsize=(5.2, 4.5))
    cmap = mpl.colors.LinearSegmentedColormap.from_list("cm", ["#F7FAFC", "#8EB4D2", "#2F6B9A"])
    ax.imshow(cm, cmap=cmap, vmin=0, vmax=cm.max())
    for i in range(2):
        for j in range(2):
            pct = cm[i, j] / cm[i].sum() * 100
            ax.text(j, i, f"{cm[i, j]}\n{pct:.1f}%", ha="center", va="center", color="white" if cm[i, j] > cm.max() * 0.55 else INK)
    ax.set_xticks([0, 1], ["Single-phase", "Core-shell"])
    ax.set_yticks([0, 1], ["Single-phase", "Core-shell"])
    ax.set_xlabel("Predicted phase")
    ax.set_ylabel("Observed phase")
    ax.set_title("Grouped OOF confusion matrix (threshold = 0.5)")
    ax.spines[:].set_visible(False)
    save_figure(fig, MAIN_DIR, "05_confusion_matrix", "validation", ["03_confusion_matrix.csv"], "At 0.5, the model correctly classifies 31/39 single-phase and 41/47 core-shell sequences.")


def plot_metric_delta(delta: pd.DataFrame) -> None:
    save_source(delta, "04_metric_delta_bootstrap.csv")
    order = ["Accuracy", "Balanced accuracy", "F1", "ROC-AUC", "PR-AUC", "Brier score"]
    data = delta.set_index("metric").loc[order].reset_index()
    y = np.arange(len(data))
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    x = data["markov_improvement"].to_numpy()
    low = x - data["ci_low"].to_numpy()
    high = data["ci_high"].to_numpy() - x
    colors = [GREEN if value > 0 else POS for value in x]
    ax.errorbar(x, y, xerr=np.vstack([low, high]), fmt="none", ecolor="#8795A1", elinewidth=1.2, capsize=3)
    ax.scatter(x, y, c=colors, s=55, zorder=3, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=INK, linestyle="--", linewidth=0.9)
    for yi, value in zip(y, x):
        ax.text(value + (0.004 if value >= 0 else -0.004), yi, f"{value:+.3f}", ha="left" if value >= 0 else "right", va="center")
    ax.set_yticks(y, order)
    ax.invert_yaxis()
    ax.set_xlabel(r"Markov improvement ($\Delta$; positive favours Markov)")
    ax.set_title("Paired family-cluster bootstrap comparison")
    ax.text(0.99, -0.18, "Brier improvement = Physics RF - Markov RF", transform=ax.transAxes, ha="right", color=MID)
    _clean_axis(ax, "x")
    save_figure(fig, MAIN_DIR, "06_markov_metric_delta", "comparison", ["04_metric_delta_bootstrap.csv"], "C_markov provides a small classification and PR gain, with no calibration improvement.")


def plot_permutation(permutation: pd.DataFrame) -> None:
    save_source(permutation, "05_grouped_cv_permutation_importance_long.csv")
    stats = permutation.groupby("feature")["balanced_accuracy_drop"].agg(["mean", "std", "count"]).reset_index()
    stats["sem"] = stats["std"] / np.sqrt(stats["count"])
    stats["ci_low"] = stats["mean"] - 1.96 * stats["sem"]
    stats["ci_high"] = stats["mean"] + 1.96 * stats["sem"]
    stats["label"] = stats["feature"].map(dict(zip(FEATURE_COLUMNS, FEATURE_LABELS)))
    stats = stats.sort_values("mean", ascending=True)
    save_source(stats, "05_grouped_cv_permutation_importance_summary.csv")
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    rng = np.random.default_rng(SEED + 5)
    for yi, row in enumerate(stats.itertuples()):
        points = permutation.loc[permutation["feature"] == row.feature, "balanced_accuracy_drop"].to_numpy()
        ax.scatter(points, yi + rng.uniform(-0.12, 0.12, len(points)), color="#AFC4D4", s=20, alpha=0.75, linewidth=0)
        ax.errorbar(row.mean, yi, xerr=[[row.mean - row.ci_low], [row.ci_high - row.mean]], fmt="o", color=MODEL_COLORS["physics_markov_rf"], markersize=6, capsize=3, linewidth=1.2)
    ax.axvline(0, color=INK, linestyle="--", linewidth=0.9)
    ax.set_yticks(np.arange(len(stats)), stats["label"])
    ax.set_xlabel("Decrease in balanced accuracy after permutation")
    ax.set_title("Cross-fitted permutation importance")
    _clean_axis(ax, "x")
    save_figure(fig, MAIN_DIR, "07_permutation_importance", "interpretation", ["05_grouped_cv_permutation_importance_long.csv", "05_grouped_cv_permutation_importance_summary.csv"], "Feature reliance is estimated only on held-out sequence families.")


def plot_shap(shap_long: pd.DataFrame, shap_agg: pd.DataFrame) -> None:
    save_source(shap_long, "06_grouped_cv_shap_long.csv")
    save_source(shap_agg, "06_grouped_cv_shap_aggregated.csv")
    importance_rows = []
    rng = np.random.default_rng(SEED + 6)
    for feature in FEATURE_COLUMNS:
        values = np.abs(shap_agg[f"shap_{feature}"].to_numpy())
        boot = [np.mean(rng.choice(values, len(values), replace=True)) for _ in range(1000)]
        importance_rows.append({"feature": feature, "mean_abs_shap": np.mean(values), "ci_low": np.quantile(boot, 0.025), "ci_high": np.quantile(boot, 0.975)})
    importance = pd.DataFrame(importance_rows).sort_values("mean_abs_shap", ascending=True)
    save_source(importance, "06_grouped_cv_shap_importance.csv")
    fig, ax = plt.subplots(figsize=(6.0, 4.3))
    y = np.arange(len(importance))
    x = importance["mean_abs_shap"].to_numpy()
    ax.barh(y, x, color="#6F9DBD", height=0.62)
    ax.errorbar(x, y, xerr=np.vstack([x - importance["ci_low"], importance["ci_high"] - x]), fmt="none", ecolor=INK, linewidth=0.9, capsize=2)
    labels = importance["feature"].map(dict(zip(FEATURE_COLUMNS, FEATURE_LABELS)))
    ax.set_yticks(y, labels)
    ax.set_xlabel(r"Mean $|$SHAP value$|$ on $P$(core-shell)")
    ax.set_title("Cross-fitted SHAP importance")
    _clean_axis(ax, "x")
    save_figure(fig, MAIN_DIR, "08_shap_importance", "interpretation", ["06_grouped_cv_shap_importance.csv"], "Cross-fitted SHAP ranks the four model inputs without in-sample explanation.")

    ordered = importance.sort_values("mean_abs_shap", ascending=False)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(6.7, 4.8))
    cmap = colormaps["coolwarm"]
    rng = np.random.default_rng(SEED + 7)
    for yi, feature in enumerate(ordered):
        shap_values = shap_agg[f"shap_{feature}"].to_numpy()
        feature_values = shap_agg[f"value_{feature}"].to_numpy()
        ranks = pd.Series(feature_values).rank(pct=True).to_numpy()
        jitter = rng.uniform(-0.20, 0.20, len(shap_values))
        ax.scatter(shap_values, yi + jitter, c=ranks, cmap=cmap, vmin=0, vmax=1, s=25, alpha=0.82, linewidth=0)
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(np.arange(len(ordered)), [dict(zip(FEATURE_COLUMNS, FEATURE_LABELS))[feature] for feature in ordered])
    ax.invert_yaxis()
    ax.set_xlabel(r"SHAP value (impact on $P$(core-shell))")
    ax.set_title("Cross-fitted SHAP distribution")
    _clean_axis(ax, "x")
    sm = mpl.cm.ScalarMappable(norm=Normalize(0, 1), cmap=cmap)
    cbar = fig.colorbar(sm, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature value")
    save_figure(fig, MAIN_DIR, "09_shap_beeswarm", "interpretation", ["06_grouped_cv_shap_aggregated.csv"], "The direction and heterogeneity of each held-out feature contribution are visible sample by sample.")


def plot_ale(curves: list[pd.DataFrame]) -> None:
    combined = pd.concat(curves, ignore_index=True)
    save_source(combined, "07_frozen_model_ale.csv")
    for index, feature in enumerate(FEATURE_COLUMNS):
        data = combined.loc[combined["feature"] == feature]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.fill_between(data["feature_value"], data["ci_low"], data["ci_high"], color="#6F9DBD", alpha=0.22, linewidth=0)
        ax.plot(data["feature_value"], data["ale"], color=MODEL_COLORS["physics_markov_rf"], linewidth=2.0, marker="o", markersize=4)
        ax.axhline(0, color=INK, linewidth=0.8, linestyle="--")
        ax.set_xlabel(FEATURE_LABELS[index])
        ax.set_ylabel(r"Accumulated local effect on $P$(core-shell)")
        ax.set_title(f"Frozen-model ALE: {FEATURE_LABELS[index]}")
        _clean_axis(ax, "y")
        save_figure(fig, MAIN_DIR, f"10{chr(97+index)}_ale_{feature}", "interpretation", ["07_frozen_model_ale.csv"], "ALE describes the fitted response while reducing extrapolation across correlated features.")


def plot_feature_distributions(training: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    physics = feature_matrix(training["Sequence"].to_numpy())
    feature_frame = pd.DataFrame(physics, columns=FEATURE_COLUMNS[:3])
    feature_frame["C_markov"] = table["C_markov"].to_numpy()
    feature_frame["label"] = training["target"].to_numpy(dtype=int)
    feature_frame["Name"] = training["Name"].astype(str).to_numpy()
    feature_frame["family_group"] = table["family_group"].to_numpy()
    save_source(feature_frame, "08_feature_class_distributions.csv")
    rng = np.random.default_rng(SEED + 8)
    for j, feature in enumerate(FEATURE_COLUMNS):
        fig, ax = plt.subplots(figsize=(4.8, 4.3))
        for label, x_center, color, name in [(0, 0, NEG, "Single-phase"), (1, 1, POS, "Core-shell")]:
            values = feature_frame.loc[feature_frame["label"] == label, feature].to_numpy()
            jitter = rng.uniform(-0.13, 0.13, len(values))
            ax.scatter(np.full(len(values), x_center) + jitter, values, s=26, color=color, alpha=0.72, edgecolor="white", linewidth=0.35)
            q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
            ax.plot([x_center - 0.20, x_center + 0.20], [med, med], color=INK, linewidth=2.0)
            ax.plot([x_center, x_center], [q1, q3], color=INK, linewidth=1.1)
            ax.plot([x_center - 0.10, x_center + 0.10], [q1, q1], color=INK, linewidth=1.1)
            ax.plot([x_center - 0.10, x_center + 0.10], [q3, q3], color=INK, linewidth=1.1)
        ax.set_xticks([0, 1], ["Single-phase\n(n=39)", "Core-shell\n(n=47)"])
        ax.set_ylabel(FEATURE_LABELS[j])
        ax.set_title(f"Observed classes: {FEATURE_LABELS[j]}")
        _clean_axis(ax, "y")
        save_figure(fig, MAIN_DIR, f"11{chr(97+j)}_class_distribution_{feature}", "mechanism", ["08_feature_class_distributions.csv"], "The class-wise feature distribution shows measured separation and overlap without implying univariate causality.")
    return feature_frame


def plot_seg_predictions(seg: pd.DataFrame) -> None:
    save_source(seg, "09_seg1_seg6_frozen_predictions.csv")
    data = seg.sort_values("probability").reset_index(drop=True)
    y = np.arange(len(data))
    colors = [POS if label == "Yes" else NEG for label in data["Label"]]
    fig, ax = plt.subplots(figsize=(6.4, 4.5))
    ax.hlines(y, 0.5, data["probability"], color=colors, linewidth=2.0)
    ax.errorbar(data["probability"], y, xerr=data["uncertainty"], fmt="none", ecolor="#A6B1BA", capsize=3, linewidth=1.0)
    ax.scatter(data["probability"], y, color=colors, s=65, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=0.9)
    for yi, row in data.iterrows():
        ax.text(min(row.probability + 0.035, 1.02), yi, f"{row.probability:.3f}", va="center", ha="left")
    ax.set_yticks(y, [f"{row.Name} ({row.Label})" for row in data.itertuples()])
    ax.set_xlim(0, 1.08)
    ax.set_xlabel(r"Frozen-model $P$(core-shell)")
    ax.set_title("Seg1-Seg6 frozen external predictions")
    _clean_axis(ax, "x")
    ax.text(0.99, -0.20, "Error bars: context-model fold SD; not a predictive confidence interval", transform=ax.transAxes, ha="right", color=MID)
    save_figure(fig, MAIN_DIR, "12_seg1_seg6_frozen_predictions", "external validation", ["09_seg1_seg6_frozen_predictions.csv"], "All six frozen external classifications are correct, although Seg1 and Seg6 lie close to the decision boundary.")


def plot_trimers(trimers: pd.DataFrame) -> None:
    save_source(trimers, "10_markov_trimer_log_odds.csv")
    data = trimers.sort_values("log_odds_contribution").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, 13.0))
    y = np.arange(len(data))
    colors = np.where(data["log_odds_contribution"] >= 0, POS, NEG)
    ax.hlines(y, 0, data["log_odds_contribution"], color=colors, linewidth=1.4)
    size = 22 + 90 * np.sqrt(data["total_count"] / data["total_count"].max())
    ax.scatter(data["log_odds_contribution"], y, s=size, color=colors, edgecolor="white", linewidth=0.4, zorder=3)
    ax.errorbar(data["log_odds_contribution"], y, xerr=np.vstack([data["log_odds_contribution"] - data["ci_low"], data["ci_high"] - data["log_odds_contribution"]]), fmt="none", ecolor="#818D96", linewidth=0.65, alpha=0.75)
    ax.axvline(0, color=INK, linewidth=0.9)
    ax.set_yticks(y, data["trimer"])
    ax.set_xlabel("Core-shell vs single-phase log-odds contribution")
    ax.set_title("Second-order sequence-context contributions")
    _clean_axis(ax, "x")
    save_figure(fig, MAIN_DIR, "13a_trimer_log_odds_lollipop", "mechanism", ["10_markov_trimer_log_odds.csv"], "Trimer effects vary by local context; point area reports evidence count and intervals expose instability.")

    contexts = sorted({value[:2] for value in trimers["trimer"]})
    bases = list("ACGT")
    matrix = np.full((len(contexts), 4), np.nan)
    counts = np.zeros_like(matrix)
    for i, context in enumerate(contexts):
        for j, base in enumerate(bases):
            row = trimers.loc[trimers["trimer"] == context + base].iloc[0]
            matrix[i, j] = row["log_odds_contribution"]
            counts[i, j] = row["total_count"]
    fig, ax = plt.subplots(figsize=(6.2, 9.0))
    vmax = np.nanmax(np.abs(matrix))
    im = ax.imshow(matrix, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    for i in range(len(contexts)):
        for j in range(4):
            radius = 5 + 30 * math.sqrt(counts[i, j] / counts.max())
            ax.scatter(j, i, s=radius, facecolor="none", edgecolor=INK, linewidth=0.6)
            ax.text(j, i, f"{matrix[i,j]:.1f}", ha="center", va="center", color="white" if abs(matrix[i,j]) > 0.55 * vmax else INK)
    ax.set_xticks(np.arange(4), bases)
    ax.set_yticks(np.arange(len(contexts)), contexts)
    ax.set_xlabel("Next base")
    ax.set_ylabel("Previous two-base context")
    ax.set_title("Markov context heatmap; circle size = total count")
    cbar = fig.colorbar(im, ax=ax, fraction=0.055, pad=0.03)
    cbar.set_label("Log-odds contribution")
    ax.spines[:].set_visible(False)
    save_figure(fig, MAIN_DIR, "13b_trimer_context_heatmap", "mechanism", ["10_markov_trimer_log_odds.csv"], "The same next base has different class association depending on the preceding dinucleotide context.")


def plot_oof_markov_distribution(feature_frame: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(4.8, 4.3))
    rng = np.random.default_rng(SEED + 9)
    for label, x_center, color in [(0, 0, NEG), (1, 1, POS)]:
        values = feature_frame.loc[feature_frame["label"] == label, "C_markov"].to_numpy()
        ax.scatter(x_center + rng.uniform(-0.13, 0.13, len(values)), values, color=color, s=28, alpha=0.75, edgecolor="white", linewidth=0.35)
        q1, med, q3 = np.quantile(values, [0.25, 0.5, 0.75])
        ax.plot([x_center - 0.20, x_center + 0.20], [med, med], color=INK, linewidth=2)
        ax.plot([x_center, x_center], [q1, q3], color=INK, linewidth=1.1)
    ax.set_xticks([0, 1], ["Single-phase\n(n=39)", "Core-shell\n(n=47)"])
    ax.set_ylabel(r"Cross-fitted $C_{markov}$")
    ax.set_title("Out-of-fold Markov context by observed phase")
    _clean_axis(ax, "y")
    save_figure(fig, MAIN_DIR, "13c_oof_c_markov_distribution", "mechanism", ["08_feature_class_distributions.csv"], "C_markov shows class-level tendency but substantial overlap, supporting its role as a complementary feature.")


def plot_local_seg_shap(training: pd.DataFrame, seg: pd.DataFrame, frozen_model: RandomForestClassifier, frozen_x: np.ndarray, context_model: object) -> pd.DataFrame:
    import shap

    seg_sequences = seg["Sequence"].to_numpy()
    seg_x = np.column_stack([feature_matrix(seg_sequences), context_model.score_many(seg_sequences)])
    explainer = shap.TreeExplainer(frozen_model)
    values = positive_shap(explainer, seg_x)
    expected = explainer.expected_value
    if np.ndim(expected):
        expected = np.asarray(expected).ravel()[-1]
    probabilities = frozen_model.predict_proba(seg_x)[:, 1]
    rows = []
    for i, row in seg.reset_index(drop=True).iterrows():
        record = {"Name": row["Name"], "Label": row["Label"], "expected_value": float(expected), "probability": float(probabilities[i])}
        for j, feature in enumerate(FEATURE_COLUMNS):
            record[feature] = float(seg_x[i, j])
            record[f"shap_{feature}"] = float(values[i, j])
        rows.append(record)
    result = pd.DataFrame(rows)
    save_source(result, "11_seg1_seg6_frozen_shap.csv")
    for _, row in result.iterrows():
        contributions = np.asarray([row[f"shap_{feature}"] for feature in FEATURE_COLUMNS])
        cumulative = [row.expected_value]
        for value in contributions:
            cumulative.append(cumulative[-1] + value)
        fig, ax = plt.subplots(figsize=(7.0, 4.3))
        y = np.arange(4)
        for j, (feature, label) in enumerate(zip(FEATURE_COLUMNS, FEATURE_LABELS)):
            start, end = cumulative[j], cumulative[j + 1]
            color = POS if end >= start else NEG
            ax.add_patch(Rectangle((min(start, end), j - 0.28), abs(end - start), 0.56, facecolor=color, alpha=0.80, edgecolor="none"))
            ax.annotate("", xy=(end, j), xytext=(start, j), arrowprops=dict(arrowstyle="-|>", color=color, linewidth=1.4))
            ax.text((start + end) / 2, j, f"{contributions[j]:+.3f}", ha="center", va="center", color="white" if abs(end - start) > 0.07 else INK)
        ax.axvline(row.expected_value, color=MID, linestyle="--", linewidth=0.9, label=f"Baseline {row.expected_value:.3f}")
        ax.axvline(row.probability, color=INK, linewidth=1.4, label=f"Prediction {row.probability:.3f}")
        ax.set_yticks(y, FEATURE_LABELS)
        ax.invert_yaxis()
        ax.set_xlabel(r"Contribution to $P$(core-shell)")
        ax.set_title(f"{row.Name}: frozen-model SHAP ({row.Label})")
        ax.legend(loc="lower right")
        _clean_axis(ax, "x")
        save_figure(fig, MAIN_DIR, f"14_local_shap_{str(row.Name).lower()}", "external interpretation", ["11_seg1_seg6_frozen_shap.csv"], f"Local SHAP decomposes the frozen prediction for {row.Name}.")
    return result


def plot_repeat_fold_metrics(long: pd.DataFrame) -> pd.DataFrame:
    data = long.loc[long["model"] == "physics_markov_rf"].copy()
    rows = []
    for (repeat, fold), group in data.groupby(["repeat", "fold"]):
        metrics = metric_values(group["label"].to_numpy(dtype=int), group["probability"].to_numpy(dtype=float))
        for metric, score in metrics.items():
            rows.append({"repeat": repeat, "fold": fold, "metric": metric, "score": score})
    result = pd.DataFrame(rows)
    save_source(result, "S01_repeat_fold_metrics.csv")
    order = ["Accuracy", "Balanced accuracy", "F1", "ROC-AUC", "PR-AUC", "Brier score"]
    fig, ax = plt.subplots(figsize=(8.0, 4.8))
    rng = np.random.default_rng(SEED + 10)
    for x, metric in enumerate(order):
        values = result.loc[result["metric"] == metric, "score"].dropna().to_numpy()
        ax.scatter(x + rng.uniform(-0.16, 0.16, len(values)), values, s=25, color="#8FB0C8", alpha=0.78, linewidth=0)
        med = np.median(values)
        q1, q3 = np.quantile(values, [0.25, 0.75])
        ax.plot([x - 0.22, x + 0.22], [med, med], color=INK, linewidth=2)
        ax.plot([x, x], [q1, q3], color=INK, linewidth=1)
    ax.set_xticks(np.arange(len(order)), ["Accuracy", "Balanced\naccuracy", "F1", "ROC-AUC", "PR-AUC", "Brier\nscore"])
    ax.set_ylabel("Fold-level score")
    ax.set_title("Five repeats × five family-grouped folds")
    _clean_axis(ax, "y")
    save_figure(fig, SUPP_DIR, "S01_repeat_fold_metric_distribution", "robustness", ["S01_repeat_fold_metrics.csv"], "Fold-level variability is visible rather than hidden behind an aggregate score.")
    return result


def plot_cv_scheme_comparison() -> None:
    comparison = pd.read_csv(MODEL_OUTPUT_DIR / "model_comparison.csv")
    data = comparison.loc[comparison["model"].isin(MODEL_LABELS)].copy()
    metrics = ["accuracy", "balanced_accuracy", "f1", "roc_auc", "pr_auc", "brier"]
    rows = []
    for row in data.itertuples():
        for metric in metrics:
            rows.append({"cv_scheme": row.cv_scheme, "model": row.model, "metric": metric, "score": getattr(row, metric)})
    source = pd.DataFrame(rows)
    save_source(source, "S02_cv_scheme_comparison.csv")
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    labels = ["Accuracy", "Balanced\naccuracy", "F1", "ROC-AUC", "PR-AUC", "Brier"]
    x = np.arange(len(metrics))
    offsets = {"repeated_stratified": -0.13, "family_grouped": 0.13}
    markers = {"repeated_stratified": "o", "family_grouped": "s"}
    for scheme in ["repeated_stratified", "family_grouped"]:
        for model in MODEL_LABELS:
            values = [source.loc[(source.cv_scheme == scheme) & (source.model == model) & (source.metric == metric), "score"].iloc[0] for metric in metrics]
            ax.plot(x + offsets[scheme], values, marker=markers[scheme], color=MODEL_COLORS[model], linestyle="-" if scheme == "family_grouped" else "--", linewidth=1.2, markersize=5, label=f"{MODEL_LABELS[model]} | {'Grouped' if scheme == 'family_grouped' else 'Random'}")
    ax.set_xticks(x, labels)
    ax.set_ylabel("Score")
    ax.set_title("Validation scheme comparison")
    ax.legend(ncol=2, loc="lower left")
    _clean_axis(ax, "y")
    save_figure(fig, SUPP_DIR, "S02_cv_scheme_comparison", "robustness", ["S02_cv_scheme_comparison.csv"], "Family grouping prevents related sequence templates from inflating validation performance.")


def plot_sensitivity(data: pd.DataFrame, stem: str, title: str, x_label: str, x_order: list[str]) -> None:
    save_source(data, f"{stem}.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = {"Balanced accuracy": MODEL_COLORS["physics_markov_rf"], "ROC-AUC": POS, "PR-AUC": TEAL}
    def _canonical_value(value: object) -> str:
        if pd.isna(value):
            return "None"
        if isinstance(value, (int, float, np.integer, np.floating)) and float(value).is_integer():
            return str(int(value))
        return str(value)

    display_values = data["value"].map(_canonical_value)
    for metric, color in colors.items():
        values = []
        for value in x_order:
            match = data.loc[(data["metric"] == metric) & (display_values == str(value)), "score"]
            if match.empty:
                raise ValueError(f"Missing sensitivity value: {metric}, {value}")
            values.append(float(match.iloc[0]))
        ax.plot(np.arange(len(x_order)), values, marker="o", linewidth=1.7, color=color, label=metric)
    ax.set_xticks(np.arange(len(x_order)), x_order)
    ax.set_xlabel(x_label)
    ax.set_ylabel("Grouped OOF score")
    ax.set_title(title)
    ax.legend()
    _clean_axis(ax, "y")
    save_figure(fig, SUPP_DIR, stem, "robustness", [f"{stem}.csv"], "The selected RF setting is evaluated against nearby alternatives under the same grouped splits.")


def plot_seed_stability(caches: list[FoldCache], training: pd.DataFrame) -> None:
    seeds = [0, 1, 2, 3, 4, 5, 10, 20, 42, 100]
    labels = training["target"].to_numpy(dtype=int)
    rows = []
    for seed in seeds:
        p = aggregate_cache_predictions(caches, lambda seed=seed: rf_from_params(seed=seed), len(training))
        for metric, score in metric_values(labels, p).items():
            rows.append({"seed": seed, "metric": metric, "score": score})
    data = pd.DataFrame(rows)
    save_source(data, "S03_random_seed_stability.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for metric, color in [("Balanced accuracy", MODEL_COLORS["physics_markov_rf"]), ("ROC-AUC", POS), ("PR-AUC", TEAL)]:
        d = data.loc[data.metric == metric]
        ax.plot(d.seed.astype(str), d.score, marker="o", linewidth=1.5, color=color, label=metric)
    ax.set_xlabel("Random-forest seed")
    ax.set_ylabel("Grouped OOF score")
    ax.set_title("Random-seed stability")
    ax.legend()
    _clean_axis(ax, "y")
    save_figure(fig, SUPP_DIR, "S03_random_seed_stability", "robustness", ["S03_random_seed_stability.csv"], "Model conclusions should not depend on a single tree-construction seed.")


def plot_learning_curve(data: pd.DataFrame) -> None:
    save_source(data, "S07_grouped_learning_curve.csv")
    summary = data.groupby(["fraction", "metric"], as_index=False)["score"].agg(["mean", "std", "count"]).reset_index()
    summary["sem"] = summary["std"] / np.sqrt(summary["count"])
    save_source(summary, "S07_grouped_learning_curve_summary.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for metric, color in [("Balanced accuracy", MODEL_COLORS["physics_markov_rf"]), ("ROC-AUC", POS), ("PR-AUC", TEAL)]:
        d = summary.loc[summary.metric == metric]
        ax.errorbar(d.fraction * 100, d["mean"], yerr=1.96 * d["sem"], marker="o", linewidth=1.5, capsize=3, color=color, label=metric)
    ax.set_xlabel("Fraction of outer-training families used (%)")
    ax.set_ylabel("Validation score")
    ax.set_title("Family-grouped learning curve")
    ax.legend()
    _clean_axis(ax, "y")
    save_figure(fig, SUPP_DIR, "S07_grouped_learning_curve", "robustness", ["S07_grouped_learning_curve.csv", "S07_grouped_learning_curve_summary.csv"], "The learning curve tests whether additional independent sequence families may still improve generalization.")


def plot_calibration(calibration: pd.DataFrame) -> None:
    save_source(calibration, "S08_calibration.csv")
    fig, ax = plt.subplots(figsize=(5.5, 5.0))
    ax.plot([0, 1], [0, 1], linestyle="--", color="#A7B0B8", linewidth=1)
    for model in MODEL_LABELS:
        d = calibration.loc[calibration.model == model]
        ax.errorbar(d.mean_predicted, d.observed_fraction, yerr=np.vstack([d.observed_fraction - d.ci_low, d.ci_high - d.observed_fraction]), marker="o", color=MODEL_COLORS[model], linewidth=1.6, capsize=3, label=MODEL_LABELS[model])
        for row in d.itertuples():
            ax.text(row.mean_predicted, min(row.observed_fraction + 0.06, 1.03), f"n={row.n}", ha="center", color=MID)
    ax.set(xlim=(0, 1), ylim=(0, 1.05), xlabel="Mean predicted probability", ylabel="Observed core-shell fraction")
    ax.set_title("Grouped OOF calibration (five equal-frequency bins)")
    ax.legend(loc="upper left")
    _clean_axis(ax, "both")
    save_figure(fig, SUPP_DIR, "S08_calibration_curve", "calibration", ["S08_calibration.csv"], "Calibration is assessed separately from discrimination; Markov does not improve the Brier score.")


def plot_thresholds(data: pd.DataFrame) -> None:
    save_source(data, "S09_threshold_diagnostics.csv")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    colors = {"Sensitivity": POS, "Specificity": NEG, "F1": TEAL, "Balanced accuracy": MODEL_COLORS["physics_markov_rf"]}
    for metric, color in colors.items():
        ax.plot(data.threshold, data[metric], color=color, linewidth=1.6, label=metric)
    ax.axvline(0.5, color=INK, linestyle="--", linewidth=0.9)
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Classification threshold", ylabel="Score")
    ax.set_title("Threshold sensitivity")
    ax.legend(ncol=2)
    _clean_axis(ax, "both")
    save_figure(fig, SUPP_DIR, "S09_threshold_diagnostics", "robustness", ["S09_threshold_diagnostics.csv"], "The fixed 0.5 operating point is shown against sensitivity, specificity and F1 trade-offs.")


def plot_misclassification_heatmap(feature_frame: pd.DataFrame, table: pd.DataFrame) -> None:
    data = feature_frame.copy()
    data["probability"] = table["physics_markov_rf"].to_numpy()
    data["predicted"] = (data["probability"] >= 0.5).astype(int)
    data["error"] = np.where((data.label == 0) & (data.predicted == 1), "False positive", np.where((data.label == 1) & (data.predicted == 0), "False negative", "Correct"))
    errors = data.loc[data.error != "Correct"].copy()
    means = data[list(FEATURE_COLUMNS)].mean()
    stds = data[list(FEATURE_COLUMNS)].std(ddof=1)
    z = (errors[list(FEATURE_COLUMNS)] - means) / stds
    source = errors[["Name", "label", "predicted", "error", "probability", *FEATURE_COLUMNS]].copy()
    for feature in FEATURE_COLUMNS:
        source[f"z_{feature}"] = z[feature].to_numpy()
    save_source(source, "S10_misclassification_feature_audit.csv")
    order = np.argsort(errors["error"].to_numpy())
    errors = errors.iloc[order].reset_index(drop=True)
    z = z.iloc[order].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(7.2, max(4.8, 0.38 * len(errors) + 1.8)))
    vmax = max(2.0, float(np.nanmax(np.abs(z.to_numpy()))))
    im = ax.imshow(z.to_numpy(), cmap="coolwarm", norm=TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax), aspect="auto")
    for i in range(len(errors)):
        for j in range(4):
            ax.text(j, i, f"{z.iloc[i,j]:+.1f}", ha="center", va="center", color="white" if abs(z.iloc[i,j]) > 0.58 * vmax else INK)
    ax.set_xticks(np.arange(4), FEATURE_LABELS)
    ax.set_yticks(np.arange(len(errors)), [f"{r.Name} | {'FP' if r.error == 'False positive' else 'FN'} | p={r.probability:.2f}" for r in errors.itertuples()])
    ax.set_title("Feature audit of grouped OOF errors")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Feature z-score")
    ax.spines[:].set_visible(False)
    save_figure(fig, SUPP_DIR, "S10_misclassification_feature_heatmap", "error analysis", ["S10_misclassification_feature_audit.csv"], "False positives and negatives occupy overlapping or conflicting regions of the four-feature space.")


def plot_correlations(feature_frame: pd.DataFrame) -> None:
    corr = feature_frame[list(FEATURE_COLUMNS)].corr(method="spearman")
    source = corr.reset_index(names="feature")
    save_source(source, "S11_feature_spearman_correlation.csv")
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    im = ax.imshow(corr, cmap="coolwarm", norm=TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1))
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center", color="white" if abs(corr.iloc[i,j]) > 0.62 else INK)
    ax.set_xticks(np.arange(4), FEATURE_LABELS, rotation=30, ha="right")
    ax.set_yticks(np.arange(4), FEATURE_LABELS)
    ax.set_title("Spearman correlation among model inputs")
    cbar = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.04)
    cbar.set_label(r"Spearman $\rho$")
    ax.spines[:].set_visible(False)
    save_figure(fig, SUPP_DIR, "S11_feature_correlation", "robustness", ["S11_feature_spearman_correlation.csv"], "Correlation structure motivates ALE and cautions against interpreting marginal feature effects as independent causal effects.")


def plot_markov_sensitivity(alpha_data: pd.DataFrame, order_data: pd.DataFrame) -> None:
    save_source(alpha_data, "S12_markov_alpha_sensitivity.csv")
    save_source(order_data, "S13_markov_order_sensitivity.csv")
    for data, xcol, stem, title, xlabel in [
        (alpha_data, "alpha", "S12_markov_alpha_sensitivity", "Laplace-smoothing sensitivity", r"Smoothing $\alpha$"),
        (order_data, "order", "S13_markov_order_sensitivity", "Markov-order sensitivity", "Markov order"),
    ]:
        fig, ax = plt.subplots(figsize=(6.3, 4.4))
        for metric, color in [("Balanced accuracy", MODEL_COLORS["physics_markov_rf"]), ("ROC-AUC", POS), ("PR-AUC", TEAL)]:
            d = data.loc[data.metric == metric]
            ax.plot(d[xcol], d.score, marker="o", linewidth=1.6, color=color, label=metric)
        if xcol == "alpha":
            ax.set_xscale("log")
            ax.axvline(1.0, color=INK, linestyle="--", linewidth=0.9)
        else:
            ax.axvline(2, color=INK, linestyle="--", linewidth=0.9)
            ax.set_xticks(sorted(data[xcol].unique()))
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Grouped OOF score")
        ax.set_title(title)
        ax.legend()
        _clean_axis(ax, "y")
        save_figure(fig, SUPP_DIR, stem, "robustness", [f"{stem}.csv"], "The chosen second-order, alpha=1 context representation is tested against nearby alternatives.")


def make_contact_sheet(paths: list[Path], output: Path, columns: int = 3, thumb_width: int = 900) -> None:
    from PIL import Image, ImageDraw, ImageFont

    if not paths:
        return
    tiles = []
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 28)
    except Exception:
        font = ImageFont.load_default()
    for path in paths:
        image = Image.open(path).convert("RGB")
        ratio = thumb_width / image.width
        image = image.resize((thumb_width, max(1, int(image.height * ratio))))
        canvas = Image.new("RGB", (thumb_width, image.height + 58), "white")
        canvas.paste(image, (0, 58))
        draw = ImageDraw.Draw(canvas)
        draw.text((16, 14), path.stem, fill=INK, font=font)
        tiles.append(canvas)
    rows = math.ceil(len(tiles) / columns)
    row_heights = []
    for row in range(rows):
        row_heights.append(max(tile.height for tile in tiles[row * columns:(row + 1) * columns]))
    sheet = Image.new("RGB", (columns * thumb_width, sum(row_heights)), "#E8EDF2")
    y = 0
    for row in range(rows):
        for col, tile in enumerate(tiles[row * columns:(row + 1) * columns]):
            sheet.paste(tile, (col * thumb_width, y))
        y += row_heights[row]
    sheet.save(output, quality=92)


def write_qa_notes(training: pd.DataFrame, table: pd.DataFrame, shap_long: pd.DataFrame) -> None:
    y = table["label"].to_numpy(dtype=int)
    p = table["physics_markov_rf"].to_numpy(dtype=float)
    metrics = metric_values(y, p)
    reconstruction_error = float(np.max(np.abs(shap_long["probability"] - shap_long["shap_reconstruction"])))
    notes = {
        "core_conclusion": "Physics + C_markov RF discriminates unseen sequence families; C_markov adds limited complementary information; frozen Seg1-Seg6 predictions are all correct but two are near threshold.",
        "n_sequences": int(len(training)),
        "n_negative": int((y == 0).sum()),
        "n_positive": int((y == 1).sum()),
        "n_family_groups": int(table["family_group"].nunique()),
        "validation": "5-fold StratifiedGroupKFold x 5 repeats; family groups never cross train/validation within a fold; C_markov cross-fitted inside each outer training set.",
        "metrics": metrics,
        "font": "Arial 10 pt",
        "exports": "editable SVG/PDF; 300-dpi PNG preview; LZW-compressed 600-dpi TIFF",
        "shap_max_reconstruction_error": reconstruction_error,
        "reviewer_risks": [
            "Only 86 non-precipitate sequences are available.",
            "Confidence intervals are wide and C_markov gains are small.",
            "Seg1-Seg6 contains only six frozen external sequences.",
            "ALE and frozen local SHAP describe the fitted model and are not independent validation evidence.",
            "Trimer log-odds are statistical context associations, not measured free energies.",
        ],
    }
    (BASE_DIR / "qa_notes.json").write_text(json.dumps(notes, indent=2), encoding="utf-8")


def main() -> None:
    training = load_training_data()
    seg = pd.read_csv(MODEL_OUTPUT_DIR / "seg1_seg6_predictions.csv")
    aggregate, long, groups = get_grouped_predictions(training)
    table = aligned_model_table(aggregate)

    plot_workflow()
    plot_oof_probability(table)
    curves, curve_summary = bootstrap_model_curves(table, groups)
    plot_curves(curves, curve_summary, table)
    plot_confusion(table)
    delta = bootstrap_metric_deltas(table, groups)
    plot_metric_delta(delta)

    print("Building grouped fold cache...", flush=True)
    caches = build_fold_cache(training)
    permutation_cache = DATA_DIR / "05_grouped_cv_permutation_importance_long.csv"
    shap_cache = DATA_DIR / "06_grouped_cv_shap_long.csv"
    if permutation_cache.exists() and shap_cache.exists():
        print("Loading cached cross-fitted permutation and SHAP...", flush=True)
        permutation = pd.read_csv(permutation_cache)
        shap_long = pd.read_csv(shap_cache)
    else:
        print("Computing cross-fitted permutation and SHAP...", flush=True)
        permutation, shap_long = cross_fitted_explanations(training, caches)
    shap_agg = aggregate_shap(shap_long)
    plot_permutation(permutation)
    plot_shap(shap_long, shap_agg)

    print("Computing frozen-model ALE...", flush=True)
    frozen_model, frozen_x, context_model = fit_frozen_markov_model(training)
    ale_curves = [ale_curve(frozen_model, frozen_x, j) for j in range(4)]
    plot_ale(ale_curves)
    feature_frame = plot_feature_distributions(training, table)
    plot_seg_predictions(seg)

    print("Computing trimer bootstrap intervals...", flush=True)
    trimers = trimer_bootstrap(training)
    plot_trimers(trimers)
    plot_oof_markov_distribution(feature_frame)
    plot_local_seg_shap(training, seg, frozen_model, frozen_x, context_model)

    # Supplementary robustness panels.
    plot_repeat_fold_metrics(long)
    plot_cv_scheme_comparison()
    plot_seed_stability(caches, training)

    print("Loading or computing RF hyperparameter sensitivity...", flush=True)
    depth_values = [2, 3, 4, 5, 7, None]
    depth_cache = DATA_DIR / "S04_max_depth_sensitivity.csv"
    depth = pd.read_csv(depth_cache) if depth_cache.exists() else sensitivity_from_cache(caches, training, "max_depth", depth_values)
    plot_sensitivity(depth, "S04_max_depth_sensitivity", "Maximum-depth sensitivity", "Maximum tree depth", [str(v) for v in depth_values])
    leaf_values = [1, 2, 3, 4, 6, 8]
    leaf_cache = DATA_DIR / "S05_min_samples_leaf_sensitivity.csv"
    leaf = pd.read_csv(leaf_cache) if leaf_cache.exists() else sensitivity_from_cache(caches, training, "min_samples_leaf", leaf_values)
    plot_sensitivity(leaf, "S05_min_samples_leaf_sensitivity", "Minimum-leaf-size sensitivity", "Minimum samples per leaf", [str(v) for v in leaf_values])
    tree_values = [50, 100, 200, 300, 500, 800]
    tree_cache = DATA_DIR / "S06_n_estimators_sensitivity.csv"
    trees = pd.read_csv(tree_cache) if tree_cache.exists() else sensitivity_from_cache(caches, training, "n_estimators", tree_values)
    plot_sensitivity(trees, "S06_n_estimators_sensitivity", "Tree-number sensitivity", "Number of trees", [str(v) for v in tree_values])

    print("Loading or computing grouped learning curve...", flush=True)
    learning_cache = DATA_DIR / "S07_grouped_learning_curve.csv"
    learning = pd.read_csv(learning_cache) if learning_cache.exists() else learning_curve(training)
    plot_learning_curve(learning)
    plot_calibration(calibration_table(table))
    plot_thresholds(threshold_table(table))
    plot_misclassification_heatmap(feature_frame, table)
    plot_correlations(feature_frame)

    print("Loading or computing Markov alpha/order sensitivity...", flush=True)
    alpha_cache = DATA_DIR / "S12_markov_alpha_sensitivity.csv"
    order_cache = DATA_DIR / "S13_markov_order_sensitivity.csv"
    if alpha_cache.exists() and order_cache.exists():
        alpha, order = pd.read_csv(alpha_cache), pd.read_csv(order_cache)
    else:
        alpha, order = markov_sensitivity(training, orders=[0, 1, 2, 3], alphas=[0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
    plot_markov_sensitivity(alpha, order)

    manifest = pd.DataFrame(FIGURE_RECORDS)
    manifest.to_csv(BASE_DIR / "figure_manifest.csv", index=False)
    write_qa_notes(training, table, shap_long)

    main_pngs = sorted(MAIN_DIR.glob("*.png"))
    supp_pngs = sorted(SUPP_DIR.glob("*.png"))
    make_contact_sheet(main_pngs, PREVIEW_DIR / "main_figures_contact_sheet.jpg", columns=3, thumb_width=850)
    make_contact_sheet(supp_pngs, PREVIEW_DIR / "supplementary_figures_contact_sheet.jpg", columns=3, thumb_width=850)
    print(f"Generated {len(FIGURE_RECORDS)} individual figures in {BASE_DIR}", flush=True)


if __name__ == "__main__":
    main()
