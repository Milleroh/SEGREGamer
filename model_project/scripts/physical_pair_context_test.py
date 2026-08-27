"""Evaluate local and contour-distance grammars in physical-state space."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data, sequence_family_groups
from .physical_pair_context import PhysicalPairContext, fit_physical_pair_context
from .physical_state_markov import (
    PhysicalStateMap,
    PhysicalStateMarkovContext,
    build_physical_state_map,
    fit_physical_state_markov,
)
from .physics import feature_matrix
from .pipeline import (
    OUTPUT_DIR,
    _inner_splits,
    _outer_splits,
    bootstrap_metrics,
    make_rf,
    metric_values,
)


STATE_COUNTS = (7, 8)
LAGS = tuple(range(1, 13))


def model_names(n_states: int) -> tuple[str, ...]:
    prefix = f"physics_state{n_states}"
    return (
        f"{prefix}_local2_rf",
        f"{prefix}_pair_scalar_rf",
        f"{prefix}_pair_lags_rf",
        f"{prefix}_local2_pair_lags_rf",
    )


def _crossfit_contexts(
    sequences: np.ndarray,
    labels: np.ndarray,
    splits: list[tuple[np.ndarray, np.ndarray]],
    external: np.ndarray | None,
    state_map: PhysicalStateMap,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    np.ndarray | None,
    list[PhysicalStateMarkovContext],
    list[PhysicalPairContext],
]:
    local_oof = np.zeros(len(labels), dtype=np.float64)
    pair_oof = np.zeros(len(labels), dtype=np.float64)
    lag_oof = np.zeros((len(labels), len(LAGS)), dtype=np.float64)
    local_external: list[np.ndarray] = []
    pair_external: list[np.ndarray] = []
    lag_external: list[np.ndarray] = []
    local_models: list[PhysicalStateMarkovContext] = []
    pair_models: list[PhysicalPairContext] = []

    for train, validation in splits:
        local = fit_physical_state_markov(
            sequences[train],
            labels[train],
            state_map=state_map,
            order=2,
            alpha=1.0,
        )
        pair = fit_physical_pair_context(
            sequences[train],
            labels[train],
            state_map=state_map,
            lags=LAGS,
            alpha=1.0,
            contact_exponent=1.5,
        )
        local_oof[validation] = local.score_many(sequences[validation])
        pair_oof[validation] = pair.score_many(sequences[validation])
        lag_oof[validation] = pair.lag_matrix(sequences[validation])
        if external is not None:
            local_external.append(local.score_many(external))
            pair_external.append(pair.score_many(external))
            lag_external.append(pair.lag_matrix(external))
        local_models.append(local)
        pair_models.append(pair)

    return (
        local_oof,
        pair_oof,
        lag_oof,
        np.mean(local_external, axis=0) if local_external else None,
        np.mean(pair_external, axis=0) if pair_external else None,
        np.mean(lag_external, axis=0) if lag_external else None,
        local_models,
        pair_models,
    )


def _inputs(
    physics: np.ndarray,
    local: np.ndarray,
    pair: np.ndarray,
    lags: np.ndarray,
    n_states: int,
) -> dict[str, np.ndarray]:
    names = model_names(n_states)
    return {
        names[0]: np.column_stack([physics, local]),
        names[1]: np.column_stack([physics, pair]),
        names[2]: np.column_stack([physics, lags]),
        names[3]: np.column_stack([physics, local, lags]),
    }


def evaluate(frame: pd.DataFrame, repeats: int, grouped: bool) -> pd.DataFrame:
    sequences = frame["Sequence"].to_numpy()
    labels = frame["target"].to_numpy(dtype=int)
    physics = feature_matrix(sequences)
    groups = sequence_family_groups(sequences) if grouped else None
    scheme = "family_grouped" if grouped else "repeated_stratified"
    state_maps = {k: build_physical_state_map(k) for k in STATE_COUNTS}
    rows: list[dict[str, object]] = []

    for repeat, fold, outer_train, outer_validation in _outer_splits(
        labels, repeats, groups
    ):
        train_sequences = sequences[outer_train]
        validation_sequences = sequences[outer_validation]
        train_labels = labels[outer_train]
        train_groups = groups[outer_train] if groups is not None else None
        inner = _inner_splits(
            train_labels,
            seed=120_000 + repeat * 100 + fold,
            groups=train_groups,
        )
        for n_states, state_map in state_maps.items():
            (
                local_oof,
                pair_oof,
                lag_oof,
                validation_local,
                validation_pair,
                validation_lags,
                _,
                _,
            ) = _crossfit_contexts(
                train_sequences,
                train_labels,
                inner,
                validation_sequences,
                state_map,
            )
            train_inputs = _inputs(
                physics[outer_train],
                local_oof,
                pair_oof,
                lag_oof,
                n_states,
            )
            validation_inputs = _inputs(
                physics[outer_validation],
                validation_local,
                validation_pair,
                validation_lags,
                n_states,
            )
            for name in model_names(n_states):
                model = make_rf().fit(train_inputs[name], train_labels)
                probability = model.predict_proba(validation_inputs[name])[:, 1]
                for local_index, sample_index in enumerate(outer_validation):
                    row: dict[str, object] = {
                        "cv_scheme": scheme,
                        "repeat": repeat,
                        "fold": fold,
                        "sample_index": int(sample_index),
                        "ID": frame.iloc[sample_index]["ID"],
                        "Name": frame.iloc[sample_index]["Name"],
                        "Sequence": sequences[sample_index],
                        "label": int(labels[sample_index]),
                        "model": name,
                        "probability": float(probability[local_index]),
                        "C_local": float(validation_local[local_index]),
                        "C_pair": float(validation_pair[local_index]),
                    }
                    for lag_index, lag in enumerate(LAGS):
                        row[f"C_pair_lag_{lag}"] = float(
                            validation_lags[local_index, lag_index]
                        )
                    rows.append(row)
    return pd.DataFrame(rows)


def aggregate(long: pd.DataFrame) -> pd.DataFrame:
    keys = [
        "cv_scheme",
        "sample_index",
        "ID",
        "Name",
        "Sequence",
        "label",
        "model",
    ]
    values = {
        "probability": "mean",
        "C_local": "mean",
        "C_pair": "mean",
        **{f"C_pair_lag_{lag}": "mean" for lag in LAGS},
    }
    output = long.groupby(keys, as_index=False).agg(values)
    spread = (
        long.groupby(keys, as_index=False)["probability"]
        .std()
        .rename(columns={"probability": "probability_sd"})
    )
    return output.merge(spread, on=keys, how="left").sort_values(
        ["cv_scheme", "model", "sample_index"]
    )


def comparison(aggregated: pd.DataFrame, bootstrap: int) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for (scheme, name), group in aggregated.groupby(["cv_scheme", "model"]):
        labels = group["label"].to_numpy(dtype=int)
        probabilities = group["probability"].to_numpy(dtype=float)
        row: dict[str, object] = {
            "cv_scheme": scheme,
            "model": name,
            **metric_values(labels, probabilities),
        }
        for metric, (low, high) in bootstrap_metrics(
            labels, probabilities, iterations=bootstrap, seed=42
        ).items():
            row[f"{metric}_ci_low"] = low
            row[f"{metric}_ci_high"] = high
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["cv_scheme", "model"])


def frozen_predictions(training: pd.DataFrame, seg: pd.DataFrame) -> pd.DataFrame:
    sequences = training["Sequence"].to_numpy()
    labels = training["target"].to_numpy(dtype=int)
    external = seg["Sequence"].to_numpy()
    physics = feature_matrix(sequences)
    external_physics = feature_matrix(external)
    inner = _inner_splits(labels, seed=131_001)
    output = seg[["ID", "Name", "Sequence", "Label", "target"]].copy()

    for n_states in STATE_COUNTS:
        state_map = build_physical_state_map(n_states)
        (
            local_oof,
            pair_oof,
            lag_oof,
            external_local,
            external_pair,
            external_lags,
            _,
            _,
        ) = _crossfit_contexts(
            sequences, labels, inner, external, state_map
        )
        train_inputs = _inputs(
            physics, local_oof, pair_oof, lag_oof, n_states
        )
        external_inputs = _inputs(
            external_physics,
            external_local,
            external_pair,
            external_lags,
            n_states,
        )
        output[f"state{n_states}_C_local"] = external_local
        output[f"state{n_states}_C_pair"] = external_pair
        for lag_index, lag in enumerate(LAGS):
            output[f"state{n_states}_C_pair_lag_{lag}"] = external_lags[:, lag_index]
        for name in model_names(n_states):
            model = make_rf().fit(train_inputs[name], labels)
            probability = model.predict_proba(external_inputs[name])[:, 1]
            output[f"{name}_probability"] = probability
            output[f"{name}_phase"] = np.where(
                probability >= 0.5, "core-shell", "single-phase"
            )
    return output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--bootstrap", type=int, default=2000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    training = load_training_data()
    seg = load_seg_data()
    long = pd.concat(
        [
            evaluate(training, args.repeats, grouped=False),
            evaluate(training, args.repeats, grouped=True),
        ],
        ignore_index=True,
    )
    long.to_csv(OUTPUT_DIR / "physical_pair_context_cv_long.csv", index=False)
    aggregated = aggregate(long)
    aggregated.to_csv(OUTPUT_DIR / "physical_pair_context_cv.csv", index=False)
    table = comparison(aggregated, args.bootstrap)
    table.to_csv(
        OUTPUT_DIR / "physical_pair_context_model_comparison.csv", index=False
    )
    frozen = frozen_predictions(training, seg)
    frozen.to_csv(
        OUTPUT_DIR / "physical_pair_context_seg_predictions.csv", index=False
    )

    for n_states in STATE_COUNTS:
        state_map = build_physical_state_map(n_states)
        pd.DataFrame(state_map.state_table()).to_csv(
            OUTPUT_DIR / f"physical_pair_state_map_k{n_states}.csv", index=False
        )
        pair = fit_physical_pair_context(
            training["Sequence"],
            training["target"].to_numpy(dtype=int),
            state_map=state_map,
            lags=LAGS,
        )
        pd.DataFrame(pair.pair_table()).to_csv(
            OUTPUT_DIR / f"physical_pair_transitions_k{n_states}.csv", index=False
        )

    print(table.to_string(index=False))
    print()
    print(frozen.to_string(index=False))


if __name__ == "__main__":
    main()
