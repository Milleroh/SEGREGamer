from __future__ import annotations

import os
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.data import load_seg_data, load_training_data, sequence_family_groups
from scripts.neural import (
    PhysicsSpacingContext,
    TrainingConfig,
    pad_interaction_sequences,
)
from scripts.markov import fit_second_order_markov
from scripts.mechanistic_gate_test import (
    frozen_seg_predictions,
    seg6_counterfactual,
    seg6_counterfactual_surface,
)
from scripts.physics import feature_matrix
from scripts.pipeline import (
    _crossfit_context,
    _inner_splits,
    load_bundle,
    predict_with_bundle,
)
from scripts.search_representative_candidates import (
    DIVERSITY_FEATURES,
    derive_design_cells,
    proposal_sequences,
)


class DataContractTests(unittest.TestCase):
    def test_canonical_training_contract(self) -> None:
        frame = load_training_data()
        self.assertEqual(len(frame), 86)
        self.assertEqual(frame["target"].value_counts().to_dict(), {1: 47, 0: 39})
        self.assertFalse(frame["Name"].isin([f"Seg{i}" for i in range(1, 7)]).any())

    def test_seg_set_is_held_out(self) -> None:
        training = load_training_data()
        seg = load_seg_data()
        self.assertTrue(set(training["Sequence"]).isdisjoint(set(seg["Sequence"])))


class CandidateSearchContractTests(unittest.TestCase):
    def test_proposals_are_uniform_without_motif_or_spacing_modes(self) -> None:
        sequences, proposal_types = proposal_sequences(
            np.random.default_rng(42), count=200
        )
        self.assertEqual(len(sequences), 200)
        self.assertEqual(set(proposal_types), {"uniform"})
        self.assertTrue(all(20 <= len(sequence) <= 25 for sequence in sequences))

    def test_diversity_features_exclude_gaa_and_gap_descriptors(self) -> None:
        normalized = [feature.lower() for feature in DIVERSITY_FEATURES]
        prohibited = ("gaa", "gap", "spacing", "motif")
        self.assertFalse(
            any(token in feature for feature in normalized for token in prohibited)
        )

    def test_design_cells_are_selected_by_training_occupancy_only(self) -> None:
        cells = pd.Series(
            ["high__positive"] * 9
            + ["low__negative"] * 8
            + ["mid__neutral"] * 7
            + ["high__neutral"] * 6
            + ["mid__negative"] * 5
            + ["mid__positive"] * 4
            + ["low__neutral"] * 3
        )
        selected, occupancy = derive_design_cells(cells)
        self.assertEqual(len(selected), 6)
        self.assertNotIn("low__neutral", selected)
        selected_rows = occupancy.loc[
            occupancy["selected_for_representative_search"]
        ]
        self.assertEqual(selected_rows["training_count"].min(), 4)

class SplitTests(unittest.TestCase):
    def test_stratified_inner_splits_are_disjoint_and_complete(self) -> None:
        labels = load_training_data()["target"].to_numpy(dtype=int)
        splits = _inner_splits(labels, seed=123)
        validation = np.concatenate([fold for _, fold in splits])
        self.assertEqual(sorted(validation.tolist()), list(range(len(labels))))
        for train, fold in splits:
            self.assertTrue(set(train).isdisjoint(set(fold)))

    def test_grouped_inner_splits_never_split_a_family(self) -> None:
        frame = load_training_data()
        labels = frame["target"].to_numpy(dtype=int)
        groups = sequence_family_groups(frame["Sequence"].to_numpy())
        for train, validation in _inner_splits(labels, seed=123, groups=groups):
            self.assertTrue(set(groups[train]).isdisjoint(set(groups[validation])))

    def test_context_crossfit_returns_one_oof_score_per_sample(self) -> None:
        frame = load_training_data().iloc[:20].copy()
        labels = frame["target"].to_numpy(dtype=int)
        sequences = frame["Sequence"].to_numpy()
        physics = feature_matrix(sequences)
        splits = _inner_splits(labels, seed=321)
        scores, external, models = _crossfit_context(
            sequences,
            labels,
            physics,
            splits,
            external_sequences=None,
            seed=654,
            config=TrainingConfig(max_epochs=2, patience=1),
        )
        self.assertEqual(scores.shape, (20,))
        self.assertIsNone(external)
        self.assertEqual(len(models), 5)
        self.assertTrue(np.isfinite(scores).all())

    def test_markov_context_prefers_class_specific_trimers(self) -> None:
        sequences = np.asarray(["AAAAAA", "AAAACA", "CCCCCC", "CCCCGC"])
        labels = np.asarray([1, 1, 0, 0])
        model = fit_second_order_markov(sequences, labels, alpha=1.0)
        self.assertGreater(model.score("AAAAAA"), 0.0)
        self.assertLess(model.score("CCCCCC"), 0.0)
        self.assertEqual(len(model.trimer_table()), 64)

    def test_physics_spacing_encoder_preserves_lag_axis(self) -> None:
        values, mask = pad_interaction_sequences(["GAAGAA", "GAA"])
        model = PhysicsSpacingContext()
        descriptor, local, correlations = model.descriptors(values, mask)
        self.assertEqual(local.shape, (2, 4, 6))
        self.assertEqual(correlations.shape, (2, 4, 10))
        self.assertEqual(descriptor.shape, (2, 52))
        self.assertTrue(np.isfinite(descriptor.detach().numpy()).all())

class FrozenPredictionTests(unittest.TestCase):
    def test_package_module_entrypoint_loads_legacy_bundle_without_pythonpath(self) -> None:
        package_root = Path(__file__).resolve().parents[2]
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "model_project.scripts.predict",
                "GAGAACGGAAAGTAGTAGAATAC",
            ],
            cwd=package_root,
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, msg=result.stderr)
        self.assertIn("Selected model: physics_markov_rf", result.stdout)

    def test_artifact_load_and_seg_prediction_interface(self) -> None:
        bundle = load_bundle()
        seg = load_seg_data()
        output = predict_with_bundle(bundle, seg["Sequence"])
        self.assertEqual(len(output), 6)
        expected = {
            "probability",
            "phase",
            "delta_eps",
            "delta_stack",
            "stack_mean",
            "C_ctx",
            "C_markov",
            "uncertainty",
            "P_SS",
            "P_WW",
        }
        self.assertTrue(expected.issubset(output.columns))
        self.assertTrue(output["probability"].between(0.0, 1.0).all())

    def test_mechanistic_audit_matches_production_markov_prediction(self) -> None:
        training = load_training_data()
        seg = load_seg_data()
        bundle_output = predict_with_bundle(load_bundle(), seg["Sequence"])
        audit_output = frozen_seg_predictions(training, seg)
        np.testing.assert_allclose(
            audit_output["C_markov"].to_numpy(),
            bundle_output["C_markov"].to_numpy(),
            atol=1e-12,
        )
        np.testing.assert_allclose(
            audit_output["physics_markov_rf_probability"].to_numpy(),
            bundle_output["markov_probability"].to_numpy(),
            atol=1e-12,
        )

    def test_seg6_counterfactual_changes_only_declared_axis(self) -> None:
        training = load_training_data()
        seg = load_seg_data()
        predictions = frozen_seg_predictions(training, seg)
        output = seg6_counterfactual(training, predictions, points=5)
        self.assertGreaterEqual(len(output), 10)
        self.assertEqual(set(output["scan_feature"]), {"delta_stack", "C_markov"})
        self.assertFalse(output["seg_label_used_for_fit_or_scan"].any())
        for feature, rows in output.groupby("scan_feature"):
            observed = rows[f"observed_{feature}"].iloc[0]
            self.assertTrue(np.isclose(rows["scan_value"], observed).any())

        surface = seg6_counterfactual_surface(training, predictions, points=5)
        self.assertGreaterEqual(len(surface), 25)
        self.assertFalse(surface["seg_label_used_for_fit_or_scan"].any())


if __name__ == "__main__":
    unittest.main()
