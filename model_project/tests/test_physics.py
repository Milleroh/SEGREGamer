import unittest

import numpy as np

from scripts.mechanistic_gate import gate_features, gate_features_from_physics
from scripts.physics import (
    delta_eps,
    delta_stack,
    grammar_features,
    local_interaction_channels,
    local_physical_hotspots,
    normalize_sequence,
    physical_contact_profile,
    physical_contact_score,
    sequence_channels,
    stack_mean,
)
from scripts.physical_state_markov import (
    build_physical_state_map,
    fit_physical_state_markov,
)
from scripts.physical_window_context import (
    fit_physical_window_context,
    physical_windows,
)
from scripts.sequence_architecture import architecture_features, motif_starts


class PhysicsFeatureTests(unittest.TestCase):
    def test_normalization_maps_u_to_t(self):
        self.assertEqual(normalize_sequence(" aUg "), "ATG")

    def test_aaaaaa_run_bonuses(self):
        self.assertAlmostEqual(delta_eps("AAAAAA"), 2.457, places=6)
        self.assertAlmostEqual(delta_stack("AAAAAA"), -5.625, places=6)
        self.assertAlmostEqual(stack_mean("AAAAAA"), 0.89, places=6)

    def test_gaag_has_no_homopolymer_bonus(self):
        self.assertAlmostEqual(delta_eps("GAAG"), 2.273, places=6)
        self.assertAlmostEqual(delta_stack("GAAG"), -2.08, places=6)
        self.assertAlmostEqual(stack_mean("GAAG"), 1.1366666667, places=6)

    def test_sequence_channels(self):
        channels = sequence_channels("AT")
        self.assertEqual(channels.shape, (7, 2))
        np.testing.assert_array_equal(channels[:4, 0], [1, 0, 0, 0])
        self.assertAlmostEqual(float(channels[5, 0]), 1.50)
        self.assertTrue(np.all(channels[5:, 1] == 0))

    def test_local_interaction_channels_exclude_base_identity(self):
        channels = local_interaction_channels("GAA")
        self.assertEqual(channels.shape, (3, 3))
        np.testing.assert_allclose(channels, sequence_channels("GAA")[4:, :])

    def test_physical_hotspots_are_dimer_resolved_and_finite(self):
        hotspots = local_physical_hotspots("GAA")
        self.assertEqual(hotspots.shape, (2,))
        self.assertTrue(np.isfinite(hotspots).all())
        self.assertTrue(np.all(hotspots > 0.0))

    def test_contact_profile_uses_only_available_positive_lags(self):
        profile = physical_contact_profile("GAA", lags=(1, 2, 3))
        self.assertEqual(profile.shape, (3,))
        self.assertGreater(profile[0], 0.0)
        self.assertEqual(profile[1], 0.0)
        self.assertEqual(profile[2], 0.0)
        self.assertGreater(physical_contact_score("GAA", lags=(1,)), 0.0)

    def test_contact_descriptor_is_sequence_order_sensitive(self):
        first = physical_contact_profile("GAACTGAA")
        second = physical_contact_profile("GAAGAATC")
        self.assertFalse(np.allclose(first, second))

    def test_contact_descriptor_rejects_invalid_lags(self):
        with self.assertRaises(ValueError):
            physical_contact_profile("GAA", lags=(0,))

    def test_short_grammar_is_defined(self):
        self.assertEqual(grammar_features("A"), (0.0, 0.0))

    def test_gaa_architecture(self):
        sequence = "ACTGAAATGGAATCTGAAGAGAATG"
        self.assertEqual(motif_starts(sequence), [3, 9, 15, 20])
        features = architecture_features(sequence)
        self.assertEqual(features["GAA_positions_1based"], "4;10;16;21")
        self.assertEqual(features["GAA_start_gaps"], "6;6;5")
        self.assertEqual(features["GAA_spacer_lengths"], "3;3;2")
        self.assertAlmostEqual(features["GAA_gap_mean"], 17.0 / 3.0)
        self.assertEqual(features["max_homopolymer_run"], 3)

    def test_mechanistic_gate_is_limited_by_weaker_drive(self):
        balanced = gate_features_from_physics(
            np.asarray([[10.0, -10.0, 1.0]])
        )[0]
        unbalanced = gate_features_from_physics(
            np.asarray([[20.0, -5.0, 1.0]])
        )[0]
        self.assertAlmostEqual(balanced[0], 10.0)
        self.assertAlmostEqual(balanced[1], 1.0)
        self.assertLess(unbalanced[0], balanced[0])
        self.assertLess(unbalanced[1], balanced[1])
        self.assertEqual(gate_features("GAA").shape, (2,))

    def test_physical_state_map_uses_all_dimers(self):
        state_map = build_physical_state_map(3)
        self.assertEqual(len(state_map.dimer_to_state), 16)
        self.assertEqual(
            set(state_map.dimer_to_state),
            {left + right for left in "ACGT" for right in "ACGT"},
        )
        self.assertEqual(set(state_map.dimer_to_state.values()), {0, 1, 2})

    def test_physical_state_markov_scores_without_motif_features(self):
        state_map = build_physical_state_map(3)
        model = fit_physical_state_markov(
            ["GAAGAAGAA", "TCTTCTTCT"],
            np.asarray([1, 0]),
            state_map=state_map,
            order=1,
        )
        scores = model.score_many(["GAAGAA", "TCTTCT"])
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.all(np.isfinite(scores)))

    def test_physical_windows_preserve_continuous_local_context(self):
        windows = physical_windows("GAA", order=1)
        self.assertEqual(windows.shape, (1, 6))
        self.assertTrue(np.all(np.isfinite(windows)))

    def test_physical_window_context_scores_sequences(self):
        model = fit_physical_window_context(
            ["GAAGAAGAA", "TCTTCTTCT"],
            np.asarray([1, 0]),
            order=1,
        )
        scores = model.score_many(["GAAGAA", "TCTTCT"])
        self.assertEqual(scores.shape, (2,))
        self.assertTrue(np.all(np.isfinite(scores)))



if __name__ == "__main__":
    unittest.main()
