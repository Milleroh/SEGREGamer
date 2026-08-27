from __future__ import annotations

import unittest

import numpy as np

from scripts.analyze_gaa_site_context import (
    gaa_starts,
    sequence_site_metrics,
    site_windows,
)
from scripts.markov import fit_second_order_markov


class GaaSiteContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.model = fit_second_order_markov(
            ["CCGAATT", "TTTTTTT", "AAGAAGA"],
            np.asarray([1, 0, 1]),
            alpha=1.0,
        )

    def test_real_gaa_yields_five_concrete_overlapping_windows(self) -> None:
        windows = site_windows("CCGAATT", self.model)
        self.assertEqual([window.relative_position for window in windows], [-2, -1, 0, 1, 2])
        self.assertEqual([window.trimer for window in windows], ["CCG", "CGA", "GAA", "AAT", "ATT"])

    def test_boundaries_keep_only_valid_windows(self) -> None:
        left = site_windows("GAACCC", self.model)
        self.assertEqual([window.relative_position for window in left], [0, 1, 2])
        right = site_windows("CCCGAA", self.model)
        self.assertEqual([window.relative_position for window in right], [-2, -1, 0])

    def test_contributions_are_exactly_additive(self) -> None:
        metrics = sequence_site_metrics("AAGAAGAA", self.model)
        self.assertEqual(gaa_starts("AAGAAGAA"), [2, 5])
        self.assertAlmostEqual(
            metrics["C_markov_oof"],
            metrics["five_window_contribution"] + metrics["non_gaa_contribution"],
        )
        self.assertAlmostEqual(
            metrics["five_window_contribution"],
            metrics["exact_gaa_contribution"] + metrics["flank_contribution"],
        )
        self.assertLessEqual(metrics["five_window_unique_count"], metrics["n_trimer_windows"])

    def test_no_gaa_has_zero_contribution_and_missing_conditional_mean(self) -> None:
        metrics = sequence_site_metrics("TTTTTTT", self.model)
        self.assertEqual(metrics["gaa_site_count"], 0)
        self.assertEqual(metrics["five_window_contribution"], 0.0)
        self.assertTrue(np.isnan(metrics["five_window_mean_log_odds"]))
        self.assertAlmostEqual(metrics["C_markov_oof"], metrics["non_gaa_contribution"])


if __name__ == "__main__":
    unittest.main()
