from __future__ import annotations

import unittest

from scripts.analyze_gaa_neighborhood import (
    POSITION_SIZES,
    position_memberships,
    sequence_motif_metrics,
    unique_neighborhood,
)


class GaaNeighborhoodDefinitionTests(unittest.TestCase):
    def test_wildcard_expansion_has_41_entries_and_32_unique_trimers(self) -> None:
        positions = position_memberships("GAA")
        self.assertEqual(tuple(len(position) for position in positions), POSITION_SIZES)
        self.assertEqual(sum(len(position) for position in positions), 41)
        self.assertEqual(len(unique_neighborhood("GAA")), 32)

    def test_centered_gaa_covers_all_five_windows_when_not_at_boundary(self) -> None:
        metrics = sequence_motif_metrics("CCGAATT", "GAA")
        self.assertEqual(metrics["n_trimer_windows"], 5)
        self.assertEqual(metrics["exact_count"], 1)
        self.assertEqual(metrics["anchored_unique_window_count"], 5)
        self.assertAlmostEqual(metrics["anchored_unique_fraction"], 1.0)

    def test_unique_mass_and_complement_form_a_probability_partition(self) -> None:
        metrics = sequence_motif_metrics("ACTGAAATGGAATC", "GAA")
        group_mass = float(metrics["unique_set_mass"])
        reconstructed = (
            float(metrics["unique_set_mean"]) * 32
            + float(metrics["complement_mean"]) * 32
        )
        self.assertAlmostEqual(reconstructed, 1.0)
        self.assertGreaterEqual(group_mass, 0.0)
        self.assertLessEqual(group_mass, 1.0)


if __name__ == "__main__":
    unittest.main()
