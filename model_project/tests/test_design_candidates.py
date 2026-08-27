import unittest

import numpy as np
import pandas as pd

from scripts.design_candidates import randomize_candidate_pool


class CandidatePoolMixingTests(unittest.TestCase):
    def test_preexisting_anchors_are_mixed_with_reproducible_order(self) -> None:
        rows = []
        for index in range(6):
            rows.append(
                {
                    "Sequence": f"ANCHOR{index}",
                    "design_class": "preexisting_fig4c",
                    "source": "preexisting_fig4c",
                }
            )
        for index in range(20):
            rows.append(
                {
                    "Sequence": f"GENERATED{index}",
                    "design_class": "high_core_shell",
                    "source": "random" if index % 2 == 0 else "genetic",
                }
            )
        frame = pd.DataFrame(rows)

        first = randomize_candidate_pool(frame, np.random.default_rng(43))
        second = randomize_candidate_pool(frame, np.random.default_rng(43))

        self.assertEqual(first["Sequence"].tolist(), second["Sequence"].tolist())
        self.assertEqual(len(first), 26)
        self.assertEqual(int(first["design_class"].eq("preexisting_fig4c").sum()), 6)
        self.assertEqual(
            set(first.loc[first["design_class"].eq("preexisting_fig4c"), "pool_entry_type"]),
            {"preexisting_anchor"},
        )
        self.assertTrue(first["frozen_model_scored"].all())
        self.assertFalse(first["exact_random_hit_claim"].any())
        self.assertEqual(first["pool_random_rank"].tolist(), list(range(1, 27)))

    def test_pool_requires_six_preexisting_anchors(self) -> None:
        frame = pd.DataFrame(
            {
                "Sequence": ["ACGT"],
                "design_class": ["high_core_shell"],
                "source": ["random"],
            }
        )
        with self.assertRaisesRegex(ValueError, "exactly six"):
            randomize_candidate_pool(frame, np.random.default_rng(43))


if __name__ == "__main__":
    unittest.main()
