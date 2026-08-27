import unittest

import numpy as np

from scripts.optimize_grammar_model import hard_grammar, soft_grammar


class GrammarOptimizationTests(unittest.TestCase):
    def test_hard_threshold_includes_aa_only_below_089(self):
        # GAA is S-W at the canonical cutoff and S-S when AA is admitted.
        self.assertEqual(hard_grammar("GAA", 1.0), (0.0, 0.0))
        self.assertEqual(hard_grammar("GAA", 0.8), (1.0, 0.0))

    def test_soft_grammar_is_finite_and_bounded(self):
        values = soft_grammar("ACTGAAATG", tau=1.0, kappa=0.2)
        self.assertEqual(len(values), 2)
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(np.all(np.asarray(values) >= 0.0))
        self.assertTrue(np.all(np.asarray(values) <= 1.0))


if __name__ == "__main__":
    unittest.main()
