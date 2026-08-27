import unittest

import numpy as np

from scripts.physics_rocket import PhysicsRocket


class PhysicsRocketTests(unittest.TestCase):
    def setUp(self) -> None:
        self.sequences = np.asarray(
            ["ACGTACGT", "GAACTGAA", "TTTTTT", "ACTGAAATGGAATC"]
        )

    def test_transform_is_deterministic_for_fixed_seed(self) -> None:
        left = PhysicsRocket(n_kernels=16).fit(self.sequences)
        right = PhysicsRocket(n_kernels=16).fit(self.sequences)
        np.testing.assert_allclose(
            left.transform(self.sequences), right.transform(self.sequences)
        )

    def test_output_has_three_summaries_per_kernel(self) -> None:
        model = PhysicsRocket(n_kernels=11).fit(self.sequences)
        output = model.transform(self.sequences)
        self.assertEqual(output.shape, (len(self.sequences), 33))
        self.assertTrue(np.isfinite(output).all())

    def test_short_sequences_do_not_break_long_kernels(self) -> None:
        model = PhysicsRocket(n_kernels=16).fit(self.sequences)
        output = model.transform(["ACGT", "ACGTAC"])
        self.assertEqual(output.shape, (2, 48))
        self.assertTrue(np.isfinite(output).all())

    def test_transform_uses_order_sensitive_physical_fields(self) -> None:
        model = PhysicsRocket(n_kernels=32).fit(self.sequences)
        first = model.transform_one("GAACTGAA")
        second = model.transform_one("AAGTCAAG")
        self.assertFalse(np.allclose(first, second))


if __name__ == "__main__":
    unittest.main()

