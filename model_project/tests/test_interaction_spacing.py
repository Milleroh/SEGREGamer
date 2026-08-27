import unittest

import numpy as np

from scripts.interaction_spacing import (
    interaction_spacing_features,
    interaction_spacing_feature_matrix,
    physical_site_profile,
    soft_sticker_probability,
)


class InteractionSpacingTests(unittest.TestCase):
    def test_features_are_finite_and_two_dimensional(self):
        for sequence in ("A", "AT", "GAA", "GAA" * 8):
            values = interaction_spacing_features(sequence)
            self.assertTrue(np.isfinite(values.as_array()).all())
            self.assertEqual(values.as_array().shape, (2,))

    def test_local_code_is_positive_for_gaa_like_site(self):
        gaa = physical_site_profile("GAA")
        ttt = physical_site_profile("TAT")
        self.assertGreater(float(gaa[0]), float(ttt[0]))

    def test_soft_sticker_field_is_bounded(self):
        values = soft_sticker_probability(np.asarray([0.0, 1.0, 10.0]))
        self.assertTrue(np.all(values >= 0.0))
        self.assertTrue(np.all(values <= 1.0))

    def test_feature_matrix_preserves_sequence_order(self):
        matrix = interaction_spacing_feature_matrix(["GAA", "TAT"])
        self.assertEqual(matrix.shape, (2, 2))
        self.assertGreater(matrix[0, 0], matrix[1, 0])


if __name__ == "__main__":
    unittest.main()
