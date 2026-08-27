import unittest

import numpy as np

from scripts.cooperative_sticker_audit import length_model_inputs
from scripts.data import load_training_data


class CooperativeStickerAuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.training = load_training_data()
        cls.inputs = length_model_inputs(cls.training)

    def test_length_only_is_audit_not_primary_model(self):
        self.assertEqual(
            self.inputs["length_only_audit"].shape,
            (len(self.training), 1),
        )

    def test_explicit_length_adds_exactly_one_column(self):
        extensive = self.inputs["extensive_physics"]
        with_length = self.inputs[
            "extensive_physics_plus_length_audit"
        ]
        self.assertEqual(with_length.shape[1], extensive.shape[1] + 1)
        np.testing.assert_array_equal(
            with_length[:, -1],
            self.training["Sequence"].str.len().to_numpy(),
        )

    def test_intensive_physics_is_finite(self):
        intensive = self.inputs["intensive_physics_audit"]
        self.assertEqual(intensive.shape, (len(self.training), 3))
        self.assertTrue(np.isfinite(intensive).all())


if __name__ == "__main__":
    unittest.main()
