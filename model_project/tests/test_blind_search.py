import unittest

import numpy as np
import pandas as pd

from scripts.blind_design_search import (
    fit_cluster_preprocessor,
    cluster_matrix,
)


class BlindClusterTransformTests(unittest.TestCase):
    def setUp(self) -> None:
        self.frame = pd.DataFrame(
            {
                "delta_eps": [6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                "delta_stack": [-4.0, -6.0, -8.0, -10.0, -12.0, -14.0],
                "stack_mean": [0.70, 0.78, 0.86, 0.94, 1.02, 1.10],
                "length": [6, 12, 24, 24, 48, 120],
            }
        )

    def test_training_transform_is_finite(self) -> None:
        preprocessor = fit_cluster_preprocessor(
            self.frame,
            winsor_fraction=0.15,
            length_weight=1.0,
        )
        transformed = preprocessor.transform(self.frame)
        self.assertEqual(transformed.shape, (6, 4))
        self.assertTrue(np.isfinite(transformed).all())

    def test_new_candidates_reuse_frozen_training_bounds(self) -> None:
        preprocessor = fit_cluster_preprocessor(
            self.frame,
            winsor_fraction=0.15,
            length_weight=1.0,
        )
        candidate = self.frame.iloc[[0]].copy()
        candidate.loc[:, "length"] = 10_000
        transformed = preprocessor.transform(candidate)
        expected = preprocessor.transform(
            pd.DataFrame(
                {
                    "delta_eps": [self.frame["delta_eps"].min()],
                    "delta_stack": [self.frame["delta_stack"].min()],
                    "stack_mean": [self.frame["stack_mean"].min()],
                    "length": [self.frame["length"].max()],
                }
            )
        )
        self.assertTrue(np.isfinite(transformed).all())
        self.assertTrue(np.allclose(transformed[:, 3], expected[:, 3]))

    def test_cluster_matrix_uses_log_length(self) -> None:
        transformed = cluster_matrix(self.frame)
        self.assertEqual(transformed[0, 3], np.log1p(6))
        self.assertEqual(transformed[-1, 3], np.log1p(120))


if __name__ == "__main__":
    unittest.main()
