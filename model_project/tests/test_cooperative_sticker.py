import unittest

import numpy as np

from scripts.cooperative_sticker import (
    BOND_SUPPORT,
    COOPERATIVE_FEATURE_NAMES,
    cooperative_feature_vector,
    cooperative_sticker_features,
    dimer_physics_rows,
    local_sticker_profile,
)


class CooperativeStickerTests(unittest.TestCase):
    def test_dimer_table_is_complete_and_label_independent(self):
        rows = dimer_physics_rows()
        self.assertEqual(len(rows), 16)
        self.assertEqual({row["dimer"] for row in rows}, set(BOND_SUPPORT))
        self.assertNotIn("label", rows[0])

    def test_unfavorable_signed_contrast_is_not_promoted(self):
        self.assertGreater(BOND_SUPPORT["GA"], 0.0)
        self.assertEqual(BOND_SUPPORT["AT"], 0.0)
        self.assertEqual(BOND_SUPPORT["GT"], 0.0)
        self.assertEqual(BOND_SUPPORT["TT"], 0.0)

    def test_site_score_requires_both_neighboring_bonds(self):
        self.assertGreater(local_sticker_profile("GAA")[0], 0.0)
        self.assertGreater(local_sticker_profile("AGA")[0], 0.0)
        self.assertGreater(local_sticker_profile("AAG")[0], 0.0)
        self.assertEqual(local_sticker_profile("AAT")[0], 0.0)

    def test_repeat_length_increases_extensive_physical_totals(self):
        totals = []
        pair_contacts = []
        effective_counts = []
        for repeats in (1, 2, 4, 8, 16):
            features = cooperative_sticker_features("TTAGAA" * repeats)
            totals.append(features.sticker_total)
            pair_contacts.append(features.pair_contact)
            effective_counts.append(features.effective_sticker_count)
        self.assertTrue(np.all(np.diff(totals) > 0))
        self.assertTrue(np.all(np.diff(pair_contacts) > 0))
        self.assertTrue(np.all(np.diff(effective_counts) > 0))

    def test_no_explicit_sequence_length_feature(self):
        self.assertNotIn("sequence_length", COOPERATIVE_FEATURE_NAMES)
        self.assertNotIn("seq_length", COOPERATIVE_FEATURE_NAMES)

    def test_feature_vector_is_finite_for_short_and_long_sequences(self):
        for sequence in ("A", "AT", "GAA", "TTAGAA" * 16):
            values = cooperative_feature_vector(sequence)
            self.assertEqual(values.shape, (7,))
            self.assertTrue(np.isfinite(values).all())

    def test_contact_enrichment_responds_to_order(self):
        clustered = cooperative_sticker_features("GAAGAAGAATTTTT")
        dispersed = cooperative_sticker_features("GAATTGAATTGAA")
        self.assertNotAlmostEqual(
            clustered.contact_enrichment,
            dispersed.contact_enrichment,
        )


if __name__ == "__main__":
    unittest.main()
