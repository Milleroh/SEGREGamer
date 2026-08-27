import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from scripts.pipeline import load_bundle
from scripts.select_external_sequences import (
    _read_external,
    score_external_table,
    parse_args,
    select_sequences,
    select_three_mechanistic_clues_panel,
)


class ExternalSequenceSelectionTests(unittest.TestCase):
    def _frame(self) -> pd.DataFrame:
        rows = []
        for index, (probability, branches, uncertainty) in enumerate([
            (0.95, [0.9, 0.9, 0.9, 0.9], 0.01),
            (0.85, [0.8, 0.8, 0.8, 0.8], 0.02),
            (0.75, [0.7, 0.7, 0.7, 0.7], 0.03),
            (0.65, [0.6, 0.6, 0.6, 0.6], 0.04),
            (0.55, [0.55, 0.55, 0.55, 0.55], 0.05),
            (0.10, [0.1, 0.1, 0.1, 0.1], 0.01),
            (0.60, [0.7, 0.7, 0.4, 0.7], 0.01),
        ]):
            rows.append(
                {
                    "Sequence": "ACGT" * (5 + index),
                    "probability": probability,
                    "uncertainty": uncertainty,
                    "high_core_shell_score": probability,
                    "low_single_phase_score": 1 - probability,
                    "physics_probability": branches[0],
                    "grammar_probability": branches[1],
                    "markov_probability": branches[2],
                    "residual_context_probability": branches[3],
                    "acceptable": True,
                    "in_physics_distribution": True,
                    "max_homopolymer_run": 1,
                }
            )
        return pd.DataFrame(rows)

    def test_default_selects_five_consensus_sequences(self) -> None:
        selected, screening = select_sequences(self._frame())
        self.assertEqual(
            selected["Sequence"].tolist(),
            ["ACGT" * n for n in (5, 6, 7, 8, 9)],
        )
        self.assertNotIn("Name", selected.columns)
        self.assertFalse(bool(screening.loc[screening["probability"] == 0.10, "selected"].iloc[0]))

    def test_optional_control_adds_strict_negative_sequence(self) -> None:
        selected, _ = select_sequences(self._frame(), include_negative_control=True)
        self.assertEqual(selected.iloc[-1]["Sequence"], "ACGT" * 10)
        self.assertEqual(selected.iloc[-1]["selection_role"], "negative_control")

    def test_external_reader_normalizes_rna_and_rejects_normalized_duplicates(self) -> None:
        rna_sequence = "GAGAACGGAAAGUAGUAGAAUAC"
        dna_sequence = "GAGAACGGAAAGTAGTAGAATAC"
        with TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "external.csv"
            pd.DataFrame({"Sequence": [rna_sequence]}).to_csv(path, index=False)
            normalized = _read_external(path)
            self.assertEqual(normalized.loc[0, "Sequence"], dna_sequence)

            pd.DataFrame({"Sequence": [rna_sequence, dna_sequence]}).to_csv(
                path, index=False
            )
            with self.assertRaisesRegex(ValueError, "duplicated normalized"):
                _read_external(path)

    def test_external_scoring_accepts_rna_sequence(self) -> None:
        bundle = load_bundle()
        scored = score_external_table(
            pd.DataFrame(
                {
                    "sequence_index": [1],
                    "Sequence": ["GAGAACGGAAAGUAGUAGAAUAC"],
                }
            ),
            bundle,
        )
        self.assertEqual(scored.loc[0, "Sequence"], "GAGAACGGAAAGTAGTAGAATAC")

    def test_external_scoring_rejects_training_overlap(self) -> None:
        bundle = load_bundle()
        with self.assertRaisesRegex(ValueError, "frozen training set"):
            score_external_table(
                pd.DataFrame(
                    {
                        "sequence_index": [1],
                        "Sequence": [bundle["training_sequences"][0]],
                    }
                ),
                bundle,
            )

    def test_default_strategy_is_three_mechanistic_clues(self) -> None:
        with patch("sys.argv", ["select_external_sequences"]):
            self.assertEqual(
                parse_args().selection_strategy,
                "three_mechanistic_clues",
            )

    def test_three_mechanistic_clues_returns_two_disjoint_sequences_per_clue(self) -> None:
        project_dir = Path(__file__).resolve().parents[1]
        input_path = project_dir / "data" / "seg1_6_hterc_nars_selected.csv"
        bundle = load_bundle()
        scored = score_external_table(_read_external(input_path), bundle)
        selected, screening, pair_audit, metadata = select_three_mechanistic_clues_panel(
            scored, bundle
        )

        self.assertEqual(len(selected), 6)
        self.assertEqual(
            selected["clue_name"].value_counts().to_dict(),
            {
                "Heterotypic drive axis": 2,
                "Homotypic stacking axis": 2,
                "Second-order Markov context axis": 2,
            },
        )
        self.assertEqual(selected["Sequence"].nunique(), 6)
        self.assertTrue(selected["selected"].all())
        self.assertEqual(int(screening["selected"].sum()), 6)
        self.assertTrue(
            (
                selected["length"].astype(int)
                == selected["Sequence"].str.len()
            ).all()
        )
        self.assertEqual(metadata["frozen_model"], "physics_markov_rf")
        self.assertEqual(
            set(metadata["feature_importance"]),
            {"delta_eps", "delta_stack", "stack_mean", "C_markov"},
        )

        observed_pairs = {
            pair_id: set(group["sequence_index"].astype(int))
            for pair_id, group in selected.groupby("pair_id")
        }
        self.assertEqual(
            set(observed_pairs),
            {"HETEROTYPIC", "HOMOTYPIC", "MARKOV_CONTEXT"},
        )
        self.assertTrue(all(len(indices) == 2 for indices in observed_pairs.values()))
        self.assertEqual(len(set().union(*observed_pairs.values())), 6)

        self.assertEqual(len(pair_audit), 3)
        for pair in pair_audit:
            self.assertGreaterEqual(
                float(pair["target_difference_normalized"]),
                float(metadata["target_min_iqr"]),
            )
            self.assertLessEqual(
                float(pair["max_control_difference_normalized"]),
                float(metadata["control_max_iqr"]),
            )
            self.assertGreater(float(pair["pair_utility"]), 0.0)
            self.assertEqual(
                set(pair["control_columns"]),
                {
                    "heterotypic_drive",
                    "homotypic_drive",
                    "stack_mean",
                    "C_markov",
                }
                - {str(pair["target_column"])},
            )

        # PSS/PWW may still be present in the generic scorer output, but it is
        # absent from the three-clue selection controls and pair rationale.
        self.assertFalse(
            selected["pair_control_features"].str.contains("P_SS|P_WW|length").any()
        )


if __name__ == "__main__":
    unittest.main()
