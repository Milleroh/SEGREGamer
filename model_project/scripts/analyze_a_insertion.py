"""Analyze physical changes caused by the Fig. 4b/4d A variants.

The script treats the experimentally paired sequences as counterfactual
comparisons.  It never fits a label-derived context score.  For each parent
and variant it exports the frozen three physical features together with the
new contact-weighted descriptors and their within-family differences.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .physical_contact_features import physical_contact_features
from .physics import delta_eps, delta_stack, normalize_sequence, stack_mean


ROOT = Path(__file__).resolve().parents[2]
TRAIN_FILE = ROOT / "sequences_data_fig1_fig4b.csv"
FIG4D_FILE = ROOT / "sequences_data_fig4d_end.csv"
OUTPUT_DIR = ROOT / "model_project" / "outputs"


PAIR_SPECS = [
    # Fig. 4b: GAA7 and its adenine-insertion variants.
    ("Fig4b", "[GAA]7", "[GAA]7_mut1"),
    ("Fig4b", "[GAA]7", "[GAA]7_mut2"),
    ("Fig4b", "[GAA]7", "[GAA]7_mut3"),
    # Fig. 4d: wild-type sequences and engineered variants.
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut"),
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut2"),
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut3"),
    ("Fig4d", "NARS_M2", "NARS_M2_mut"),
    ("Fig4d", "NARS_M2", "NARS_M2_mut2"),
]


def _load_named_rows() -> dict[str, dict[str, object]]:
    train = pd.read_csv(TRAIN_FILE)
    fig4d = pd.read_csv(FIG4D_FILE)
    combined = pd.concat([train, fig4d], ignore_index=True)
    rows: dict[str, dict[str, object]] = {}
    for _, row in combined.iterrows():
        rows[str(row["Name"])] = row.to_dict()
    return rows


def _physical_row(name: str, row: dict[str, object], source: str) -> dict[str, object]:
    sequence = normalize_sequence(str(row["Sequence"]))
    contact = physical_contact_features(sequence)
    return {
        "source": source,
        "name": name,
        "sequence": sequence,
        "length": len(sequence),
        "label": row.get("Label"),
        "label_binary": row.get("Label_binary"),
        "delta_eps": delta_eps(sequence),
        "delta_stack": delta_stack(sequence),
        "stack_mean": stack_mean(sequence),
        **contact.as_dict(),
    }


def main() -> None:
    rows = _load_named_rows()
    sequence_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()

    for source, parent_name, variant_name in PAIR_SPECS:
        if parent_name not in rows or variant_name not in rows:
            raise KeyError(f"Missing pair: {parent_name} -> {variant_name}")
        parent = _physical_row(parent_name, rows[parent_name], source)
        variant = _physical_row(variant_name, rows[variant_name], source)
        for current in (parent, variant):
            key = (source, str(current["name"]))
            if key not in seen:
                sequence_rows.append(current)
                seen.add(key)

        pair = {
            "source": source,
            "parent": parent_name,
            "variant": variant_name,
            "parent_sequence": parent["sequence"],
            "variant_sequence": variant["sequence"],
            "parent_label": parent["label"],
            "variant_label": variant["label"],
            "length_change": int(variant["length"]) - int(parent["length"]),
        }
        for feature in (
            "delta_eps",
            "delta_stack",
            "stack_mean",
            "E_contact",
            "d_contact",
            "contact_enrichment",
            "site_support_total",
            "site_support_mean",
        ):
            pair[f"parent_{feature}"] = parent[feature]
            pair[f"variant_{feature}"] = variant[feature]
            pair[f"delta_{feature}"] = float(variant[feature]) - float(parent[feature])
        pair_rows.append(pair)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    sequence_path = OUTPUT_DIR / "fig4b_fig4d_physical_values.csv"
    pair_path = OUTPUT_DIR / "fig4b_fig4d_a_insertion_differences.csv"
    pd.DataFrame(sequence_rows).to_csv(sequence_path, index=False)
    pd.DataFrame(pair_rows).to_csv(pair_path, index=False)

    print(f"Wrote {sequence_path}")
    print(f"Wrote {pair_path}")
    print(pd.DataFrame(pair_rows)[
        [
            "source",
            "parent",
            "variant",
            "parent_label",
            "variant_label",
            "length_change",
            "delta_delta_eps",
            "delta_delta_stack",
            "delta_stack_mean",
            "delta_E_contact",
            "delta_d_contact",
            "delta_contact_enrichment",
        ]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
