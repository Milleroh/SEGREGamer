"""Export the RAP physical changes for Fig. 4b/4d paired sequences."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .data import DATA_DIR, PROJECT_DIR
from .physical_contact_features import rap_contact_features
from .physics import delta_eps, delta_stack, normalize_sequence, stack_mean


OUTPUT_DIR = PROJECT_DIR / "outputs"
FIG4D_FILE = PROJECT_DIR.parent / "data_fig4d_end.csv"

PAIR_SPECS = [
    ("Fig4b", "[GAA]7", "[GAA]7_mut1"),
    ("Fig4b", "[GAA]7", "[GAA]7_mut2"),
    ("Fig4b", "[GAA]7", "[GAA]7_mut3"),
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut"),
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut2"),
    ("Fig4d", "hTERC_M2", "hTERC_M2_mut3"),
    ("Fig4d", "NARS_M2", "NARS_M2_mut"),
    ("Fig4d", "NARS_M2", "NARS_M2_mut2"),
]


def load_rows() -> dict[str, dict[str, object]]:
    train = pd.read_csv(DATA_DIR / "sequences_data_fig1_fig4b.csv")
    fig4d = pd.read_csv(FIG4D_FILE)
    combined = pd.concat([train, fig4d], ignore_index=True)
    return {
        str(row["Name"]): row.to_dict()
        for _, row in combined.iterrows()
    }


def physical_row(name: str, row: dict[str, object], source: str) -> dict[str, object]:
    sequence = normalize_sequence(str(row["Sequence"]))
    rap = rap_contact_features(sequence).as_dict()
    return {
        "source": source,
        "name": name,
        "sequence": sequence,
        "length": len(sequence),
        "label": row.get("Label"),
        "delta_eps": delta_eps(sequence),
        "delta_stack": delta_stack(sequence),
        "stack_mean": stack_mean(sequence),
        **rap,
    }


def main() -> None:
    rows = load_rows()
    sequence_rows: list[dict[str, object]] = []
    pair_rows: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    features = (
        "delta_eps",
        "delta_stack",
        "stack_mean",
        "rap_contact_energy",
        "rap_contact_mean",
        "contact_enrichment",
        "contact_distance",
        "contact_h",
        "contact_b",
        "contact_contrast",
        "contact_balance",
    )
    for source, parent_name, variant_name in PAIR_SPECS:
        parent = physical_row(parent_name, rows[parent_name], source)
        variant = physical_row(variant_name, rows[variant_name], source)
        for current in (parent, variant):
            key = (source, str(current["name"]))
            if key not in seen:
                sequence_rows.append(current)
                seen.add(key)
        pair: dict[str, object] = {
            "source": source,
            "parent": parent_name,
            "variant": variant_name,
            "parent_sequence": parent["sequence"],
            "variant_sequence": variant["sequence"],
            "parent_label": parent["label"],
            "variant_label": variant["label"],
            "length_change": int(variant["length"]) - int(parent["length"]),
        }
        for feature in features:
            pair[f"parent_{feature}"] = parent[feature]
            pair[f"variant_{feature}"] = variant[feature]
            pair[f"delta_{feature}"] = float(variant[feature]) - float(
                parent[feature]
            )
        pair_rows.append(pair)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sequence_rows).to_csv(
        OUTPUT_DIR / "fig4b_fig4d_rap_physical_values.csv",
        index=False,
    )
    pd.DataFrame(pair_rows).to_csv(
        OUTPUT_DIR / "fig4b_fig4d_rap_a_insertion_differences.csv",
        index=False,
    )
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
            "delta_rap_contact_energy",
            "delta_contact_enrichment",
            "delta_contact_h",
            "delta_contact_b",
            "delta_contact_contrast",
            "delta_contact_balance",
        ]
    ].to_string(index=False))


if __name__ == "__main__":
    main()
