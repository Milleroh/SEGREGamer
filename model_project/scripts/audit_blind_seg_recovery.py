"""Post-search audit of Seg1-Seg6 recovery.

This is deliberately separate from ``blind_design_search``.  It may read the
Fig4c file only after the blind candidate library and representatives have
already been generated.  Experimental labels are reported for comparison,
never used for ranking, clustering, or model selection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .data import load_seg_data, load_training_data
from .pipeline import OUTPUT_DIR, load_bundle
from .blind_design_search import (
    assign_clusters,
    fit_design_clusters,
    score_sequences,
    trimer_matrix,
)


def main() -> None:
    pool_path = OUTPUT_DIR / "blind_candidate_pool.csv"
    pool = pd.read_csv(pool_path)
    seg = load_seg_data()
    training = load_training_data()
    bundle = load_bundle()
    training_trimers = trimer_matrix(training["Sequence"].tolist())
    training_scored = score_sequences(
        bundle, training["Sequence"].tolist(), training_trimers, "training"
    )
    selection_path = OUTPUT_DIR / "blind_cluster_scheme_selection.csv"
    if selection_path.exists():
        selection = pd.read_csv(selection_path).iloc[0]
        winsor_fraction = float(selection["winsor_fraction"])
        length_weight = float(selection["length_weight"])
    else:
        winsor_fraction = 0.15
        length_weight = 1.0
    preprocessor, clusters, _ = fit_design_clusters(
        training_scored,
        winsor_fraction=winsor_fraction,
        length_weight=length_weight,
    )
    seg_scored = assign_clusters(
        score_sequences(bundle, seg["Sequence"].tolist(), training_trimers, "fig4c_audit"),
        preprocessor,
        clusters,
    )
    pool_transformed = preprocessor.transform(pool)
    seg_transformed = preprocessor.transform(seg_scored)

    rows: list[dict[str, object]] = []
    for _, row in seg.iterrows():
        sequence = row["Sequence"]
        scored_row = seg_scored.loc[seg_scored["Sequence"] == sequence].iloc[0]
        cluster = int(scored_row["design_cluster"])
        cluster_pool = pool.loc[pool["design_cluster"] == cluster].copy()
        cluster_indices = cluster_pool.index.to_numpy(dtype=int)
        seg_index = int(seg_scored.index[seg_scored["Sequence"] == sequence][0])
        physical_distances = np.linalg.norm(
            pool_transformed[cluster_indices] - seg_transformed[seg_index],
            axis=1,
        )
        nearest_index = int(np.argmin(physical_distances))
        nearest_row = cluster_pool.iloc[nearest_index]
        cluster_rank = int(
            (cluster_pool["cluster_distance"] < scored_row["cluster_distance"]).sum()
            + 1
        )
        exact = pool.loc[pool["Sequence"] == sequence].copy()
        hit = exact.sort_values("representative_score", ascending=False).iloc[0] if not exact.empty else None
        rows.append(
            {
                "Name": row["Name"],
                "Sequence": sequence,
                "experimental_label": row["Label"],
                "exactly_recovered": not exact.empty,
                "candidate_rank_in_stored_pool": (
                    int((pool["representative_score"] > hit["representative_score"]).sum() + 1)
                    if hit is not None else np.nan
                ),
                "candidate_rank_within_stored_cluster_pool_lower_bound": cluster_rank,
                "stored_cluster_pool_size": len(cluster_pool),
                "stored_pool_is_top_ranked_subset": True,
                "candidate_cluster": cluster,
                "seg_probability": scored_row["probability"],
                "seg_delta_eps": scored_row["delta_eps"],
                "seg_delta_stack": scored_row["delta_stack"],
                "seg_stack_mean": scored_row["stack_mean"],
                "seg_cluster_distance": scored_row["cluster_distance"],
                "nearest_stored_candidate_sequence": nearest_row["Sequence"],
                "nearest_stored_candidate_distance": float(physical_distances[nearest_index]),
                "nearest_stored_candidate_probability": nearest_row["probability"],
                "cluster_winsor_fraction": winsor_fraction,
                "cluster_length_weight": length_weight,
                "candidate_probability": hit["probability"] if hit is not None else np.nan,
                "note": (
                    "exact string present; label not used in search"
                    if hit is not None
                    else "exact string absent; rank is distance to blind physical cluster"
                ),
            }
        )
    output = pd.DataFrame(rows)
    output.to_csv(OUTPUT_DIR / "blind_seg_recovery_audit.csv", index=False)
    print(output.to_string(index=False))
    print(f"Saved {len(output)} rows to {OUTPUT_DIR / 'blind_seg_recovery_audit.csv'}")


if __name__ == "__main__":
    main()
