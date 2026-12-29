# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Head-to-head face system comparison and per-identity grouping diagnostics.

The evaluation suite previously reported dataset-level retrieval, verification
and clustering metrics.  This module adds the missing error analysis: for
every ground-truth identity it counts how many predicted groups the identity
was split into and how many of its faces stayed ungrouped/noise.  That makes
failure modes such as "10 images of one person become 3 groups plus 2
unclustered faces" directly visible and comparable between systems.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any, Sequence

import numpy as np

from .metrics.clustering import clustering_metrics
from .metrics.retrieval import evaluate_retrieval
from .metrics.verification import evaluate_verification


def _is_noise(label: Any) -> bool:
    return label is None or label == -1 or label == "-1"


def _comb2(value: int) -> int:
    return value * (value - 1) // 2


def format_group_sizes(group_sizes: Sequence[int], noise_points: int = 0) -> str:
    """Return a compact human-readable group size string."""
    parts = [str(int(size)) for size in sorted(group_sizes, reverse=True)]
    if noise_points:
        parts.append(f"noise:{int(noise_points)}")
    return " + ".join(parts) if parts else "none"


def per_identity_grouping_diagnostics(
    true_labels: Sequence[Any],
    predicted_labels: Sequence[Any],
) -> dict[str, Any]:
    """Compute per-identity fragmentation/unclustered/false-merge diagnostics.

    Labels equal to ``-1``/``None`` are treated as ungrouped (noise).  All
    other labels are predicted cluster ids.
    """
    if len(true_labels) != len(predicted_labels):
        raise ValueError("true_labels and predicted_labels must have the same length")
    truths = [str(label) for label in true_labels]
    preds = list(predicted_labels)

    identity_indices: dict[str, list[int]] = defaultdict(list)
    for index, label in enumerate(truths):
        identity_indices[label].append(index)

    # Predicted clusters (non-noise) and their identity composition.
    cluster_members: dict[Any, list[int]] = defaultdict(list)
    for index, label in enumerate(preds):
        if not _is_noise(label):
            cluster_members[label].append(index)

    # False-merge clusters: predicted clusters containing >1 true identity.
    false_merge_clusters = 0
    false_merge_faces = 0
    false_merged_identities: set[str] = set()
    max_identities_in_cluster = 0
    for members in cluster_members.values():
        identities = {truths[index] for index in members}
        max_identities_in_cluster = max(max_identities_in_cluster, len(identities))
        if len(identities) > 1:
            false_merge_clusters += 1
            false_merge_faces += len(members)
            false_merged_identities.update(identities)

    rows: list[dict[str, Any]] = []
    for identity in sorted(identity_indices):
        indices = identity_indices[identity]
        faces = len(indices)
        group_counts: Counter[Any] = Counter()
        noise_points = 0
        correct_pairs = 0
        for index in indices:
            pred = preds[index]
            if _is_noise(pred):
                noise_points += 1
            else:
                group_counts[pred] += 1
        for count in group_counts.values():
            correct_pairs += _comb2(int(count))
        total_same_pairs = _comb2(faces)
        group_sizes = sorted((int(count) for count in group_counts.values()), reverse=True)
        groups_excluding_noise = len(group_sizes)
        largest_group = group_sizes[0] if group_sizes else 0
        isolated_faces = noise_points + sum(1 for size in group_sizes if size == 1)
        intact = groups_excluding_noise == 1 and noise_points == 0
        split_multiple_groups = groups_excluding_noise > 1
        has_noise = noise_points > 0
        rows.append(
            {
                "identity": identity,
                "faces": faces,
                "predicted_groups_excluding_noise": groups_excluding_noise,
                "noise_points": noise_points,
                "isolated_faces": isolated_faces,
                "largest_group": largest_group,
                "group_sizes": format_group_sizes(group_sizes, noise_points),
                "group_sizes_list": group_sizes,
                "correct_same_identity_pairs": correct_pairs,
                "total_same_identity_pairs": total_same_pairs,
                "identity_pairwise_recall": (
                    correct_pairs / total_same_pairs if total_same_pairs else None
                ),
                "intact_single_group": intact,
                "clean_single_group": intact and identity not in false_merged_identities,
                "in_false_merge_cluster": identity in false_merged_identities,
                "fragmented": not intact,
                "split_into_multiple_groups": split_multiple_groups,
                "has_ungrouped_faces": has_noise,
                "all_faces_ungrouped": noise_points == faces,
                "all_faces_isolated": isolated_faces == faces,
            }
        )

    total_identities = len(rows)
    intact_rows = [row for row in rows if row["intact_single_group"]]
    fragmented_rows = [row for row in rows if row["fragmented"]]
    split_rows = [row for row in rows if row["split_into_multiple_groups"]]
    noise_rows = [row for row in rows if row["has_ungrouped_faces"]]
    all_noise_rows = [row for row in rows if row["all_faces_ungrouped"]]
    clean_rows = [row for row in rows if row["clean_single_group"]]
    total_same_pairs = sum(row["total_same_identity_pairs"] for row in rows)
    correct_same_pairs = sum(row["correct_same_identity_pairs"] for row in rows)
    summary = {
        "points": len(truths),
        "identities": total_identities,
        "identities_intact_single_group": len(intact_rows),
        "identities_intact_single_group_rate": (
            len(intact_rows) / total_identities if total_identities else None
        ),
        "identities_clean_single_group": len(clean_rows),
        "identities_clean_single_group_rate": (
            len(clean_rows) / total_identities if total_identities else None
        ),
        "identities_fragmented": len(fragmented_rows),
        "identities_fragmented_rate": (
            len(fragmented_rows) / total_identities if total_identities else None
        ),
        "identities_split_into_multiple_groups": len(split_rows),
        "identities_with_ungrouped_faces": len(noise_rows),
        "identities_all_faces_ungrouped": len(all_noise_rows),
        "identities_in_false_merge_clusters": len(false_merged_identities),
        "faces_in_fragmented_identities": sum(row["faces"] for row in fragmented_rows),
        "faces_in_intact_identities": sum(row["faces"] for row in intact_rows),
        "same_identity_pairs_grouped_correctly": correct_same_pairs,
        "same_identity_pairs_total": total_same_pairs,
        "same_identity_pair_recall": (
            correct_same_pairs / total_same_pairs if total_same_pairs else None
        ),
        "false_merge_clusters": false_merge_clusters,
        "false_merge_faces": false_merge_faces,
        "false_merged_identities": len(false_merged_identities),
        "max_identities_in_one_predicted_cluster": max_identities_in_cluster,
        "predicted_clusters_excluding_noise": len(cluster_members),
        "noise_points": sum(row["noise_points"] for row in rows),
        "noise_rate": (
            sum(row["noise_points"] for row in rows) / len(truths) if truths else None
        ),
        "isolated_faces": sum(row["isolated_faces"] for row in rows),
    }
    return {"summary": summary, "per_identity": rows}


def evaluate_vector_system(
    vectors: np.ndarray,
    labels: Sequence[str],
    ids: Sequence[str],
    *,
    threshold: float = 0.4,
    include_curves: bool = True,
) -> dict[str, Any]:
    """Evaluate retrieval and all-pairs verification for one embedding set."""
    matrix = np.asarray(vectors, dtype=np.float32)
    label_list = [str(label) for label in labels]
    id_list = [str(item_id) for item_id in ids]
    n = len(matrix)
    if n != len(label_list) or n != len(id_list):
        raise ValueError("vectors, labels and ids must have the same length")
    retrieval = evaluate_retrieval(
        matrix,
        label_list,
        item_ids=id_list,
        item_paths=id_list,
        max_error_examples=25,
    )
    pair_labels: list[bool] = []
    pair_scores: list[float] = []
    pair_groups: list[str] = []
    if n >= 2:
        rows, cols = np.triu_indices(n, k=1)
        rectangular = matrix.astype(np.float64)
        norms = np.linalg.norm(rectangular, axis=1)
        safe = np.where(norms > 1e-12, norms, 1.0)
        unit = rectangular / safe[:, None]
        cosine = unit @ unit.T
        for row, col in zip(rows.tolist(), cols.tolist()):
            pair_labels.append(label_list[row] == label_list[col])
            pair_scores.append(float(np.clip(cosine[row, col], 0.0, 1.0)))
            pair_groups.append(
                "|".join(sorted((label_list[row], label_list[col])))
            )
    verification = evaluate_verification(
        pair_labels,
        pair_scores,
        thresholds=[0.1, 0.2, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9],
        include_curves=include_curves,
    )
    verification["balanced_accuracy_at_threshold"] = None
    sweep = verification.get("threshold_sweep") or []
    for row in sweep:
        if math.isclose(float(row.get("cosine_threshold", -1.0)), float(threshold)):
            tar = row.get("true_accept_rate")
            far = row.get("false_accept_rate")
            if tar is not None and far is not None:
                verification["balanced_accuracy_at_threshold"] = (tar + (1.0 - far)) / 2.0
            break
    return {
        "retrieval": retrieval,
        "verification": verification,
        "pair_labels": pair_labels,
        "pair_scores": pair_scores,
        "pair_groups": pair_groups,
        "threshold": float(threshold),
    }


def clustering_bundle(
    true_labels: Sequence[Any],
    predicted_labels: Sequence[Any],
) -> dict[str, Any]:
    """Combine dataset-level clustering metrics and per-identity diagnostics."""
    metrics = clustering_metrics(true_labels, predicted_labels)
    diagnostics = per_identity_grouping_diagnostics(true_labels, predicted_labels)
    return {"metrics": metrics, "diagnostics": diagnostics}
