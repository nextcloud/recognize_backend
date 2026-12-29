# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Batch/incremental emulation of the Nextcloud Recognize clustering workflow.

The clustering engine itself is the real PHP ``HDBSCAN`` implementation in the
Nextcloud Recognize app, invoked through
:func:`evaluation.clustering.algorithms.recognize_hdbscan`.  This module
re-implements the surrounding orchestration of
``OCA\\Recognize\\Service\\FaceClusterAnalyzer::calculateClusters()`` for
evaluation only:

* deterministic fresh-detection batches;
* reference sampling of existing clusters using the production sample-size
  formula and batch budget cap;
* overlap voting of sampled reference detections to keep/rename/create/reject
  clusters;
* cumulative quality metrics after each batch.

Database mappers, user/ACL handling, the taskprocessing queue and the optional
per-detection distance threshold are intentionally not exercised.  Results are
reported as an *emulated integration harness* around the actual clustering
core, not as an end-to-end Nextcloud server test.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Sequence

import numpy as np

from ..metrics.clustering import clustering_metrics
from .algorithms import (
    RECOGNIZE_MAX_OVERLAP_NEW_CLUSTER,
    RECOGNIZE_MIN_OVERLAP_EXISTING_CLUSTER,
    RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
    RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
    recognize_hdbscan,
    recognize_min_cluster_size,
    recognize_min_sample_size,
    recognize_reference_sample_size,
)

RECOGNIZE_MIN_DATASET_SIZE = 120


def run_recognize_incremental(
    vectors: np.ndarray,
    true_labels: Sequence[str],
    *,
    batch_size: int = 120,
    seed: int = 2026,
    recognize_root: str | None = None,
    php_binary: str = "php",
    min_cluster_separation: float = RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
    max_edge_length: float = RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
    min_dataset_size: int = RECOGNIZE_MIN_DATASET_SIZE,
    max_overlap_new_cluster: float = RECOGNIZE_MAX_OVERLAP_NEW_CLUSTER,
    min_overlap_existing_cluster: float = RECOGNIZE_MIN_OVERLAP_EXISTING_CLUSTER,
    mode_name: str = "taskprocessing",
) -> dict[str, Any]:
    """Emulate Recognize's batch clustering with overlap voting using PHP HDBSCAN."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    labels = [str(label) for label in true_labels]
    if len(labels) != len(matrix):
        raise ValueError("true_labels and vectors must have the same length")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    n = len(matrix)
    if n < min_dataset_size:
        return {
            "status": "insufficient_dataset",
            "kind": "emulated_batch_incremental_voting_using_actual_php_hdbscan",
            "reason": (
                f"Recognize requires at least {min_dataset_size} detections; got {n}."
            ),
            "batch_size": int(batch_size),
            "seed": int(seed),
            "batches": [],
            "final_metrics": clustering_metrics(labels, [-1] * n) if n else {},
        }

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    assignments = np.full(n, -1, dtype=np.int64)
    processed = np.zeros(n, dtype=bool)
    cluster_members: dict[int, list[int]] = {}
    next_cluster_id = 0
    records: list[dict[str, Any]] = []
    linked_fresh_correct = 0
    linked_fresh_total = 0
    last_php_metadata: dict[str, Any] | None = None

    chunks = [order[start:start + batch_size] for start in range(0, n, batch_size)]
    for batch_index, chunk in enumerate(chunks, start=1):
        fresh = [int(index) for index in chunk]
        existing_ids = sorted(cluster_members)
        entry_majority: dict[int, str] = {}
        for cluster_id in existing_ids:
            member_labels = [labels[index] for index in cluster_members[cluster_id]]
            if member_labels:
                entry_majority[cluster_id] = Counter(member_labels).most_common(1)[0][0]
        sample_size = recognize_reference_sample_size(len(existing_ids), batch_size)
        sampled_entries: list[tuple[int, int]] = []
        max_votes_by_cluster: dict[int, int] = {}
        for cluster_id in existing_ids:
            members = sorted(cluster_members[cluster_id])
            take = min(sample_size, len(members))
            if take <= 0:
                max_votes_by_cluster[cluster_id] = 0
                continue
            chosen = rng.choice(np.asarray(members, dtype=np.int64), size=take, replace=False)
            chosen_list = [int(index) for index in chosen]
            for index in chosen_list:
                sampled_entries.append((index, cluster_id))
            max_votes_by_cluster[cluster_id] = len(chosen_list)
        sampled_cluster_ids = [cluster_id for _, cluster_id in sampled_entries]
        detections = fresh + [index for index, _ in sampled_entries]
        total_detections = len(detections)
        batch_record: dict[str, Any] = {
            "batch": len(records) + 1,
            "fresh": len(fresh),
            "existing_clusters_at_start": len(existing_ids),
            "reference_sample_size_per_cluster": int(sample_size),
            "sampled_reference_detections": len(sampled_entries),
            "php_input_detections": total_detections,
            "php_min_cluster_size": recognize_min_cluster_size(total_detections),
            "php_min_sample_size": recognize_min_sample_size(total_detections),
            "status": "completed",
        }
        if len(fresh) == 0 or total_detections < min_dataset_size:
            # Production returns false without marking fresh detections; for
            # evaluation we record them as unclustered/noise (-1).
            processed[fresh] = True
            batch_record["status"] = "skipped_below_min_dataset_size"
            batch_record["unclustered_fresh"] = len(fresh)
            batch_record["new_clusters"] = 0
            batch_record["clusters_linked_to_existing"] = 0
            batch_record["php_clusters"] = 0
            batch_record["overlap_skipped_clusters"] = 0
            batch_record["assigned_fresh"] = 0
            batch_record["linked_fresh_correct_identity"] = 0
            batch_record["linked_fresh_total"] = 0
            batch_record["php_runtime"] = {}
            batch_record.update(_cumulative_snapshot(labels, assignments, processed, records, batch_record))
            records.append(batch_record)
            continue

        hdbscan_result = recognize_hdbscan(
            matrix[detections],
            min_cluster_size=recognize_min_cluster_size(total_detections),
            min_sample_size=recognize_min_sample_size(total_detections),
            min_cluster_separation=min_cluster_separation,
            max_edge_length=max_edge_length,
            php_binary=php_binary,
            recognize_root=recognize_root,
        )
        last_php_metadata = hdbscan_result.get("implementation")
        local_labels = hdbscan_result["labels"]
        cluster_groups: dict[int, list[int]] = {}
        for local_index, label in enumerate(local_labels):
            if label >= 0:
                cluster_groups.setdefault(int(label), []).append(local_index)
        batch_record["php_clusters"] = len(cluster_groups)
        batch_record["php_runtime"] = hdbscan_result.get("runtime", {})
        fresh_assigned = 0
        new_clusters_created = 0
        clusters_linked_existing = 0
        overlap_skipped_clusters = 0
        skipped_fresh = 0
        batch_linked_total = 0
        batch_linked_correct = 0

        local_to_final: dict[int, int | None] = {}
        for local_cluster_id in sorted(cluster_groups):
            member_local = cluster_groups[local_cluster_id]
            votes: list[int] = []
            for local_index in member_local:
                if local_index >= len(fresh):
                    votes.append(sampled_cluster_ids[local_index - len(fresh)])
            target_id: int | None = None
            action = "new"
            if votes:
                counts = Counter(votes)
                # Deterministic tie-break: highest count, then smallest cluster id.
                old_cluster_id = sorted(counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
                maximum = counts[old_cluster_id]
                denominator = max_votes_by_cluster.get(old_cluster_id, 0)
                overlap = (maximum / denominator) if denominator else 0.0
                if overlap > min_overlap_existing_cluster:
                    target_id = old_cluster_id
                    action = "existing"
                elif overlap < max_overlap_new_cluster:
                    action = "new"
                else:
                    action = "skipped_overlap"
            if action == "existing":
                assert target_id is not None
                clusters_linked_existing += 1
            elif action == "new":
                target_id = next_cluster_id
                next_cluster_id += 1
                new_clusters_created += 1
            else:
                target_id = None
                overlap_skipped_clusters += 1
            local_to_final[local_cluster_id] = target_id
            for local_index in member_local:
                if local_index >= len(fresh):
                    continue
                original_index = detections[local_index]
                if target_id is None:
                    skipped_fresh += 1
                    continue
                assignments[original_index] = int(target_id)
                cluster_members.setdefault(int(target_id), []).append(original_index)
                fresh_assigned += 1
                if action == "existing":
                    batch_linked_total += 1
                    if entry_majority.get(int(target_id)) == labels[original_index]:
                        batch_linked_correct += 1

        processed[fresh] = True
        unclustered_fresh = len(fresh) - fresh_assigned
        linked_fresh_correct += batch_linked_correct
        linked_fresh_total += batch_linked_total
        batch_record.update(
            {
                "new_clusters": new_clusters_created,
                "clusters_linked_to_existing": clusters_linked_existing,
                "overlap_skipped_clusters": overlap_skipped_clusters,
                "assigned_fresh": fresh_assigned,
                "unclustered_fresh": unclustered_fresh,
                "skipped_overlap_fresh": skipped_fresh,
                "linked_fresh_total": batch_linked_total,
                "linked_fresh_correct_identity": batch_linked_correct,
                "local_cluster_to_final_cluster": {
                    str(key): value for key, value in local_to_final.items()
                },
            }
        )
        batch_record.update(_cumulative_snapshot(labels, assignments, processed, records, batch_record))
        records.append(batch_record)

    final_metrics = clustering_metrics(labels, assignments.tolist())
    return {
        "status": "completed",
        "kind": "emulated_batch_incremental_voting_using_actual_php_hdbscan",
        "implementation": "Nextcloud Recognize PHP HDBSCAN core + emulated FaceClusterAnalyzer orchestration",
        "mode": mode_name,
        "parameters": {
            "batch_size": int(batch_size),
            "seed": int(seed),
            "min_cluster_separation": float(min_cluster_separation),
            "max_edge_length": float(max_edge_length),
            "min_dataset_size": int(min_dataset_size),
            "max_overlap_new_cluster": float(max_overlap_new_cluster),
            "min_overlap_existing_cluster": float(min_overlap_existing_cluster),
        },
        "batches": records,
        "final_metrics": final_metrics,
        "final_cluster_count": len(cluster_members),
        "final_noise_count": int(np.sum(assignments == -1)),
        "linked_fresh_total": int(linked_fresh_total),
        "linked_fresh_correct_identity": int(linked_fresh_correct),
        "linked_fresh_correct_identity_rate": (
            linked_fresh_correct / linked_fresh_total if linked_fresh_total else None
        ),
        "final_assignments": assignments.tolist(),
        "recognize_php_metadata": last_php_metadata,
        "caveats": [
            "Database mappers, taskprocessing queue, user/ACL scoping and per-detection distance thresholds are not exercised.",
            "Fresh detections are supplied as a deterministic permutation in fixed-size batches to make the evaluation reproducible.",
            "Noise/unclustered detections are scored as singletons in the partition metrics.",
        ],
    }


def _cumulative_snapshot(
    labels: Sequence[str],
    assignments: np.ndarray,
    processed: np.ndarray,
    prior_records: Sequence[dict[str, Any]],
    batch_record: dict[str, Any],
) -> dict[str, Any]:
    processed_indices = np.flatnonzero(processed)
    true_processed = [labels[int(index)] for index in processed_indices]
    pred_processed = [int(assignments[int(index)]) for index in processed_indices]
    metrics = clustering_metrics(true_processed, pred_processed)
    previous_processed = prior_records[-1]["processed_points"] if prior_records else 0
    return {
        "processed_points": int(len(processed_indices)),
        "newly_processed_points": int(len(processed_indices) - previous_processed),
        "cumulative_pairwise_precision": metrics.get("pairwise_precision"),
        "cumulative_pairwise_recall": metrics.get("pairwise_recall"),
        "cumulative_pairwise_f1": metrics.get("pairwise_f1"),
        "cumulative_noise_rate": metrics.get("noise_rate"),
        "cumulative_noise_points": metrics.get("noise_points"),
        "cumulative_predicted_clusters_excluding_noise": metrics.get(
            "predicted_clusters_excluding_noise"
        ),
        "cumulative_bcubed_f1": metrics.get("bcubed_f1"),
        "cumulative_v_measure": metrics.get("v_measure"),
        "cumulative_ari": metrics.get("ari"),
    }
