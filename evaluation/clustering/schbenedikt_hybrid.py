# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-FileCopyrightText: 2026 Benedikt Schächner and SchBenedikt/face contributors
# SPDX-License-Identifier: AGPL-3.0-or-later AND MIT
"""Evaluation port of the current SchBenedikt/face hybrid grouping algorithm.

This module reproduces ``face_core.face_grouping.group_embeddings`` from the
MIT-licensed SchBenedikt/face project (v1.4.0-era hybrid grouper with blocked
centroid assignment, bounded-memory centroid merge and DBSCAN-style core
refinement).  It is used only by the evaluation suite to compare the current
Nextcloud Recognize PHP HDBSCAN core with the SchBenedikt/face grouping
behaviour on identical embeddings.  It is not used in production code.

The port omits optional user-feedback constraints (must-link/cannot-link),
which are not part of the dataset evaluation.  With no constraints supplied
the decisions and output are equivalent to the upstream implementation.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

DEFAULT_GROUPING_THRESHOLD = 0.35
DEFAULT_GROUPING_MARGIN = 0.04
MERGE_MARGIN = 0.05
MAX_MERGE_CLUSTERS = 12000
ASSIGNMENT_BLOCK_SIZE = 512
MERGE_BLOCK_VALUES = 8_000_000
DEFAULT_CORE_MIN_SIZE = 3

Cluster = list[tuple[str, np.ndarray]]


def normalise_embedding(embedding: Sequence[float] | np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(norm) or norm <= 1e-10:
        return np.zeros(vector.shape, dtype=np.float32)
    return vector / norm


def centroid_of(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    matrix = np.asarray(list(embeddings), dtype=np.float32)
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return normalise_embedding(matrix.mean(axis=0))


def _merge_close_clusters(
    members: list[Cluster],
    centroids: np.ndarray,
    threshold: float,
) -> list[Cluster]:
    count = len(members)
    if count < 2 or count > MAX_MERGE_CLUSTERS:
        return members
    merge_threshold = min(0.99, threshold + MERGE_MARGIN)
    block_size = max(1, min(count, MERGE_BLOCK_VALUES // max(1, count)))
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> bool:
        left_root, right_root = find(left), find(right)
        if left_root == right_root:
            return False
        if left_root < right_root:
            parent[right_root] = left_root
        else:
            parent[left_root] = right_root
        return True

    merged_any = False
    for start in range(0, count, block_size):
        stop = min(count, start + block_size)
        similarities = centroids[start:stop] @ centroids.T
        rows, cols = np.nonzero(similarities >= merge_threshold)
        for row_offset, column in zip(rows.tolist(), cols.tolist()):
            left = start + row_offset
            if left < column and union(left, column):
                merged_any = True
    if not merged_any:
        return members
    roots: dict[int, list[int]] = {}
    for index in range(count):
        roots.setdefault(find(index), []).append(index)
    if len(roots) == count:
        return members
    return [
        [member for index in indices for member in members[index]]
        for indices in roots.values()
    ]


def _assign_block(
    block_ids: Sequence[str],
    block_vectors: np.ndarray,
    members: list[Cluster],
    centroid_matrix: np.ndarray,
    sums: np.ndarray,
    centroid_count: int,
    threshold: float,
    margin: float,
) -> int:
    if centroid_count:
        existing_sims = block_vectors @ centroid_matrix[:centroid_count].T
    else:
        existing_sims = np.empty((len(block_ids), 0), dtype=np.float32)

    unmatched: list[int] = []
    touched: set[int] = set()
    for row_index in range(len(block_ids)):
        if centroid_count:
            similarities = existing_sims[row_index]
            if centroid_count == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                vector = block_vectors[row_index]
                members[best_index].append((block_ids[row_index], vector))
                sums[best_index] += vector
                touched.add(best_index)
                continue
        unmatched.append(row_index)

    for index in touched:
        centroid_matrix[index] = normalise_embedding(sums[index])
    if not unmatched:
        return centroid_count

    unmatched_vectors = block_vectors[unmatched]
    unmatched_norms = np.linalg.norm(unmatched_vectors, axis=1, keepdims=True)
    unmatched_units = unmatched_vectors / np.where(unmatched_norms > 0, unmatched_norms, 1.0)
    local_count = 0
    local_sums = np.zeros((len(unmatched), unmatched_units.shape[1]), dtype=np.float32)
    local_centroids = np.zeros((len(unmatched), unmatched_units.shape[1]), dtype=np.float32)
    local_members: list[list[int]] = []

    for local_index, row_index in enumerate(unmatched):
        vector = unmatched_units[local_index]
        if local_count:
            similarities = local_centroids[:local_count] @ vector
            if local_count == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                local_members[best_index].append(local_index)
                local_sums[best_index] += vector
                local_centroids[best_index] = normalise_embedding(local_sums[best_index])
                continue
        local_members.append([local_index])
        local_sums[local_count] = vector
        local_centroids[local_count] = vector
        local_count += 1

    for local_indices in local_members:
        new_members = [
            (block_ids[unmatched[local_index]], unmatched_vectors[local_index])
            for local_index in local_indices
        ]
        members.append(new_members)
        vector_sum = np.sum([vector for _, vector in new_members], axis=0, dtype=np.float32)
        sums[centroid_count] = vector_sum
        centroid_matrix[centroid_count] = normalise_embedding(vector_sum)
        centroid_count += 1
    return centroid_count


def _refine_small_clusters(
    members: list[Cluster],
    core_min_size: int,
    threshold: float,
    margin: float,
) -> list[Cluster]:
    if core_min_size <= 1 or len(members) < 2:
        return members
    core_indices = [index for index, cluster in enumerate(members) if len(cluster) >= core_min_size]
    small_indices = [index for index, cluster in enumerate(members) if len(cluster) < core_min_size]
    if not core_indices or not small_indices:
        return members

    core_centroids = np.stack(
        [centroid_of([vector for _, vector in members[index]]) for index in core_indices]
    ).astype(np.float32)

    changed = False
    for small_index in small_indices:
        remaining: Cluster = []
        for face_id, vector in members[small_index]:
            similarities = core_centroids @ vector
            if len(core_indices) == 1:
                best_index = 0
                best_similarity = float(similarities[0])
                second_similarity = -1.0
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
            unambiguous = (
                second_similarity < 0.0
                or (best_similarity - second_similarity) >= margin
            )
            if best_similarity >= threshold and unambiguous:
                members[core_indices[best_index]].append((face_id, vector))
                changed = True
            else:
                remaining.append((face_id, vector))
        members[small_index] = remaining

    if not changed:
        return members
    return [cluster for cluster in members if cluster]


def group_embeddings(
    face_ids: Sequence[str],
    embeddings: Sequence[np.ndarray] | np.ndarray,
    *,
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
) -> list[dict[str, Any]]:
    """Group unit-length embeddings exactly like SchBenedikt/face hybrid grouping."""
    if len(face_ids) != len(embeddings):
        raise ValueError("face_ids and embeddings must have the same length")
    items: Cluster = []
    for face_id, embedding in zip(face_ids, embeddings):
        vector = normalise_embedding(embedding)
        if not np.any(vector):
            continue
        items.append((str(face_id), vector))
    items.sort(key=lambda item: item[0])
    if not items:
        return []

    dimension = items[0][1].shape[0]
    face_count = len(items)
    centroid_matrix = np.zeros((face_count, dimension), dtype=np.float32)
    sums = np.zeros((face_count, dimension), dtype=np.float32)
    members: list[Cluster] = []
    centroid_count = 0

    block_size = max(1, ASSIGNMENT_BLOCK_SIZE)
    for start in range(0, face_count, block_size):
        stop = min(face_count, start + block_size)
        block_items = items[start:stop]
        block_ids = [face_id for face_id, _ in block_items]
        block_vectors = np.stack([vector for _, vector in block_items]).astype(np.float32)
        centroid_count = _assign_block(
            block_ids,
            block_vectors,
            members,
            centroid_matrix,
            sums,
            centroid_count,
            float(threshold),
            float(margin),
        )

    members = _merge_close_clusters(
        members, centroid_matrix[:centroid_count].copy(), float(threshold)
    )
    members = _refine_small_clusters(
        members, int(core_min_size), float(threshold), float(margin)
    )

    groups: list[dict[str, Any]] = []
    for cluster_members in members:
        centroid = centroid_of([vector for _, vector in cluster_members])
        similarities = [float(np.dot(vector, centroid)) for _, vector in cluster_members]
        groups.append(
            {
                "face_ids": [face_id for face_id, _ in cluster_members],
                "centroid": centroid,
                "mean_similarity": float(np.mean(similarities)) if similarities else 0.0,
                "min_similarity": float(np.min(similarities)) if similarities else 0.0,
            }
        )
    groups.sort(
        key=lambda group: (
            -len(group["face_ids"]),
            -group["mean_similarity"],
            group["face_ids"][0],
        )
    )
    return groups


def run_schbenedikt_hybrid(
    face_ids: Sequence[str],
    vectors: np.ndarray,
    *,
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
) -> dict[str, Any]:
    """Run the current SchBenedikt/face hybrid grouper and return labels."""
    matrix = np.asarray(vectors, dtype=np.float32)
    ids = [str(face_id) for face_id in face_ids]
    started = time.perf_counter()
    groups = group_embeddings(
        ids,
        matrix,
        threshold=float(threshold),
        margin=float(margin),
        core_min_size=int(core_min_size),
    )
    elapsed = time.perf_counter() - started
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    labels = [-1] * len(ids)
    clusters: list[list[int]] = []
    for cluster_id, group in enumerate(groups):
        indices = [index_by_id[str(face_id)] for face_id in group["face_ids"]]
        clusters.append(indices)
        for index in indices:
            labels[index] = cluster_id
    return {
        "labels": labels,
        "clusters": clusters,
        "groups": groups,
        "noise_count": sum(1 for label in labels if label == -1),
        "parameters": {
            "threshold": float(threshold),
            "margin": float(margin),
            "core_min_size": int(core_min_size),
            "merge_margin": MERGE_MARGIN,
        },
        "runtime": {"wall_seconds": elapsed},
        "kind": "evaluation_port_of_schbenedikt_hybrid_grouping",
        "implementation": "SchBenedikt/face face_core.face_grouping.group_embeddings (v1.4.0-era hybrid grouper)",
    }
