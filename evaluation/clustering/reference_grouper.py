# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reference centroid-grouper algorithm from SchBenedikt/face v1.2.0.

This is a faithful port of ``face_grouping.py`` at tag ``v1.2.0`` used only
as an experimental alternative algorithm for comparison.  It is not part of
Nextcloud Recognize production code and is clearly labelled as experimental
in evaluation reports.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

MAX_MERGE_CLUSTERS = 300
MERGE_MARGIN = 0.05
DEFAULT_GROUPING_THRESHOLD = 0.35
DEFAULT_GROUPING_MARGIN = 0.04


def normalise_embedding(embedding: Any) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(vector))
    if norm <= 1e-10:
        return vector
    return vector / norm


def centroid_of(embeddings: Sequence[np.ndarray]) -> np.ndarray:
    matrix = np.asarray(list(embeddings), dtype=np.float32)
    if matrix.size == 0:
        return np.zeros(0, dtype=np.float32)
    return normalise_embedding(matrix.mean(axis=0))


def _merge_close_clusters(
    members: list[list[tuple[str, np.ndarray]]],
    centroids: np.ndarray,
    threshold: float,
) -> list[list[tuple[str, np.ndarray]]]:
    count = len(members)
    if count < 2 or count > MAX_MERGE_CLUSTERS:
        return members
    similarities = centroids @ centroids.T
    parent = list(range(count))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    merge_threshold = min(0.99, threshold + MERGE_MARGIN)
    for left in range(count):
        for right in range(left + 1, count):
            if similarities[left, right] >= merge_threshold:
                union(left, right)
    roots: dict[int, list[int]] = {}
    for index in range(count):
        roots.setdefault(find(index), []).append(index)
    if len(roots) == count:
        return members
    return [
        [member for index in indices for member in members[index]]
        for indices in roots.values()
    ]


def group_embeddings(
    face_ids: Sequence[str],
    embeddings: Sequence[np.ndarray],
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
) -> list[dict[str, Any]]:
    """Port of ``face_grouping.group_embeddings`` from v1.2.0."""
    if len(face_ids) != len(embeddings):
        raise ValueError("face_ids and embeddings must have the same length")
    items: list[tuple[str, np.ndarray]] = []
    for face_id, embedding in zip(face_ids, embeddings):
        vector = normalise_embedding(embedding)
        if not np.any(vector):
            continue
        items.append((str(face_id), vector))
    items.sort(key=lambda item: item[0])
    if not items:
        return []

    dimension = items[0][1].shape[0]
    max_clusters = len(items)
    centroids = np.zeros((max_clusters, dimension), dtype=np.float32)
    sums = np.zeros((max_clusters, dimension), dtype=np.float32)
    members: list[list[tuple[str, np.ndarray]]] = []
    cluster_count = 0

    for face_id, vector in items:
        best_index = -1
        best_similarity = -1.0
        second_similarity = -1.0
        if cluster_count:
            similarities = centroids[:cluster_count] @ vector
            if cluster_count == 1:
                best_index = 0
                best_similarity = float(similarities[0])
            else:
                top_two = np.argpartition(similarities, -2)[-2:]
                first, second = int(top_two[0]), int(top_two[1])
                if similarities[first] < similarities[second]:
                    first, second = second, first
                best_index = first
                best_similarity = float(similarities[first])
                second_similarity = float(similarities[second])
        unambiguous = (
            second_similarity < 0.0 or (best_similarity - second_similarity) >= margin
        )
        if best_index >= 0 and best_similarity >= threshold and unambiguous:
            members[best_index].append((face_id, vector))
            sums[best_index] += vector
            centroids[best_index] = normalise_embedding(sums[best_index])
        else:
            members.append([(face_id, vector)])
            sums[cluster_count] = vector
            centroids[cluster_count] = vector
            cluster_count += 1

    members = _merge_close_clusters(members, centroids[:cluster_count].copy(), threshold)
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
