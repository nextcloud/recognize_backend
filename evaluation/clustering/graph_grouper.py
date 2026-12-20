# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Experimental kNN graph grouper for large face collections.

The production Recognize grouping path (PHP HDBSCAN plus repeated batches)
fragments identities at scale: greedy centroid assignment creates duplicate
clusters, the minimum cluster size grows with the library and the single pass
times out at 100k faces.  This module implements an alternative, clearly
labelled experimental grouping method for evaluation:

1. Normalise face embeddings.
2. Find each face's exact top-``k`` cosine neighbours (blocked matrix
   multiplication; no approximations).
3. Keep edges whose cosine similarity is at least ``threshold``.
4. Group connected components.  Components smaller than ``core_min_size``
   are marked as noise (ungrouped) instead of becoming separate tiny groups.

The design avoids the two failure modes that produce extra groups:

* there is no per-library minimum cluster size and no greedy centroid drift,
  so a large identity is not split into duplicate clusters; and
* a strict similarity threshold on unweighted kNN edges keeps chaining under
  control, and ambiguous faces stay ungrouped instead of being forced into a
  wrong group.

It is used only by the evaluation suite; it is not production code.
"""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np

DEFAULT_K = 10
DEFAULT_THRESHOLD = 0.45
DEFAULT_CORE_MIN_SIZE = 5
DEFAULT_BLOCK_SIZE = 1000


def _normalise(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    safe = np.where(norms > 1e-10, norms, 1.0)
    return array / safe


def top_k_neighbors(
    vectors: np.ndarray,
    *,
    k: int = DEFAULT_K,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact top-``k`` cosine neighbour indices and similarities.

    Self matches are excluded.  ``indices`` has shape ``(n, k)`` (clamped to
    ``n - 1``) and ``similarities`` the matching cosine values.
    """
    matrix = _normalise(vectors)
    n = len(matrix)
    if n == 0:
        return np.zeros((0, 0), dtype=np.int32), np.zeros((0, 0), dtype=np.float32)
    k_eff = max(1, min(int(k), n - 1))
    indices = np.empty((n, k_eff), dtype=np.int32)
    similarities = np.empty((n, k_eff), dtype=np.float32)
    step = max(1, int(block_size))
    for start in range(0, n, step):
        stop = min(n, start + step)
        block = matrix[start:stop] @ matrix.T
        rows = np.arange(stop - start)
        block[rows, start + rows] = -2.0
        if k_eff >= n - 1:
            order = np.argsort(-block, axis=1)[:, :k_eff]
            indices[start:stop] = order.astype(np.int32)
            similarities[start:stop] = np.take_along_axis(block, order, axis=1)
            continue
        part = np.argpartition(block, -k_eff, axis=1)[:, -k_eff:]
        values = np.take_along_axis(block, part, axis=1)
        order = np.argsort(-values, axis=1)
        indices[start:stop] = np.take_along_axis(part, order, axis=1).astype(np.int32)
        similarities[start:stop] = np.take_along_axis(values, order, axis=1)
    return indices, similarities


def labels_from_neighbors(
    indices: np.ndarray,
    similarities: np.ndarray,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
) -> dict[str, Any]:
    """Build the kNN graph, find components and mark tiny components as noise."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(indices)
    if n == 0:
        return {"labels": [], "clusters": [], "components": 0, "edges": 0}
    k_eff = indices.shape[1]
    rows = np.repeat(np.arange(n, dtype=np.int32), k_eff)
    cols = indices.reshape(-1)
    valid = similarities.reshape(-1) >= float(threshold)
    edge_count = int(valid.sum())
    adjacency = csr_matrix(
        (np.ones(edge_count, dtype=np.int8), (rows[valid], cols[valid])),
        shape=(n, n),
    )
    component_count, component_labels = connected_components(adjacency, directed=False)
    sizes = np.bincount(component_labels, minlength=component_count)
    min_size = max(1, int(core_min_size))
    keep = sizes[component_labels] >= min_size
    labels = np.where(keep, component_labels, -1).astype(int)
    clusters_by_component: dict[int, list[int]] = {}
    for index, label in enumerate(labels.tolist()):
        if label >= 0:
            clusters_by_component.setdefault(int(label), []).append(index)
    clusters = [clusters_by_component[key] for key in sorted(clusters_by_component)]
    return {
        "labels": labels.tolist(),
        "clusters": clusters,
        "components": int(component_count),
        "edges": edge_count,
        "noise_count": int((~keep).sum()),
        "kept_components": len(clusters),
    }


def run_knn_graph_grouper(
    face_ids: Sequence[str],
    vectors: np.ndarray,
    *,
    k: int = DEFAULT_K,
    threshold: float = DEFAULT_THRESHOLD,
    core_min_size: int = DEFAULT_CORE_MIN_SIZE,
    block_size: int = DEFAULT_BLOCK_SIZE,
    precomputed_neighbors: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run the experimental kNN graph grouper and return labels and metadata."""
    if len(face_ids) != len(vectors):
        raise ValueError("face_ids and vectors must have the same length")
    started = time.perf_counter()
    if precomputed_neighbors is None:
        indices, similarities = top_k_neighbors(vectors, k=k, block_size=block_size)
    else:
        indices, similarities = precomputed_neighbors
        if len(indices) != len(vectors):
            raise ValueError("precomputed neighbor matrix does not match vectors")
    neighbor_seconds = time.perf_counter() - started
    grouped = labels_from_neighbors(
        indices, similarities, threshold=threshold, core_min_size=core_min_size
    )
    elapsed = time.perf_counter() - started
    return {
        "labels": grouped["labels"],
        "clusters": grouped["clusters"],
        "noise_count": grouped["noise_count"],
        "parameters": {
            "k": int(k),
            "threshold": float(threshold),
            "core_min_size": int(core_min_size),
            "neighbor_block_size": int(block_size),
        },
        "graph": {
            "directed_edges_kept": grouped["edges"],
            "connected_components": grouped["components"],
            "kept_components": grouped.get("kept_components"),
        },
        "runtime": {
            "wall_seconds": elapsed,
            "neighbor_search_seconds": neighbor_seconds,
        },
        "kind": "experimental_knn_graph_grouper",
        "implementation": "Exact top-k cosine neighbor graph + connected components",
    }
