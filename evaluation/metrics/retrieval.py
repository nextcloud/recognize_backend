# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Closed-set face retrieval metrics and embedding pair helpers."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def unit_vectors(vectors: np.ndarray) -> np.ndarray:
    """Return a float32 matrix of L2-normalised rows."""
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-10, norms, 1.0)
    return matrix / safe


def cosine_similarity_matrix(vectors: np.ndarray) -> np.ndarray:
    """Pairwise cosine similarity clipped to ``[-1, 1]``."""
    matrix = unit_vectors(vectors)
    similarities = matrix @ matrix.T
    return np.clip(similarities, -1.0, 1.0)


def pair_scores_from_vectors(
    vectors: np.ndarray,
    labels: Sequence[str],
    *,
    clip_negative_to_zero: bool = True,
) -> dict[str, Any]:
    """Return all upper-triangle pair labels and cosine scores.

    With ``clip_negative_to_zero=True`` (the historical evaluation convention)
    scores are clipped to ``[0, 1]`` before verification metrics are computed.
    """
    if len(labels) != len(vectors):
        raise ValueError("labels and vectors must have the same length")
    label_array = np.asarray([str(label) for label in labels])
    similarities = cosine_similarity_matrix(vectors)
    rows, cols = np.triu_indices(len(label_array), k=1)
    pair_scores = similarities[rows, cols]
    if clip_negative_to_zero:
        pair_scores = np.clip(pair_scores, 0.0, 1.0)
    same = label_array[rows] == label_array[cols]
    return {
        "labels": same.tolist(),
        "scores": pair_scores.astype(np.float64).tolist(),
        "same_pairs": int(np.count_nonzero(same)),
        "different_pairs": int(np.count_nonzero(~same)),
        "clip_negative_to_zero": bool(clip_negative_to_zero),
    }


def evaluate_retrieval(
    vectors: np.ndarray,
    labels: Sequence[str],
    *,
    item_ids: Sequence[str] | None = None,
    item_paths: Sequence[str] | None = None,
    top_k: int = 5,
    max_error_examples: int = 50,
) -> dict[str, Any]:
    """Evaluate closed-set Top-1/Top-K retrieval with self-query exclusion.

    Only queries whose identity has at least one other usable image are
    evaluated (matching the historical implementation).  When an image has
    several detections the caller is expected to pass one embedding per image
    (the largest detected face); this function does not drop ambiguous
    multiple-face images, the processing counters report them separately.
    """
    vectors_array = np.asarray(vectors, dtype=np.float32)
    if vectors_array.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    count = len(vectors_array)
    if len(labels) != count:
        raise ValueError("labels and vectors must have the same length")
    label_array = np.asarray([str(label) for label in labels])
    if item_ids is None:
        item_ids = [str(index) for index in range(count)]
    if item_paths is None:
        item_paths = list(item_ids)
    if len(item_ids) != count or len(item_paths) != count:
        raise ValueError("item_ids/item_paths must match vectors")
    if count < 2:
        return {
            "queries": 0,
            "top1": None,
            "top5": None,
            "top_k": int(top_k),
            "message": "Need at least two usable images.",
        }

    similarities = cosine_similarity_matrix(vectors_array)
    cluster_sizes: dict[str, int] = {}
    for label in label_array:
        cluster_sizes[label] = cluster_sizes.get(label, 0) + 1

    ranked_k = max(1, min(int(top_k), count - 1))
    queries = 0
    top1_hits = 0
    top5_hits = 0
    reciprocal_rank_sum = 0.0
    average_precision_sum = 0.0
    top1_errors: list[dict[str, Any]] = []
    per_identity: dict[str, dict[str, int]] = {}
    for label in sorted(cluster_sizes):
        per_identity[label] = {"queries": 0, "top1_hits": 0}

    for query_index in range(count):
        identity = str(label_array[query_index])
        if cluster_sizes[identity] < 2:
            continue
        queries += 1
        candidates = similarities[query_index].copy()
        candidates[query_index] = -np.inf
        # Deterministic ordering: descending score, then ascending index on ties.
        order = np.lexsort((np.arange(count), -candidates))
        ranked_indices = order[:ranked_k]
        ranked_labels = label_array[ranked_indices]
        top1_hit = bool(ranked_labels[0] == identity)
        top5_hit = bool(np.any(ranked_labels[: min(5, ranked_k)] == identity))
        top1_hits += int(top1_hit)
        top5_hits += int(top5_hit)
        per_identity[identity]["queries"] += 1
        per_identity[identity]["top1_hits"] += int(top1_hit)

        # Full ranking metrics over all other images.
        full_order = order[: count - 1]
        full_labels = label_array[full_order]
        relevant_positions = np.flatnonzero(full_labels == identity)
        if len(relevant_positions):
            reciprocal_rank_sum += 1.0 / float(relevant_positions[0] + 1)
            precision_sum = 0.0
            for rank_index, position in enumerate(relevant_positions, start=1):
                precision_sum += rank_index / float(position + 1)
            average_precision_sum += precision_sum / float(len(relevant_positions))

        if not top1_hit and len(top1_errors) < max_error_examples:
            same_indices = np.flatnonzero(label_array == identity)
            same_indices = same_indices[same_indices != query_index]
            best_same = float(np.max(similarities[query_index, same_indices]))
            top_index = int(ranked_indices[0])
            top1_errors.append(
                {
                    "query_id": str(item_ids[query_index]),
                    "query_path": str(item_paths[query_index]),
                    "true_identity": identity,
                    "top1_id": str(item_ids[top_index]),
                    "top1_path": str(item_paths[top_index]),
                    "top1_identity": str(ranked_labels[0]),
                    "top1_cosine": float(similarities[query_index, top_index]),
                    "best_same_identity_cosine": best_same,
                }
            )

    return {
        "usable_images": count,
        "identities": len(cluster_sizes),
        "queries": queries,
        "top_k": int(ranked_k),
        "top1": top1_hits / queries if queries else None,
        "top5": top5_hits / queries if queries else None,
        "top1_error_count": queries - top1_hits,
        "top5_error_count": queries - top5_hits,
        "mrr": reciprocal_rank_sum / queries if queries else None,
        "map": average_precision_sum / queries if queries else None,
        "top1_errors": top1_errors,
        "per_identity": per_identity,
    }
