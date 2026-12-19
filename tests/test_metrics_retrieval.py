# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics.retrieval import (
    cosine_similarity_matrix,
    evaluate_retrieval,
    pair_scores_from_vectors,
    unit_vectors,
)


def test_self_exclusion_and_retrieval_metrics():
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.99, 0.01],
            [0.98, 0.02],
            [0.0, 1.0],
            [0.01, 0.99],
        ],
        dtype=np.float32,
    )
    labels = ["a", "a", "a", "b", "b"]
    ids = ["a1", "a2", "a3", "b1", "b2"]
    result = evaluate_retrieval(vectors, labels, item_ids=ids, top_k=5)
    assert result["usable_images"] == 5
    assert result["identities"] == 2
    assert result["queries"] == 5
    assert result["top1"] == pytest.approx(1.0)
    assert result["top5"] == pytest.approx(1.0)
    assert result["mrr"] == pytest.approx(1.0)
    assert result["map"] == pytest.approx(1.0)
    assert result["top1_error_count"] == 0
    assert result["per_identity"]["a"] == {"queries": 3, "top1_hits": 3}
    # No query can retrieve itself among its top candidates.
    assert result["top1_errors"] == []


def test_singleton_identity_is_not_queried():
    vectors = np.asarray([[1.0, 0.0], [0.9, 0.1], [0.0, 1.0]], dtype=np.float32)
    labels = ["a", "a", "unique"]
    result = evaluate_retrieval(vectors, labels, top_k=1)
    assert result["queries"] == 2
    assert result["per_identity"]["unique"] == {"queries": 0, "top1_hits": 0}
    assert result["identities"] == 2
    # top1 label is a, but identical self score excluded.
    assert result["top1"] == pytest.approx(1.0)


def test_top1_errors_capture_mistakes():
    vectors = np.asarray([[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]], dtype=np.float32)
    labels = ["a", "a", "b", "b"]
    result = evaluate_retrieval(vectors, labels, item_ids=["1", "2", "3", "4"], top_k=1)
    # In this tie-heavy degenerate setup every image's only positive-similarity
    # partner is the opposite-identity image with the same vector, so every
    # query retrieves the wrong identity at Top-1.
    assert result["queries"] == 4
    assert result["top1_error_count"] == 4
    assert len(result["top1_errors"]) == 4
    assert set(result["top1_errors"][0]) >= {
        "query_id",
        "true_identity",
        "top1_id",
        "top1_identity",
        "top1_cosine",
        "best_same_identity_cosine",
    }
    assert result["top1_errors"][0]["true_identity"] != result["top1_errors"][0]["top1_identity"]


def test_small_and_empty_retrieval():
    single = evaluate_retrieval(np.asarray([[1.0, 0.0]], dtype=np.float32), ["a"])
    assert single["queries"] == 0
    assert single["top1"] is None
    empty = evaluate_retrieval(np.zeros((0, 2), dtype=np.float32), [])
    assert empty["queries"] == 0
    assert empty["top1"] is None


def test_unit_vectors_and_pair_scores():
    vectors = np.asarray([[3.0, 4.0], [1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    normalized = unit_vectors(vectors)
    assert np.allclose(np.linalg.norm(normalized, axis=1), 1.0)
    similarities = cosine_similarity_matrix(vectors)
    assert similarities.shape == (3, 3)
    assert similarities[0, 1] == pytest.approx(0.6)
    pair = pair_scores_from_vectors(vectors, ["a", "a", "b"], clip_negative_to_zero=True)
    assert pair["same_pairs"] == 1
    assert pair["different_pairs"] == 2
    assert all(0.0 <= score <= 1.0 for score in pair["scores"])
    raw = pair_scores_from_vectors(vectors, ["a", "a", "b"], clip_negative_to_zero=False)
    assert min(raw["scores"]) == pytest.approx(-1.0)
