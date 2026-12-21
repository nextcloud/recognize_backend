# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import os
import shutil

import numpy as np
import pytest

from evaluation.clustering.algorithms import (
    php_round,
    recognize_hdbscan,
    recognize_min_cluster_size,
    recognize_min_sample_size,
    recognize_reference_sample_size,
    run_agglomerative_average,
    run_connected_components,
    run_reference_grouper,
)
from evaluation.clustering.reference_grouper import group_embeddings
from evaluation.clustering.workflow import run_recognize_incremental


def test_recognize_size_formulas():
    assert php_round(2.5) == 3
    assert php_round(2.49) == 2
    for n in (1, 120, 300, 1000):
        assert recognize_min_cluster_size(n) >= 2
        assert recognize_min_sample_size(n) >= 2
        assert recognize_min_cluster_size(n) <= 5
        assert recognize_min_sample_size(n) <= 4
    assert recognize_min_cluster_size(120) == 3
    assert recognize_min_sample_size(120) == 2
    assert recognize_reference_sample_size(0, 120) == 80
    # With 100 clusters and batch size 120 the per-cluster budget is 0.5*120/100=0.
    assert recognize_reference_sample_size(100, 120) == 2
    assert recognize_reference_sample_size(1, 120) == min(79, 60)


def test_reference_grouper_merges_similar_and_sorts_groups():
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.999, 0.01],
            [0.0, 1.0],
            [0.01, 0.999],
        ],
        dtype=np.float32,
    )
    ids = ["d", "b", "c", "a"]
    groups = group_embeddings(ids, vectors, threshold=0.35, margin=0.04)
    assert len(groups) == 2
    # Groups sorted by size desc, then mean similarity desc, then first id.
    assert [group["face_ids"] for group in groups] == [["a", "c"], ["b", "d"]]
    for group in groups:
        assert group["mean_similarity"] >= 0.35
        assert np.linalg.norm(group["centroid"]) == pytest.approx(1.0, abs=1e-5)
    result = run_reference_grouper(ids, vectors)
    assert result["kind"] == "experimental_reference_port"
    assert set(result["labels"]) == {0, 1}
    assert len(result["groups"]) == 2


def test_reference_grouper_threshold_effect():
    vectors = np.asarray([[1.0, 0.0], [0.5, 0.5]], dtype=np.float32)
    normalized = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    cosine = float(normalized[0] @ normalized[1])
    assert cosine == pytest.approx(0.7071, abs=1e-3)
    lenient = run_reference_grouper(["a", "b"], vectors, threshold=0.5)
    strict = run_reference_grouper(["a", "b"], vectors, threshold=0.8)
    assert len(lenient["groups"]) == 1
    assert len(strict["groups"]) == 2


def test_connected_components_and_agglomerative():
    vectors = np.asarray(
        [
            [1.0, 0.0],
            [0.95, 0.05],
            [0.0, 1.0],
            [0.05, 0.95],
            [0.7, 0.7],
        ],
        dtype=np.float32,
    )
    connected = run_connected_components(vectors, threshold=0.9)
    # 0.7,0.7 has cosine ~0.707 with both groups, below 0.9 -> singleton.
    assert connected["kind"] == "experimental"
    assert len(set(connected["labels"])) == 3
    assert connected["parameters"]["cosine_threshold"] == 0.9

    agglomerative = run_agglomerative_average(vectors, threshold=0.8)
    assert agglomerative["kind"] == "experimental"
    assert len(agglomerative["labels"]) == 5
    assert len(set(agglomerative["labels"])) == 3
    single = run_agglomerative_average(np.asarray([[1.0, 0.0]]), threshold=0.5)
    assert single["labels"] == [0]
    empty = run_agglomerative_average(np.zeros((0, 2)), threshold=0.5)
    assert empty["labels"] == []


def test_incremental_requires_min_dataset():
    vectors = np.random.default_rng(0).normal(size=(50, 8))
    result = run_recognize_incremental(
        vectors, ["a"] * 50, batch_size=120, recognize_root="/nonexistent"
    )
    assert result["status"] == "insufficient_dataset"
    assert result["batches"] == []
    assert "120" in result["reason"]


def _php_available(repo_root):
    recognize_root = os.environ.get("RECOGNIZE_APP_ROOT") or str(repo_root.parent / "recognize")
    if shutil.which("php") is None:
        return None
    if not (np_path := os.path.join(recognize_root, "vendor", "autoload.php")) or not os.path.isfile(np_path):
        return None
    return recognize_root


def test_recognize_php_hdbscan_integration(repo_root):
    recognize_root = _php_available(repo_root)
    if recognize_root is None:
        pytest.skip("Nextcloud Recognize app checkout or PHP is not available")
    rng = np.random.default_rng(1)
    # Four compact clusters separated on the unit sphere.
    centers = np.eye(8, dtype=np.float64)[:4]
    rows = []
    labels = []
    for cluster_index, center in enumerate(centers):
        for _ in range(40):
            vector = center + rng.normal(scale=0.005, size=8)
            rows.append(vector / np.linalg.norm(vector))
            labels.append(f"id{cluster_index}")
    vectors = np.asarray(rows, dtype=np.float64)
    result = recognize_hdbscan(
        vectors,
        min_cluster_size=3,
        min_sample_size=2,
        min_cluster_separation=0.7,
        max_edge_length=1.0,
        recognize_root=recognize_root,
    )
    assert result["kind"] == "production_recognize_php_integration"
    assert len(result["labels"]) == 160
    assert result["runtime"]["php_seconds"] > 0
    assert result["implementation"]["implementation"] == "OCA\\Recognize\\Clustering\\HDBSCAN"
    cluster_labels = sorted(set(result["labels"]))
    assert cluster_labels == [0, 1, 2, 3]
    # Each predicted cluster must correspond to exactly one ground-truth identity.
    for predicted in cluster_labels:
        indices = [i for i, value in enumerate(result["labels"]) if value == predicted]
        assert len({labels[i] for i in indices}) == 1


def test_recognize_php_incremental_emulation(repo_root):
    recognize_root = _php_available(repo_root)
    if recognize_root is None:
        pytest.skip("Nextcloud Recognize app checkout or PHP is not available")
    rng = np.random.default_rng(2)
    centers = np.eye(16, dtype=np.float64)[:2]
    rows = []
    labels = []
    for cluster_index, center in enumerate(centers):
        for _ in range(70):
            vector = center + rng.normal(scale=0.005, size=16)
            rows.append(vector / np.linalg.norm(vector))
            labels.append(f"id{cluster_index}")
    vectors = np.asarray(rows, dtype=np.float64)
    result = run_recognize_incremental(
        vectors,
        labels,
        batch_size=120,
        seed=7,
        recognize_root=recognize_root,
    )
    assert result["status"] == "completed"
    assert len(result["batches"]) == 2
    assert result["kind"] == "emulated_batch_incremental_voting_using_actual_php_hdbscan"
    assert result["final_metrics"]["points"] == 140
    assert 0.0 <= result["final_metrics"]["pairwise_precision"] <= 1.0
    assert 0.0 <= result["final_metrics"]["pairwise_recall"] <= 1.0
    # First batch is below the min dataset? batch_size 120 => meets threshold.
    assert result["batches"][0]["php_input_detections"] == 120
    assert result["batches"][0]["processed_points"] == 120
    assert result["batches"][1]["processed_points"] == 140
