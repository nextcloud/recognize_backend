# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clustering algorithm adapters: production Recognize HDBSCAN + experimental.

Production integration
    ``recognize_hdbscan`` invokes the real Nextcloud Recognize PHP
    ``OCA\\Recognize\\Clustering\\HDBSCAN`` class through
    ``recognize_harness.php``.  The harness only constructs the dataset and
    calls ``HDBSCAN::predict()``; no algorithm is reimplemented in Python.

Experimental alternatives
    ``centroid_grouper`` (port of SchBenedikt/face v1.2.0 grouping),
    ``connected_components`` and ``agglomerative_average`` are clearly
    labelled as experimental and are never used in production.
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .reference_grouper import (
    DEFAULT_GROUPING_MARGIN,
    DEFAULT_GROUPING_THRESHOLD,
    group_embeddings,
)

HARNESS_PATH = Path(__file__).with_name("recognize_harness.php")

# Constants from Nextcloud Recognize app:
# lib/Classifiers/TaskProcessing/ImageFaceRecognitionClassifier.php
RECOGNIZE_TASKPROCESSING_MIN_DATASET_SIZE = 120
RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION = 0.7
RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH = 1.0
# Legacy constants in lib/Service/FaceClusterAnalyzer.php
RECOGNIZE_LEGACY_MIN_DATASET_SIZE = 120
RECOGNIZE_LEGACY_MIN_CLUSTER_SEPARATION = 0.35
RECOGNIZE_LEGACY_MAX_CLUSTER_EDGE_LENGTH = 0.5
RECOGNIZE_MAX_OVERLAP_NEW_CLUSTER = 0.1
RECOGNIZE_MIN_OVERLAP_EXISTING_CLUSTER = 0.5


def php_round(value: float) -> int:
    """PHP round() for non-negative values (half away from zero)."""
    return int(math.floor(float(value) + 0.5))


def recognize_min_cluster_size(n: int) -> int:
    """Mirror FaceClusterAnalyzer::getMinClusterSize()."""
    return php_round(max(2.0, min(5.0, float(n) ** (1.0 / 4.7))))


def recognize_min_sample_size(n: int) -> int:
    """Mirror FaceClusterAnalyzer::getMinSampleSize()."""
    return php_round(max(2.0, min(4.0, float(n) ** (1.0 / 5.6))))


def recognize_reference_sample_size(num_clusters: int, batch_size: int = 0) -> int:
    """Mirror FaceClusterAnalyzer::getReferenceSampleSize()."""
    sample_size = php_round(75.0 * 2.0 ** (-0.007 * num_clusters) + 5.0)
    if batch_size <= 0 or num_clusters == 0:
        return sample_size
    size_per_cluster_budget = int(math.floor(batch_size * 0.5 / num_clusters))
    return max(2, min(sample_size, size_per_cluster_budget))


def _resolve_recognize_root(recognize_root: str | Path | None) -> Path:
    candidate = recognize_root or os.environ.get("RECOGNIZE_APP_ROOT")
    if not candidate:
        raise RuntimeError(
            "Nextcloud Recognize app checkout not configured. Pass --recognize-root "
            "or set RECOGNIZE_APP_ROOT to a checkout with vendor/autoload.php."
        )
    root = Path(candidate).expanduser().resolve()
    if not (root / "vendor" / "autoload.php").is_file():
        raise RuntimeError(
            f"vendor/autoload.php not found under {root}; run composer install in the "
            "Nextcloud Recognize app checkout first."
        )
    return root


def recognize_php_metadata(recognize_root: str | Path | None, php_binary: str = "php") -> dict[str, Any]:
    root = _resolve_recognize_root(recognize_root)
    metadata: dict[str, Any] = {
        "recognize_root": str(root),
        "harness": str(HARNESS_PATH),
        "implementation": "OCA\\Recognize\\Clustering\\HDBSCAN",
    }
    try:
        result = subprocess.run(
            [php_binary, "-r", "echo PHP_VERSION;"],
            check=True,
            capture_output=True,
            text=True,
        )
        metadata["php_version"] = result.stdout.strip()
    except Exception as exc:  # noqa: BLE001
        metadata["php_version_error"] = str(exc)
    try:
        commit = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        metadata["recognize_git_commit"] = commit
        metadata["recognize_git_dirty"] = bool(status.strip())
    except Exception:  # noqa: BLE001
        pass
    return metadata


def recognize_hdbscan(
    vectors: np.ndarray,
    *,
    min_cluster_size: int | None = None,
    min_sample_size: int | None = None,
    min_cluster_separation: float = RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
    max_edge_length: float = RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
    php_binary: str = "php",
    recognize_root: str | Path | None = None,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Run the actual Nextcloud Recognize HDBSCAN core on embeddings."""
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("vectors must be a 2-D array")
    n = len(matrix)
    root = _resolve_recognize_root(recognize_root)
    mcs = int(min_cluster_size) if min_cluster_size is not None else recognize_min_cluster_size(max(n, 1))
    mss = int(min_sample_size) if min_sample_size is not None else recognize_min_sample_size(max(n, 1))
    payload = {
        "embeddings": matrix.tolist(),
        "labels": list(range(n)),
        "min_cluster_size": mcs,
        "min_sample_size": mss,
        "min_cluster_separation": float(min_cluster_separation),
        "max_edge_length": float(max_edge_length),
    }
    environment = dict(os.environ)
    environment["RECOGNIZE_APP_ROOT"] = str(root)
    started = time.perf_counter()
    completed = subprocess.run(
        [php_binary, str(HARNESS_PATH)],
        input=json.dumps(payload, separators=(",", ":")),
        capture_output=True,
        text=True,
        env=environment,
        timeout=timeout,
    )
    wall_seconds = time.perf_counter() - started
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        raise RuntimeError(
            f"Recognize PHP HDBSCAN harness failed (exit {completed.returncode}): {stderr or completed.stdout[:500]}"
        )
    try:
        response = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(
            f"Unexpected harness output: {completed.stdout[:500]!r} ({exc})"
        ) from exc
    if "error" in response:
        raise RuntimeError(f"Recognize PHP HDBSCAN error: {response['error']}")
    labels = [-1] * n
    clusters: list[list[int]] = []
    overlap_vertices: list[int] = []
    for cluster_id, vertices in enumerate(response.get("clusters", [])):
        clean_vertices = []
        for vertex in vertices:
            vertex = int(vertex)
            if 0 <= vertex < n and labels[vertex] == -1:
                labels[vertex] = cluster_id
                clean_vertices.append(vertex)
            elif 0 <= vertex < n:
                overlap_vertices.append(vertex)
        clusters.append(sorted(clean_vertices))
    runtime = {
        "php_seconds": float(response.get("seconds", 0.0)),
        "wall_seconds": float(wall_seconds),
        "peak_memory_bytes": response.get("peak_memory_bytes"),
        "php_version": response.get("php_version"),
    }
    metadata = recognize_php_metadata(recognize_root=root, php_binary=php_binary)
    return {
        "labels": labels,
        "clusters": clusters,
        "noise_count": sum(1 for label in labels if label == -1),
        "parameters": {
            "min_cluster_size": mcs,
            "min_sample_size": mss,
            "min_cluster_separation": float(min_cluster_separation),
            "max_edge_length": float(max_edge_length),
        },
        "runtime": runtime,
        "implementation": metadata,
        "kind": "production_recognize_php_integration",
        "overlapping_vertices_deduplicated": sorted(set(overlap_vertices)),
    }


def run_reference_grouper(
    face_ids: Sequence[str],
    vectors: np.ndarray,
    *,
    threshold: float = DEFAULT_GROUPING_THRESHOLD,
    margin: float = DEFAULT_GROUPING_MARGIN,
) -> dict[str, Any]:
    """Run the ported SchBenedikt/face v1.2.0 grouper and return labels."""
    matrix = np.asarray(vectors, dtype=np.float32)
    ids = [str(face_id) for face_id in face_ids]
    started = time.perf_counter()
    groups = group_embeddings(ids, matrix, threshold=threshold, margin=margin)
    elapsed = time.perf_counter() - started
    index_by_id = {face_id: index for index, face_id in enumerate(ids)}
    labels = [-1] * len(ids)
    for cluster_id, group in enumerate(groups):
        for face_id in group["face_ids"]:
            labels[index_by_id[str(face_id)]] = cluster_id
    return {
        "labels": labels,
        "clusters": [
            [index_by_id[str(face_id)] for face_id in group["face_ids"]] for group in groups
        ],
        "groups": groups,
        "parameters": {"threshold": float(threshold), "margin": float(margin)},
        "runtime": {"wall_seconds": elapsed},
        "kind": "experimental_reference_port",
        "implementation": "SchBenedikt/face v1.2.0 face_grouping.group_embeddings port",
    }


def _union_find_clusters(vectors: np.ndarray, threshold: float) -> list[int]:
    matrix = np.asarray(vectors, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe = np.where(norms > 1e-10, norms, 1.0)
    normalized = matrix / safe
    similarities = np.clip(normalized @ normalized.T, -1.0, 1.0)
    n = len(matrix)
    parent = list(range(n))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root, right_root = find(left), find(right)
        if left_root != right_root:
            if left_root < right_root:
                parent[right_root] = left_root
            else:
                parent[left_root] = right_root

    rows, cols = np.triu_indices(n, k=1)
    edges = np.flatnonzero(similarities[rows, cols] >= threshold)
    for edge_index in edges:
        union(int(rows[edge_index]), int(cols[edge_index]))
    root_to_cluster: dict[int, int] = {}
    labels: list[int] = []
    for index in range(n):
        root = find(index)
        if root not in root_to_cluster:
            root_to_cluster[root] = len(root_to_cluster)
        labels.append(root_to_cluster[root])
    return labels


def run_connected_components(
    vectors: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Experimental cosine-threshold connected-components clustering."""
    matrix = np.asarray(vectors, dtype=np.float32)
    started = time.perf_counter()
    labels = _union_find_clusters(matrix, float(threshold))
    elapsed = time.perf_counter() - started
    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        clusters.setdefault(label, []).append(index)
    return {
        "labels": labels,
        "clusters": [clusters[key] for key in sorted(clusters)],
        "parameters": {"cosine_threshold": float(threshold)},
        "runtime": {"wall_seconds": elapsed},
        "kind": "experimental",
        "implementation": "Cosine threshold connected components",
    }


def run_agglomerative_average(
    vectors: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Experimental average-linkage cosine agglomerative clustering."""
    try:
        from scipy.cluster.hierarchy import fcluster, linkage
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("scipy is required for agglomerative_average") from exc
    matrix = np.asarray(vectors, dtype=np.float64)
    if len(matrix) == 0:
        return {
            "labels": [],
            "clusters": [],
            "parameters": {"cosine_threshold": float(threshold)},
            "runtime": {"wall_seconds": 0.0},
            "kind": "experimental",
            "implementation": "Average-linkage agglomerative (cosine distance)",
        }
    started = time.perf_counter()
    if len(matrix) == 1:
        labels = [0]
    else:
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        safe = np.where(norms > 1e-10, norms, 1.0)
        normalized = matrix / safe
        distance = 1.0 - np.clip(normalized @ normalized.T, -1.0, 1.0)
        np.fill_diagonal(distance, 0.0)
        condensed = distance[np.triu_indices(len(matrix), k=1)]
        tree = linkage(condensed, method="average")
        labels = (
            fcluster(tree, t=1.0 - float(threshold), criterion="distance") - 1
        ).astype(int).tolist()
    elapsed = time.perf_counter() - started
    clusters: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        clusters.setdefault(int(label), []).append(index)
    return {
        "labels": [int(label) for label in labels],
        "clusters": [clusters[key] for key in sorted(clusters)],
        "parameters": {"cosine_threshold": float(threshold)},
        "runtime": {"wall_seconds": elapsed},
        "kind": "experimental",
        "implementation": "Average-linkage agglomerative (cosine distance)",
    }
