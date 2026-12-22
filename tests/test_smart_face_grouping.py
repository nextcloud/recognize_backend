# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the incremental smart-face grouping bridge.

These tests do not need a database or model weights.  They check the compact
cache/index, persistence, candidate shortlisting and the multi-vote incremental
assignment logic with a small in-memory fake SQL connection.
"""
from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest

LIB_DIR = Path(__file__).resolve().parents[1] / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))
if "classifiers" not in sys.modules:
    package = types.ModuleType("classifiers")
    package.__path__ = [str(LIB_DIR / "classifiers")]
    sys.modules["classifiers"] = package

smart_face_config = importlib.import_module("smart_face_config")
smart_face_config.load_local_env()
grouper_module = importlib.import_module("smart_face_grouping")
SmartFaceGrouper = grouper_module.SmartFaceGrouper
_UserFaceCache = grouper_module._UserFaceCache


def _unit(values: list[float]) -> np.ndarray:
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


class _FakeCursor:
    def __init__(self, connection: "_FakeConnection") -> None:
        self.connection = connection
        self.lastrowid = 0
        self._rows: list[dict] = []

    def __enter__(self) -> "_FakeCursor":
        return self

    def __exit__(self, *_args) -> None:
        return None

    def execute(self, sql: str, args=()) -> None:
        self.connection.statements.append((sql, tuple(args)))
        if "INSERT INTO" in sql and "recognize_face_clusters" in sql:
            self.connection.next_cluster_id += 1
            self.lastrowid = self.connection.next_cluster_id
        elif sql.startswith("UPDATE") and "recognize_face_detections" in sql:
            cluster_value = args[0] if "SET cluster_id = %s" in sql else None
            face_ids = [int(value) for value in args[2:]]
            self.connection.updates.append((cluster_value, face_ids))

    def fetchall(self) -> list[dict]:
        return list(self._rows)


class _FakeConnection:
    def __init__(self, next_cluster_id: int = 100) -> None:
        self.next_cluster_id = next_cluster_id
        self.statements: list[tuple[str, tuple]] = []
        self.updates: list[tuple[int | None, list[int]]] = []
        self.commits = 0

    def cursor(self):
        return _FakeCursor(self)

    def commit(self) -> None:
        self.commits += 1


@pytest.fixture()
def grouper(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXTCLOUD_DB_NAME", "test")
    monkeypatch.setenv("NEXTCLOUD_DB_PREFIX", "oc_")
    monkeypatch.setenv("NEXTCLOUD_DB_USER", "test")
    monkeypatch.setenv("NEXTCLOUD_DB_PASSWORD", "test")
    monkeypatch.setattr(smart_face_config, "_ENV_LOADED", True)
    return SmartFaceGrouper(
        threshold=0.45,
        margin=0.05,
        min_votes=2,
        k_neighbors=20,
        min_cluster_size=2,
        cache_dir=tmp_path / "cache",
        cache_save_interval=0,
    )


def test_cache_roundtrip_persists_vectors_pending_and_cluster_index(grouper):
    grouper.dimension = 4
    identity = _unit([1.0, 0.0, 0.0, 0.0])
    other = _unit([0.0, 1.0, 0.0, 0.0])
    cache = _UserFaceCache(dimension=4)
    cache.append_parsed((1, 10, True, identity.astype(np.float16)), mark_new=False)
    cache.append_parsed((2, 10, True, other.astype(np.float16)), mark_new=False)
    cache.append_parsed((3, 0, True, identity.astype(np.float16)), mark_new=True)
    cache.append_parsed((4, 0, False, None), mark_new=True)
    assert cache.pending_new == {3}
    assert set(cache.members) == {10}
    assert sorted(cache.members[10]) == [0, 1]

    grouper._write_cache_file("alice", cache)
    loaded = grouper._read_cache_file("alice")
    assert loaded is not None
    assert loaded.size == 4
    assert loaded.max_id == 4
    assert loaded.pending_new == {3}
    assert loaded.eligible.tolist() == [True, True, True, False]
    assert loaded.cluster_ids[:4].tolist() == [10, 10, 0, 0]
    np.testing.assert_allclose(
        loaded.vectors[0].astype(np.float32), identity, atol=1e-3
    )
    assert loaded.cluster_to_row == {10: 0}
    assert loaded.cluster_counts[0] == 2


def test_cache_rebuild_keeps_only_eligible_clustered_members(grouper):
    cache = _UserFaceCache(dimension=4)
    cache.append_parsed((1, 10, True, _unit([1, 0, 0, 0]).astype(np.float16)), update_index=False)
    cache.append_parsed((2, 10, False, None), update_index=False)
    cache.append_parsed((3, 11, True, _unit([0, 1, 0, 0]).astype(np.float16)), update_index=False)
    cache.rebuild_index()
    assert set(cache.members) == {10, 11}
    assert cache.members[10] == [0]
    assert cache.cluster_counts[:2].tolist() == [1, 1]
    assert cache.cluster_to_row == {10: 0, 11: 1}


def test_incremental_attach_votes_new_group_and_ambiguous_face(grouper):
    a1 = _unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a2 = _unit([0.9, 0.4358899, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b1 = _unit([0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    b2 = _unit([0.0, 0.0, 0.9, 0.4358899, 0.0, 0.0, 0.0, 0.0])
    cache = _UserFaceCache(dimension=8)
    cache.append_parsed((1, 10, True, a1.astype(np.float16)), update_index=False)
    cache.append_parsed((2, 10, True, a2.astype(np.float16)), update_index=False)
    cache.append_parsed((3, 5, True, b1.astype(np.float16)), update_index=False)
    cache.append_parsed((4, 5, True, b2.astype(np.float16)), update_index=False)
    # New face matching cluster 10, two faces forming a brand new identity,
    # and one face equally close to both existing clusters (ambiguous).
    cache.append_parsed((5, 0, True, a1.astype(np.float16)), mark_new=True)
    cache.append_parsed((6, 0, True, _unit([0, 0, 0, 0, 1, 0, 0, 0]).astype(np.float16)), mark_new=True)
    cache.append_parsed(
        (7, 0, True, _unit([0, 0, 0, 0, 0.9, 0.4358899, 0, 0]).astype(np.float16)),
        mark_new=True,
    )
    midpoint = _unit([1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cache.append_parsed((8, 0, True, midpoint.astype(np.float16)), mark_new=True)
    cache.rebuild_index()

    conn = _FakeConnection(next_cluster_id=200)
    summary = grouper._process_pending(conn, "alice", cache)

    assert summary["processed"] == 4
    assert summary["attached_existing"] == 1
    assert summary["groups_created"] == 1
    assert summary["unmatched"] == 1
    assert summary["assigned"] == 3
    positions = {int(cache.ids[i]): i for i in range(cache.size)}
    assert int(cache.cluster_ids[positions[5]]) == 10
    new_cluster = int(cache.cluster_ids[positions[6]])
    assert new_cluster == 201
    assert int(cache.cluster_ids[positions[7]]) == new_cluster
    assert int(cache.cluster_ids[positions[8]]) == 0
    assert cache.pending_new == set()
    assert sorted(tuple(sorted(ids)) for _cid, ids in conn.updates) == [
        (5,),
        (6, 7),
    ]
    assert conn.commits == 1


def test_disabled_backend_filter_accepts_scrfd_and_retinaface(monkeypatch):
    smart_face = importlib.import_module("classifiers.smart_face")
    smart_face._use_service = None
    face = {
        "box": {"left": 10.0, "top": 20.0, "right": 110.0, "bottom": 120.0},
        "detector_backend": "retinaface",
        "detection_confidence": 0.9,
        "embedding": [1.0] + [0.0] * 511,
    }
    service = types.SimpleNamespace(
        calls=[],
        detect_faces_detailed=lambda data, include_embeddings=True: (
            service.calls.append((data, include_embeddings))
            or {"width": 400, "height": 400, "faces": [face]}
        ),
    )
    monkeypatch.setattr(smart_face, "_load_service", lambda: service)
    assert smart_face.detect_image_bytes(b"image")
    assert "retinaface" in smart_face.ALLOWED_DETECTOR_BACKENDS
    assert "scrfd" in smart_face.ALLOWED_DETECTOR_BACKENDS


def test_strategy_docs_threshold_consistency(grouper):
    # Guard against accidental regressions in the calibrated 1.6 defaults.
    assert grouper.algorithm_version == "4"
    assert grouper.min_cluster_size == 2
    assert smart_face_config.PACKAGE_DETECTOR_BACKEND == "scrfd"
    assert smart_face_config.PACKAGE_FALLBACK_DETECTOR_BACKEND == "retinaface"

def test_ungrouped_rematch_attaches_with_votes_and_preserves_cluster(grouper):
    a1 = _unit([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a2 = _unit([0.9, 0.4358899, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    a3 = _unit([0.8, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    cache = _UserFaceCache(dimension=8)
    cache.append_parsed((1, 10, True, a1.astype(np.float16)), update_index=False)
    cache.append_parsed((2, 10, True, a2.astype(np.float16)), update_index=False)
    cache.append_parsed((3, 0, True, a3.astype(np.float16)), update_index=False)
    cache.rebuild_index()
    conn = _FakeConnection(next_cluster_id=200)

    summary = grouper._process_ungrouped_rematch(conn, "alice", cache)

    assert summary["processed"] == 1
    assert summary["assigned"] == 1
    assert summary["attached_existing"] == 1
    assert summary["changed"] is True
    assert sorted(tuple(sorted(ids)) for _cid, ids in conn.updates) == [(3,)]
    positions = {int(cache.ids[i]): i for i in range(cache.size)}
    assert int(cache.cluster_ids[positions[3]]) == 10
    assert sorted(cache.members[10]) == [0, 1, 2]
    assert conn.commits == 1

    # A second pass has no ungrouped faces and does nothing.
    second = grouper._process_ungrouped_rematch(conn, "alice", cache)
    assert second["processed"] == 0
    assert second["changed"] is False


def test_new_defaults_use_core_weak_threshold_and_core_min_size(tmp_path, monkeypatch):
    monkeypatch.setenv("NEXTCLOUD_DB_NAME", "test")
    monkeypatch.setenv("NEXTCLOUD_DB_PREFIX", "oc_")
    monkeypatch.setenv("NEXTCLOUD_DB_USER", "test")
    monkeypatch.setenv("NEXTCLOUD_DB_PASSWORD", "test")
    monkeypatch.setattr(smart_face_config, "_ENV_LOADED", True)
    grouper = SmartFaceGrouper(cache_dir=tmp_path / "cache")
    assert grouper.threshold == pytest.approx(0.45)
    assert grouper.margin == pytest.approx(0.05)
    assert grouper.weak_threshold == pytest.approx(0.36)
    assert grouper.core_min_size == 3
    assert grouper.rematch_interval == 86400

