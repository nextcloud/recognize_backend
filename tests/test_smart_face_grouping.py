# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the incremental smart-face grouping bridge.

These tests do not need a database or model weights.  They check the compact
cache/index, persistence, candidate shortlisting and the multi-vote incremental
assignment logic with a small in-memory fake SQL connection.
"""
from __future__ import annotations

import builtins
import importlib
import json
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


def test_ensure_package_settings_reconciles_managed_keys_and_preserves_others(tmp_path):
    settings_path = smart_face_config.ensure_package_settings(tmp_path)
    settings_path.write_text(
        json.dumps(
            {
                "recognition_profile": "balanced",
                "detector_backend": "retinaface",
                "custom_local_key": 7,
            }
        ),
        encoding="utf-8",
    )

    result = smart_face_config.ensure_package_settings(tmp_path)
    loaded = json.loads(result.read_text(encoding="utf-8"))

    for key, value in smart_face_config.PACKAGE_SETTINGS.items():
        assert loaded[key] == value
    assert loaded["custom_local_key"] == 7

    # A corrupt settings file is replaced with the managed defaults.
    settings_path.write_text("{broken", encoding="utf-8")
    smart_face_config.ensure_package_settings(tmp_path)
    loaded = json.loads(settings_path.read_text(encoding="utf-8"))
    assert loaded == smart_face_config.PACKAGE_SETTINGS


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


def test_cache_rebuild_accumulates_vectors_in_bounded_batches(monkeypatch):
    count = 8193
    cache = _UserFaceCache(dimension=4, capacity=count)
    cache.ids[:count] = np.arange(1, count + 1)
    cache.cluster_ids[:count] = 10
    cache.eligible[:count] = True
    cache.vectors[:count] = np.array([1, 0, 0, 0], dtype=np.float16)
    cache.size = count
    cache.max_id = count

    original_add = np.add
    original_add_at = original_add.at
    batch_sizes = []

    def track_add_at(target, indices, values):
        batch_sizes.append(values.shape[0])
        original_add_at(target, indices, values)

    monkeypatch.setattr(
        grouper_module.np, "add", types.SimpleNamespace(at=track_add_at)
    )
    cache.rebuild_index()
    monkeypatch.setattr(grouper_module.np, "add", original_add)

    assert batch_sizes == [8192, 1]
    assert cache.cluster_counts[0] == count
    np.testing.assert_allclose(cache.cluster_centroids[0], [1, 0, 0, 0])


def test_cache_write_failure_keeps_cache_dirty(tmp_path, monkeypatch):
    grouper = SmartFaceGrouper.__new__(SmartFaceGrouper)
    grouper.cache_dir = tmp_path
    grouper.database = "test"
    grouper.prefix = "oc_"
    grouper.dimension = 4
    grouper.algorithm_version = "5"
    grouper._last_cache_save = {}
    grouper._last_cache_write_failure = {}
    grouper.cache_save_interval = 60
    now = [100.0]
    monkeypatch.setattr(grouper_module.time, "monotonic", lambda: now[0])
    cache = _UserFaceCache(dimension=4)
    cache.append_parsed((1, 0, True, _unit([1, 0, 0, 0]).astype(np.float16)))
    savez = np.savez
    failed_writes = 0

    def fail_save(*_args, **_kwargs):
        nonlocal failed_writes
        failed_writes += 1
        raise OSError("disk full")

    monkeypatch.setattr(grouper_module.np, "savez", fail_save)
    grouper._maybe_save_cache("alice", cache)

    assert cache.dirty is True
    assert failed_writes == 1

    now[0] += 5
    grouper._maybe_save_cache("alice", cache)
    assert failed_writes == 1

    monkeypatch.setattr(grouper_module.np, "savez", savez)
    now[0] += 60
    grouper._maybe_save_cache("alice", cache)

    assert cache.dirty is False
    cache_path = grouper._cache_path("alice")
    assert cache_path is not None
    assert cache_path.is_file()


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
    assert summary["created_cluster_ids"] == [201]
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
    assert grouper.algorithm_version == "5"
    assert grouper.min_cluster_size == 2
    assert grouper.merge_tolerance == pytest.approx(0.07)
    assert grouper.merge_min_fraction == pytest.approx(0.80)
    assert grouper.merge_interval == 86400
    assert grouper.merge_after_groups_interval == 60
    assert grouper.merge_full_cluster_limit == 20000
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


class _MergeFakeCursor:
    def __init__(self, connection: "_MergeFakeConnection") -> None:
        self.connection = connection
        self.lastrowid = 0
        self._rows: list[dict] = []

    def __enter__(self) -> "_MergeFakeCursor":
        return self

    def __exit__(self, *_args) -> None:
        return None

    def execute(self, sql: str, args=()) -> None:
        self.connection.statements.append((sql, tuple(args)))
        if "SELECT id, title" in sql and "recognize_face_clusters" in sql:
            want_contact = "contact_uid" in sql
            rows = []
            for cid, info in sorted(self.connection.clusters.items()):
                row = {"id": cid, "title": info.get("title", "")}
                if want_contact:
                    row["contact_uid"] = info.get("contact_uid")
                rows.append(row)
            self._rows = rows
        elif sql.startswith("UPDATE") and "recognize_face_detections" in sql:
            self.connection.updates.append(
                (int(args[0]), [int(value) for value in args[2:]])
            )
        elif sql.startswith("DELETE FROM") and "recognize_face_clusters" in sql:
            ids = [int(value) for value in args[1:]]
            self.connection.deleted.extend(ids)
            for cid in ids:
                self.connection.clusters.pop(cid, None)
        elif "INSERT INTO" in sql and "recognize_face_clusters" in sql:
            self.connection.next_cluster_id += 1
            self.lastrowid = self.connection.next_cluster_id

    def fetchall(self) -> list[dict]:
        return list(self._rows)

    def fetchone(self) -> dict | None:
        return self._rows[0] if self._rows else None


class _MergeFakeConnection:
    def __init__(self, clusters: dict[int, dict]) -> None:
        self.clusters = {int(cid): dict(info) for cid, info in clusters.items()}
        self.updates: list[tuple[int, list[int]]] = []
        self.deleted: list[int] = []
        self.statements: list[tuple[str, tuple]] = []
        self.commits = 0
        self.next_cluster_id = 1000

    def cursor(self):
        return _MergeFakeCursor(self)

    def commit(self) -> None:
        self.commits += 1


def _merge_cache(clusters: dict[int, list[np.ndarray]]) -> _UserFaceCache:
    dimension = len(next(iter(next(iter(clusters.values())))))
    cache = _UserFaceCache(dimension=dimension)
    face_id = 0
    for cid in sorted(clusters):
        for vector in clusters[cid]:
            face_id += 1
            cache.append_parsed(
                (face_id, cid, True, vector.astype(np.float16)), update_index=False
            )
    cache.rebuild_index()
    return cache


def _merge_vectors():
    identity_a = [
        _unit([1.0, 0.02 * index, 0, 0, 0, 0, 0, 0]) for index in range(5)
    ]
    identity_b = [
        _unit([0.45, 0.89, 0.02 * index, 0, 0, 0, 0, 0]) for index in range(3)
    ]
    identity_c = [
        _unit([0.45, 0, 0.89, 0.02 * index, 0, 0, 0, 0]) for index in range(3)
    ]
    other = [
        _unit([0, 0, 0, 0, 1.0, 0.02 * index, 0, 0]) for index in range(3)
    ]
    return identity_a, identity_b, identity_c, other


def test_duplicate_automatic_clusters_merge_into_larger_cluster(grouper):
    grouper._contact_supported_cache = False
    a, b, _c, _other = _merge_vectors()
    cache = _merge_cache({10: a, 11: b})
    conn = _MergeFakeConnection({10: {"title": ""}, 11: {"title": ""}})

    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)

    assert summary == {"changed": True, "merged_clusters": 1, "moved_faces": 3}
    assert conn.deleted == [11]
    assert conn.updates == [(10, [6, 7, 8])]
    positions = {int(cache.ids[i]): i for i in range(cache.size)}
    assert all(int(cache.cluster_ids[positions[fid]]) == 10 for fid in (6, 7, 8))
    assert sorted(cache.members) == [10]
    assert sorted(cache.members[10]) == list(range(8))
    assert set(conn.clusters) == {10}
    assert conn.commits == 1


def test_named_contact_and_ineligible_clusters_are_never_merged(grouper):
    a, b, _c, _other = _merge_vectors()

    grouper._contact_supported_cache = False
    conn = _MergeFakeConnection({10: {"title": "Alice"}, 11: {"title": ""}})
    cache = _merge_cache({10: a, 11: b})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert conn.deleted == [] and conn.updates == []
    assert set(conn.clusters) == {10, 11}

    # A named source cluster is protected as well.
    conn = _MergeFakeConnection({10: {"title": ""}, 11: {"title": "Bob"}})
    cache = _merge_cache({10: a, 11: b})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert set(conn.clusters) == {10, 11}

    # Contact-linked clusters are protected.
    grouper._contact_supported_cache = True
    conn = _MergeFakeConnection(
        {10: {"title": "", "contact_uid": "contact-1"}, 11: {"title": ""}}
    )
    cache = _merge_cache({10: a, 11: b})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert set(conn.clusters) == {10, 11}

    # Clusters containing an ineligible detection are left untouched.
    grouper._contact_supported_cache = False
    cache = _merge_cache({10: a, 11: b})
    cache.append_parsed((9, 11, False, None), update_index=False)
    cache.rebuild_index()
    conn = _MergeFakeConnection({10: {"title": ""}, 11: {"title": ""}})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert set(conn.clusters) == {10, 11}


def test_different_identity_and_unsupported_source_clusters_do_not_merge(grouper):
    grouper._contact_supported_cache = False
    a, b, _c, other = _merge_vectors()
    cache = _merge_cache({10: a, 11: other})
    conn = _MergeFakeConnection({10: {"title": ""}, 11: {"title": ""}})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert conn.deleted == [] and conn.updates == []
    assert set(conn.clusters) == {10, 11}

    # One dissimilar face in the source blocks a whole-cluster merge even when
    # 4/5 faces would otherwise satisfy the 80% fraction.
    mixed = b + [
        _unit([0.45, 0.89, 0, 0, 0, 0, 0, 0]),
        _unit([0, 0, 0, 0, 0, 0, 1.0, 0]),
    ]
    cache = _merge_cache({10: a, 11: mixed})
    conn = _MergeFakeConnection({10: {"title": ""}, 11: {"title": ""}})
    summary = grouper._merge_duplicate_clusters(conn, "alice", cache, full=True)
    assert summary["changed"] is False
    assert conn.deleted == [] and conn.updates == []
    assert set(conn.clusters) == {10, 11}


def test_focus_merge_only_touches_focused_cluster(grouper):
    grouper._contact_supported_cache = False
    a, b, c, _other = _merge_vectors()
    cache = _merge_cache({10: a, 11: b, 13: c})
    conn = _MergeFakeConnection(
        {10: {"title": ""}, 11: {"title": ""}, 13: {"title": ""}}
    )

    summary = grouper._merge_duplicate_clusters(
        conn, "alice", cache, focus_cluster_ids=[11]
    )

    assert summary == {"changed": True, "merged_clusters": 1, "moved_faces": 3}
    assert conn.deleted == [11]
    assert set(conn.clusters) == {10, 13}
    positions = {int(cache.ids[i]): i for i in range(cache.size)}
    # Focus cluster 11 joined larger cluster 10; unrelated-to-11 cluster 13 stays.
    assert all(int(cache.cluster_ids[positions[fid]]) == 10 for fid in (6, 7, 8))
    assert all(int(cache.cluster_ids[positions[fid]]) == 13 for fid in (9, 10, 11))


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


def test_merge_candidate_shortlist_only_sorts_bounded_candidates(monkeypatch):
    original_sorted = builtins.sorted
    large_sort_sizes = []

    def track_sorted(values, *args, **kwargs):
        values = list(values)
        if len(values) > grouper_module._MERGE_CANDIDATE_MAX:
            large_sort_sizes.append(len(values))
        return original_sorted(values, *args, **kwargs)

    monkeypatch.setattr(builtins, "sorted", track_sorted)
    centroid = np.array([1.0, 0.0], dtype=np.float32)
    states = {
        cluster_id: {"centroid": centroid, "size": 1 if cluster_id == 1 else 2}
        for cluster_id in range(1, 65)
    }

    pairs = SmartFaceGrouper._merge_candidate_pairs(states, focus=None)

    assert pairs[1] == list(range(2, 65))

    focused_pairs = SmartFaceGrouper._merge_candidate_pairs(states, focus={1})

    assert focused_pairs == {1: list(range(2, 26))}
    assert large_sort_sizes == [64, 64]

