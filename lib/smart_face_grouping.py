# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Incremental face clustering bridge backed by ``smart-face-recognition``.

The former Recognize PHP HDBSCAN job fails to group small identities (its
minimum cluster size scales with library size).  This bridge reads stored face
detections from the local Nextcloud database, runs the grouping implementation
shipped with the PyPI package ``smart-face-recognition`` and writes identity
clusters back to the Recognize tables.

Design for large libraries (hundreds of thousands of detections):

* A compact per-user cache keeps face IDs, cluster IDs and float16 vectors on
  disk and in memory.  Vectors are loaded once, not on every poll.
* New detections are fetched incrementally with ``id > max_id`` in batches and
  attached to existing clusters using the package's multi-member vote matcher
  (Immich-style minimum match rule, centroid ambiguity margin).  Remaining new
  and existing ungrouped faces are grouped with the two-tier mutual-kNN graph
  (density cores, Immich-style ``minFaces`` core size, weak singleton
  attachments, articulation bridge removal).
* Like Immich's periodic unassigned-face job, eligible ungrouped faces are
  re-matched against existing clusters at a configurable interval
  (``SMARTFACE_GROUPING_REMATCH_INTERVAL``) or on demand with ``--rematch``.
  Re-matching only attaches faces with the multi-vote + margin rule; it never
  creates new clusters or touches titles.
* A conservative duplicate-merge pass combines untitled automatic clusters
  whose members clearly match a larger/older cluster into that cluster's ID
  (multi-vote member evidence at ``threshold - merge_tolerance`` plus an 80%
  minimum fraction and a per-face support floor).  It runs for new groups
  immediately, once per process for existing split clusters, and periodically;
  named/contact clusters and clusters with ineligible faces are never touched.
* Existing cluster IDs and titles are preserved by normal polling.  Only new
  clusters are inserted, duplicate untitled source clusters removed after a
  merge, member detections updated when their assignment changes, and empty
  untitled clusters removed.
* Polling checks the global ``MAX(id)`` in O(1); the per-user counts and
  cluster assignments are synchronised periodically (default every 5 minutes)
  or when a fast-path batch detects a count mismatch.  Existing local
  installations can run a full, title-preserving regroup with
  ``python lib/smart_face_grouping.py --reconcile`` or merge duplicate
  untitled clusters on demand with ``--merge``.

The ExApp background thread starts the polling loop when
``RECOGNIZE_SMART_FACE_GROUPING=1`` is configured in the repo-local ``.env``.
The local Nextcloud Recognize ``ClusterFacesJob`` is patched to a no-op so old
HDBSCAN cannot overwrite the groups produced here.
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import logging
import math
import os
import re
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

from smart_face_config import configure_package_env, load_local_env, smart_face_data_dir

LOGGER = logging.getLogger(os.environ.get("APP_ID", "recognize_backend"))
_PREFIX_RE = re.compile(r"^[A-Za-z0-9_]+$")
_MIN_DETECTION_SIZE_DEFAULT = 0.03
_ALGORITHM_VERSION = "5"
_DEFAULT_DIMENSION = 512
_MERGE_CANDIDATE_TOP = 8
_MERGE_CANDIDATE_FLOOR = 0.30
_MERGE_CANDIDATE_MAX = 24
_MERGE_MIN_SUPPORT_DELTA = 0.10
_MERGE_MAX_PASSES = 10


def _log(message: str, *args: Any) -> None:
    LOGGER.info(message, *args)


def _normalise_rows(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms <= 1e-12] = 1.0
    return (vectors / norms).astype(np.float32, copy=False)


def _resolve_ids(cache: "_UserFaceCache", ids: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """Map face IDs to cache positions (cache IDs are sorted ascending)."""
    id_array = np.asarray(list(ids), dtype=np.int64)
    if id_array.size == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    if cache.size == 0:
        return np.zeros(id_array.size, dtype=np.int64), np.zeros(id_array.size, dtype=bool)
    positions = np.searchsorted(cache.ids[: cache.size], id_array)
    found = positions < cache.size
    clipped = np.clip(positions, 0, cache.size - 1)
    found[found] &= cache.ids[clipped[found]] == id_array[found]
    return clipped, found


class _UserFaceCache:
    """Compact per-user storage for IDs, assignments, vectors and cluster index."""

    def __init__(self, dimension: int = _DEFAULT_DIMENSION, capacity: int = 1024) -> None:
        self.dimension = int(dimension)
        capacity = max(1, int(capacity))
        self.ids = np.empty(capacity, dtype=np.int64)
        self.cluster_ids = np.empty(capacity, dtype=np.int64)
        self.eligible = np.zeros(capacity, dtype=bool)
        self.vectors = np.empty((capacity, self.dimension), dtype=np.float16)
        self.size = 0
        self.max_id = 0
        self.pending_new: set[int] = set()
        self.dirty = False

        cluster_capacity = 1024
        self.cluster_row_ids = np.empty(cluster_capacity, dtype=np.int64)
        self.cluster_active = np.zeros(cluster_capacity, dtype=bool)
        self.cluster_counts = np.zeros(cluster_capacity, dtype=np.int32)
        self.cluster_sums = np.zeros((cluster_capacity, self.dimension), dtype=np.float32)
        self.cluster_centroids = np.zeros((cluster_capacity, self.dimension), dtype=np.float32)
        self.cluster_count = 0
        self.cluster_to_row: dict[int, int] = {}
        self.members: dict[int, list[int]] = {}

    @classmethod
    def build(
        cls,
        dimension: int,
        ids: np.ndarray,
        cluster_ids: np.ndarray,
        eligible: np.ndarray,
        vectors: np.ndarray,
        pending_new: Iterable[int] = (),
    ) -> "_UserFaceCache":
        count = int(len(ids))
        cache = cls(dimension=dimension, capacity=max(1, count))
        if count:
            cache.ids[:count] = np.asarray(ids, dtype=np.int64)
            cache.cluster_ids[:count] = np.asarray(cluster_ids, dtype=np.int64)
            cache.eligible[:count] = np.asarray(eligible, dtype=bool)
            cache.vectors[:count] = np.asarray(vectors, dtype=np.float16)
            cache.size = count
            cache.max_id = int(cache.ids[count - 1])
        cache.pending_new = {int(value) for value in pending_new}
        cache.rebuild_index()
        return cache

    def _ensure_rows(self, extra: int) -> None:
        needed = self.size + int(extra)
        if needed <= self.ids.shape[0]:
            return
        capacity = max(needed, self.ids.shape[0] * 2)
        ids = np.empty(capacity, dtype=np.int64)
        cluster_ids = np.empty(capacity, dtype=np.int64)
        eligible = np.zeros(capacity, dtype=bool)
        vectors = np.empty((capacity, self.dimension), dtype=np.float16)
        if self.size:
            ids[: self.size] = self.ids[: self.size]
            cluster_ids[: self.size] = self.cluster_ids[: self.size]
            eligible[: self.size] = self.eligible[: self.size]
            vectors[: self.size] = self.vectors[: self.size]
        self.ids, self.cluster_ids, self.eligible, self.vectors = (
            ids,
            cluster_ids,
            eligible,
            vectors,
        )

    def _ensure_clusters(self, extra: int = 1) -> None:
        needed = max(1, self.cluster_count + int(extra))
        current = self.cluster_row_ids.shape[0]
        if needed <= current:
            return
        capacity = max(needed, current * 2)
        row_ids = np.empty(capacity, dtype=np.int64)
        active = np.zeros(capacity, dtype=bool)
        counts = np.zeros(capacity, dtype=np.int32)
        sums = np.zeros((capacity, self.dimension), dtype=np.float32)
        centroids = np.zeros((capacity, self.dimension), dtype=np.float32)
        if self.cluster_count:
            count = self.cluster_count
            row_ids[:count] = self.cluster_row_ids[:count]
            active[:count] = self.cluster_active[:count]
            counts[:count] = self.cluster_counts[:count]
            sums[:count] = self.cluster_sums[:count]
            centroids[:count] = self.cluster_centroids[:count]
        self.cluster_row_ids, self.cluster_active, self.cluster_counts = row_ids, active, counts
        self.cluster_sums, self.cluster_centroids = sums, centroids

    def append_parsed(
        self,
        parsed: tuple[int, int, bool, np.ndarray | None],
        *,
        mark_new: bool = False,
        update_index: bool = True,
    ) -> int:
        face_id, cluster_id, eligible, vector = parsed
        self._ensure_rows(1)
        position = self.size
        self.ids[position] = face_id
        self.cluster_ids[position] = cluster_id
        self.eligible[position] = eligible
        if eligible and vector is not None:
            self.vectors[position] = vector
        else:
            self.vectors[position] = 0
        self.size += 1
        if face_id > self.max_id:
            self.max_id = int(face_id)
        if update_index and eligible and cluster_id > 0:
            self.add_member_vector(
                cluster_id, self.vectors[position].astype(np.float32), position
            )
        if mark_new and eligible and cluster_id == 0:
            self.pending_new.add(int(face_id))
        self.dirty = True
        return position

    def add_member_vector(
        self, cluster_id: int, vector: np.ndarray, position: int | None = None
    ) -> None:
        row = self.cluster_to_row.get(int(cluster_id))
        if row is None:
            self._ensure_clusters(1)
            row = self.cluster_count
            self.cluster_count += 1
            self.cluster_to_row[int(cluster_id)] = row
            self.cluster_row_ids[row] = int(cluster_id)
            self.cluster_active[row] = True
            self.cluster_counts[row] = 0
            self.cluster_sums[row] = 0
            self.cluster_centroids[row] = 0
            self.members[int(cluster_id)] = []
        if position is not None:
            self.members.setdefault(int(cluster_id), []).append(int(position))
        self.cluster_sums[row] += vector.astype(np.float32, copy=False)
        self.cluster_counts[row] += 1
        norm = float(np.linalg.norm(self.cluster_sums[row]))
        if norm > 0:
            self.cluster_centroids[row] = self.cluster_sums[row] / norm
        self.cluster_active[row] = True

    def rebuild_index(self) -> None:
        self.cluster_to_row = {}
        self.members = {}
        self.cluster_count = 0
        self.cluster_active[:] = False
        positions = np.flatnonzero(
            self.eligible[: self.size] & (self.cluster_ids[: self.size] > 0)
        )
        if positions.size == 0:
            return
        cluster_values = self.cluster_ids[positions].astype(np.int64)
        unique, inverse = np.unique(cluster_values, return_inverse=True)
        need = int(unique.size)
        self._ensure_clusters(max(0, need - self.cluster_count))
        self.cluster_count = need
        self.cluster_row_ids[:need] = unique
        self.cluster_active[:need] = True
        self.cluster_counts[:need] = 0
        self.cluster_sums[:need] = 0
        self.cluster_centroids[:need] = 0
        self.cluster_to_row = {int(cid): row for row, cid in enumerate(unique.tolist())}
        vectors = self.vectors[positions].astype(np.float32)
        np.add.at(self.cluster_sums[:need], inverse, vectors)
        self.cluster_counts[:need] = np.bincount(inverse, minlength=need).astype(np.int32)
        norms = np.linalg.norm(self.cluster_sums[:need], axis=1, keepdims=True)
        non_zero = norms[:, 0] > 0
        centroids = np.zeros((need, self.dimension), dtype=np.float32)
        if np.any(non_zero):
            centroids[non_zero] = self.cluster_sums[:need][non_zero] / norms[non_zero]
        self.cluster_centroids[:need] = centroids
        for position, cluster_id in zip(positions.tolist(), cluster_values.tolist()):
            self.members.setdefault(int(cluster_id), []).append(int(position))

    def prune_pending(self) -> None:
        if not self.pending_new:
            return
        positions, found = _resolve_ids(self, sorted(self.pending_new))
        keep: set[int] = set()
        for position, ok in zip(positions.tolist(), found.tolist()):
            if (
                ok
                and self.eligible[position]
                and int(self.cluster_ids[position]) == 0
            ):
                keep.add(int(self.ids[position]))
        self.pending_new = keep


class SmartFaceGrouper:
    """Group Nextcloud face detections incrementally with the package grouper."""

    def __init__(
        self,
        *,
        threshold: float | None = None,
        margin: float | None = None,
        core_min_size: int | None = None,
        min_cluster_size: int | None = None,
        min_detection_size: float | None = None,
        min_votes: int | None = None,
        k_neighbors: int | None = None,
        weak_threshold: float | None = None,
        batch_size: int | None = None,
        interval: float | None = None,
        sync_interval: float | None = None,
        rematch_interval: float | None = None,
        merge_interval: float | None = None,
        merge_after_groups_interval: float | None = None,
        merge_tolerance: float | None = None,
        merge_min_fraction: float | None = None,
        merge_full_cluster_limit: int | None = None,
        cache_save_interval: float | None = None,
        full_regroup_limit: int | None = None,
        cache_dir: Path | str | None = None,
    ) -> None:
        data_dir = configure_package_env()
        load_local_env()

        from face_core.face_grouping import (  # noqa: PLC0415
            DEFAULT_CORE_MIN_SIZE,
            DEFAULT_NEIGHBOR_COUNT,
            DEFAULT_WEAK_MARGIN,
            assign_new_faces_incremental,
            group_embeddings_staged,
        )
        from face_core.settings_store import (  # noqa: PLC0415
            active_grouping_margin,
            active_grouping_threshold,
        )

        self._group_fn = group_embeddings_staged
        self._assign_fn = assign_new_faces_incremental
        self.threshold = (
            float(threshold) if threshold is not None else float(active_grouping_threshold())
        )
        self.margin = float(margin) if margin is not None else float(active_grouping_margin())
        raw_weak_threshold = (
            weak_threshold
            if weak_threshold is not None
            else os.environ.get("SMARTFACE_GROUPING_WEAK_THRESHOLD", "").strip()
        )
        if raw_weak_threshold not in (None, ""):
            self.weak_threshold = max(
                0.0, min(self.threshold, float(raw_weak_threshold))
            )
        else:
            raw_weak_margin = (
                os.environ.get("SMARTFACE_GROUPING_WEAK_MARGIN", "").strip()
            )
            weak_margin = (
                float(raw_weak_margin) if raw_weak_margin else float(DEFAULT_WEAK_MARGIN)
            )
            self.weak_threshold = max(0.0, self.threshold - max(0.0, weak_margin))
        self.core_min_size = (
            int(core_min_size)
            if core_min_size is not None
            else int(os.environ.get("SMARTFACE_GROUPING_CORE_MIN_SIZE", DEFAULT_CORE_MIN_SIZE))
        )
        self.min_cluster_size = (
            int(min_cluster_size)
            if min_cluster_size is not None
            else int(os.environ.get("SMARTFACE_GROUPING_MIN_CLUSTER_SIZE", "2"))
        )
        self.min_detection_size = (
            float(min_detection_size)
            if min_detection_size is not None
            else float(
                os.environ.get(
                    "SMARTFACE_GROUPING_MIN_DETECTION_SIZE", _MIN_DETECTION_SIZE_DEFAULT
                )
            )
        )
        self.min_votes = (
            int(min_votes)
            if min_votes is not None
            else int(os.environ.get("SMARTFACE_GROUPING_MIN_VOTES", "2"))
        )
        self.k_neighbors = (
            int(k_neighbors)
            if k_neighbors is not None
            else int(
                os.environ.get("SMARTFACE_GROUPING_K_NEIGHBORS", DEFAULT_NEIGHBOR_COUNT)
            )
        )
        self.batch_size = max(
            1,
            int(
                batch_size
                if batch_size is not None
                else os.environ.get("SMARTFACE_GROUPING_BATCH_SIZE", "500")
            ),
        )
        self.interval = max(
            1.0,
            float(
                interval
                if interval is not None
                else os.environ.get("SMARTFACE_GROUPING_INTERVAL", "5")
            ),
        )
        self.sync_interval = max(
            5.0,
            float(
                sync_interval
                if sync_interval is not None
                else os.environ.get("SMARTFACE_GROUPING_SYNC_INTERVAL", "300")
            ),
        )
        self.rematch_interval = max(
            0.0,
            float(
                rematch_interval
                if rematch_interval is not None
                else os.environ.get("SMARTFACE_GROUPING_REMATCH_INTERVAL", "86400")
            ),
        )
        self.merge_interval = max(
            0.0,
            float(
                merge_interval
                if merge_interval is not None
                else os.environ.get("SMARTFACE_GROUPING_MERGE_INTERVAL", "86400")
            ),
        )
        self.merge_after_groups_interval = max(
            0.0,
            float(
                merge_after_groups_interval
                if merge_after_groups_interval is not None
                else os.environ.get("SMARTFACE_GROUPING_MERGE_AFTER_GROUPS_INTERVAL", "60")
            ),
        )
        self.merge_tolerance = max(
            0.0,
            float(
                merge_tolerance
                if merge_tolerance is not None
                else os.environ.get("SMARTFACE_GROUPING_MERGE_TOLERANCE", "0.07")
            ),
        )
        self.merge_min_fraction = min(
            1.0,
            max(
                0.5,
                float(
                    merge_min_fraction
                    if merge_min_fraction is not None
                    else os.environ.get("SMARTFACE_GROUPING_MERGE_MIN_FRACTION", "0.80")
                ),
            ),
        )
        self.merge_full_cluster_limit = max(
            0,
            int(
                merge_full_cluster_limit
                if merge_full_cluster_limit is not None
                else os.environ.get("SMARTFACE_GROUPING_MERGE_FULL_CLUSTER_LIMIT", "20000")
            ),
        )
        self.cache_save_interval = max(
            0.0,
            float(
                cache_save_interval
                if cache_save_interval is not None
                else os.environ.get("SMARTFACE_GROUPING_CACHE_SAVE_INTERVAL", "60")
            ),
        )
        self.full_regroup_limit = int(
            full_regroup_limit
            if full_regroup_limit is not None
            else os.environ.get("SMARTFACE_GROUPING_FULL_REGROUP_LIMIT", "50000")
        )
        self.algorithm_version = _ALGORITHM_VERSION
        self.dimension = int(
            os.environ.get("SMARTFACE_GROUPING_DIMENSION", str(_DEFAULT_DIMENSION))
        )
        self.prefix = self._table_prefix()
        self.database = os.environ.get("NEXTCLOUD_DB_NAME", "")
        self.user = os.environ.get("NEXTCLOUD_DB_USER", "")
        self.password = os.environ.get("NEXTCLOUD_DB_PASSWORD", "")
        self.socket = os.environ.get("NEXTCLOUD_DB_SOCKET", "/run/mariadbd/mysqld.sock")

        raw_cache_dir = (
            cache_dir
            if cache_dir is not None
            else os.environ.get("SMARTFACE_GROUPING_CACHE_DIR")
            or str(Path(data_dir) / "grouping_cache")
        )
        self.cache_dir: Path | None
        try:
            directory = Path(raw_cache_dir).expanduser()
            directory.mkdir(parents=True, exist_ok=True)
            self.cache_dir = directory
        except OSError as exc:
            LOGGER.warning("smart-face grouping cache directory unavailable: %s", exc)
            self.cache_dir = None

        self._caches: dict[str, _UserFaceCache] = {}
        self._synced_users: set[str] = set()
        self._last_status: dict[str, tuple[int, int, int]] = {}
        self._last_global_max = -1
        self._last_sync_check = 0.0
        self._last_cache_save: dict[str, float] = {}
        self._last_rematch: dict[str, float] = {}
        self._last_merge: dict[str, float] = {}
        self._pending_full_merge: set[str] = set()
        self._contact_supported_cache: bool | None = None
        self._warned_large_users: set[str] = set()
        self._reconcile_state_path = (
            self.cache_dir / "reconcile_state.json" if self.cache_dir else None
        )
        self._reconciled_users = self._load_reconcile_state()

    @staticmethod
    def _table_prefix() -> str:
        prefix = os.environ.get("NEXTCLOUD_DB_PREFIX", "oc_")
        if not _PREFIX_RE.match(prefix):
            raise ValueError(f"invalid database table prefix: {prefix!r}")
        return prefix

    # ------------------------------------------------------------------
    # Cache persistence
    # ------------------------------------------------------------------
    def _cache_path(self, user_id: str) -> Path | None:
        if self.cache_dir is None:
            return None
        token = hashlib.sha256(
            f"{self.database}|{self.prefix}|{user_id}".encode("utf-8")
        ).hexdigest()[:20]
        return self.cache_dir / f"faces_{token}.npz"

    def _read_cache_file(self, user_id: str) -> _UserFaceCache | None:
        path = self._cache_path(user_id)
        if path is None or not path.is_file():
            return None
        try:
            with np.load(path, allow_pickle=False) as data:
                raw_meta = data["meta"].item()
                if isinstance(raw_meta, bytes):
                    raw_meta = raw_meta.decode("utf-8")
                meta = json.loads(str(raw_meta))
                if (
                    meta.get("database") != self.database
                    or meta.get("prefix") != self.prefix
                    or str(meta.get("user_id")) != user_id
                    or int(meta.get("dimension", 0)) != self.dimension
                ):
                    return None
                ids = np.asarray(data["ids"], dtype=np.int64)
                cluster_ids = np.asarray(data["cluster_ids"], dtype=np.int64)
                eligible = np.asarray(data["eligible"], dtype=bool)
                vectors = np.asarray(data["vectors"], dtype=np.float16)
                if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
                    return None
                if not (len(ids) == len(cluster_ids) == len(eligible) == len(vectors)):
                    return None
                pending = (
                    np.asarray(data["pending_new"], dtype=np.int64)
                    if "pending_new" in data.files
                    else np.empty(0, dtype=np.int64)
                )
            cache = _UserFaceCache.build(
                self.dimension, ids, cluster_ids, eligible, vectors, pending.tolist()
            )
            cache.prune_pending()
            return cache
        except Exception as exc:  # noqa: BLE001 - corrupt cache is rebuilt from DB
            LOGGER.warning("Could not read grouping cache %s: %s", path, exc)
            return None

    def _write_cache_file(self, user_id: str, cache: _UserFaceCache) -> None:
        path = self._cache_path(user_id)
        if path is None:
            return
        if cache.size == 0:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
            return
        meta = {
            "database": self.database,
            "prefix": self.prefix,
            "user_id": user_id,
            "dimension": self.dimension,
            "max_id": int(cache.max_id),
            "algorithm_version": self.algorithm_version,
        }
        temp = path.with_name(path.name + ".tmp.npz")
        try:
            size = cache.size
            np.savez(
                temp,
                meta=np.asarray(json.dumps(meta)),
                ids=cache.ids[:size],
                cluster_ids=cache.cluster_ids[:size],
                eligible=cache.eligible[:size],
                vectors=cache.vectors[:size],
                pending_new=np.asarray(sorted(cache.pending_new), dtype=np.int64),
            )
            os.replace(temp, path)
        except Exception as exc:  # noqa: BLE001 - persistence must never stop grouping
            LOGGER.warning("Could not save grouping cache %s: %s", path, exc)
            try:
                temp.unlink(missing_ok=True)
            except OSError:
                pass

    def _maybe_save_cache(
        self, user_id: str, cache: _UserFaceCache, *, force: bool = False
    ) -> None:
        if not cache.dirty:
            return
        now = time.monotonic()
        if (
            not force
            and cache.size > 5000
            and now - self._last_cache_save.get(user_id, 0.0) < self.cache_save_interval
        ):
            return
        self._write_cache_file(user_id, cache)
        cache.dirty = False
        self._last_cache_save[user_id] = now

    def _load_reconcile_state(self) -> set[str]:
        if self._reconcile_state_path is None or not self._reconcile_state_path.is_file():
            return set()
        try:
            data = json.loads(self._reconcile_state_path.read_text(encoding="utf-8"))
            if data.get("algorithm") != self.algorithm_version:
                return set()
            return {str(user) for user in data.get("users") or []}
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not read grouping reconcile state: %s", exc)
            return set()

    def _save_reconcile_state(self) -> None:
        if self._reconcile_state_path is None:
            return
        try:
            temp = self._reconcile_state_path.with_name(
                self._reconcile_state_path.name + ".tmp"
            )
            temp.write_text(
                json.dumps(
                    {
                        "algorithm": self.algorithm_version,
                        "users": sorted(self._reconciled_users),
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            os.replace(temp, self._reconcile_state_path)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("Could not save grouping reconcile state: %s", exc)

    # ------------------------------------------------------------------
    # Database helpers
    # ------------------------------------------------------------------
    def _connect(self):
        if not (self.database and self.user and self.password):
            raise RuntimeError(
                "Nextcloud database settings are missing; set NEXTCLOUD_DB_NAME, "
                "NEXTCLOUD_DB_USER and NEXTCLOUD_DB_PASSWORD in the local .env"
            )
        import pymysql  # noqa: PLC0415

        return pymysql.connect(
            unix_socket=self.socket,
            user=self.user,
            password=self.password,
            database=self.database,
            charset="utf8mb4",
            autocommit=False,
            connect_timeout=5,
            cursorclass=pymysql.cursors.DictCursor,
        )

    def _contact_supported(self, conn) -> bool:
        if self._contact_supported_cache is not None:
            return self._contact_supported_cache
        supported = False
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT COUNT(*) AS n FROM information_schema.COLUMNS "
                    "WHERE TABLE_SCHEMA = DATABASE() AND TABLE_NAME = %s "
                    "AND COLUMN_NAME = 'contact_uid'",
                    (f"{self.prefix}recognize_face_clusters",),
                )
                row = cursor.fetchone()
                count = row.get("n") if isinstance(row, dict) else row[0]
                supported = bool(int(count or 0))
        except Exception:  # noqa: BLE001 - old schema has no contact columns
            supported = False
        self._contact_supported_cache = supported
        return supported

    def _cluster_metadata(self, conn, user_id: str) -> dict[int, dict[str, Any]]:
        columns = "id, title"
        if self._contact_supported(conn):
            columns += ", contact_uid"
        with conn.cursor() as cursor:
            cursor.execute(
                f"SELECT {columns} FROM {self.prefix}recognize_face_clusters "
                "WHERE user_id = %s",
                (user_id,),
            )
            rows = cursor.fetchall()
        metadata: dict[int, dict[str, Any]] = {}
        for row in rows:
            cluster_id = int(row["id"])
            contact = row.get("contact_uid")
            metadata[cluster_id] = {
                "title": str(row.get("title") or ""),
                "contact_uid": str(contact) if contact not in (None, "") else None,
            }
        return metadata

    @staticmethod
    def _is_protected(info: dict[str, Any]) -> bool:
        return bool(info.get("title", "").strip()) or bool(info.get("contact_uid"))

    def _user_statuses(self, conn) -> dict[str, tuple[int, int, int]]:
        with conn.cursor() as cursor:
            cursor.execute(
                f"SELECT user_id, COUNT(*) AS n, COALESCE(MAX(id), 0) AS max_id "
                f"FROM {self.prefix}recognize_face_detections GROUP BY user_id"
            )
            detection_rows = cursor.fetchall()
            cursor.execute(
                f"SELECT user_id, COUNT(*) AS cluster_count "
                f"FROM {self.prefix}recognize_face_clusters GROUP BY user_id"
            )
            cluster_rows = cursor.fetchall()
        cluster_counts = {
            str(row["user_id"]): int(row["cluster_count"]) for row in cluster_rows
        }
        statuses: dict[str, tuple[int, int, int]] = {}
        for row in detection_rows:
            user_id = str(row["user_id"])
            statuses[user_id] = (
                int(row["n"]),
                int(row["max_id"]),
                cluster_counts.get(user_id, 0),
            )
        for user_id, cluster_count in cluster_counts.items():
            if user_id not in statuses:
                statuses[user_id] = (0, 0, cluster_count)
        return statuses

    def _parse_row(
        self, row: dict[str, Any], dimension: int
    ) -> tuple[int, int, bool, np.ndarray | None] | None:
        try:
            face_id = int(row["id"])
            width = float(row.get("width") or 0.0)
            height = float(row.get("height") or 0.0)
            raw_cluster = row.get("cluster_id")
            cluster_id = int(raw_cluster) if raw_cluster is not None else 0
            cluster_id = cluster_id if cluster_id > 0 else 0
        except (KeyError, TypeError, ValueError):
            return None
        if width < self.min_detection_size or height < self.min_detection_size:
            return face_id, cluster_id, False, None
        try:
            raw_vector = row.get("face_vector")
            if isinstance(raw_vector, (bytes, bytearray)):
                raw_vector = raw_vector.decode("utf-8")
            data = json.loads(raw_vector) if isinstance(raw_vector, str) else raw_vector
            vector = np.asarray(data, dtype=np.float32)
            if vector.ndim != 1 or vector.size != dimension:
                return face_id, cluster_id, False, None
            if not np.all(np.isfinite(vector)):
                return face_id, cluster_id, False, None
            norm = float(np.linalg.norm(vector))
            if norm <= 0.0:
                return face_id, cluster_id, False, None
            return face_id, cluster_id, True, (vector / norm).astype(np.float16)
        except (TypeError, ValueError, json.JSONDecodeError):
            return face_id, cluster_id, False, None

    def _load_cache_from_db(self, conn, user_id: str) -> _UserFaceCache:
        import pymysql  # noqa: PLC0415

        cache = _UserFaceCache(dimension=self.dimension)
        cursor = conn.cursor(pymysql.cursors.SSDictCursor)
        try:
            cursor.execute(
                "SELECT id, cluster_id, width, height, face_vector "
                f"FROM {self.prefix}recognize_face_detections "
                "WHERE user_id = %s ORDER BY id",
                (user_id,),
            )
            for row in cursor:
                parsed = self._parse_row(row, self.dimension)
                if parsed is not None:
                    cache.append_parsed(parsed, mark_new=False, update_index=False)
        finally:
            cursor.close()
        cache.rebuild_index()
        return cache

    def _fetch_rows_by_ids(
        self, conn, user_id: str, ids: Sequence[int]
    ) -> dict[int, dict[str, Any]]:
        rows: dict[int, dict[str, Any]] = {}
        for start in range(0, len(ids), 400):
            chunk = list(ids[start : start + 400])
            if not chunk:
                continue
            placeholders = ",".join(["%s"] * len(chunk))
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT id, cluster_id, width, height, face_vector "
                    f"FROM {self.prefix}recognize_face_detections "
                    f"WHERE user_id = %s AND id IN ({placeholders})",
                    [user_id, *chunk],
                )
                for row in cursor.fetchall():
                    rows[int(row["id"])] = row
        return rows

    def _update_detections_cluster(
        self, conn, user_id: str, cluster_id: int, ids: Sequence[int]
    ) -> None:
        id_list = [int(value) for value in ids]
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            placeholders = ",".join(["%s"] * len(chunk))
            with conn.cursor() as cursor:
                cursor.execute(
                    f"UPDATE {self.prefix}recognize_face_detections "
                    f"SET cluster_id = %s WHERE user_id = %s AND id IN ({placeholders})",
                    [int(cluster_id), user_id, *chunk],
                )

    def _update_detections_ungrouped(
        self, conn, user_id: str, ids: Sequence[int]
    ) -> None:
        id_list = [int(value) for value in ids]
        for start in range(0, len(id_list), 500):
            chunk = id_list[start : start + 500]
            placeholders = ",".join(["%s"] * len(chunk))
            with conn.cursor() as cursor:
                cursor.execute(
                    f"UPDATE {self.prefix}recognize_face_detections "
                    f"SET cluster_id = NULL WHERE user_id = %s AND id IN ({placeholders})",
                    [user_id, *chunk],
                )

    def _insert_cluster(self, conn, user_id: str, title: str = "") -> int:
        with conn.cursor() as cursor:
            cursor.execute(
                f"INSERT INTO {self.prefix}recognize_face_clusters (title, user_id) "
                "VALUES (%s, %s)",
                (title, user_id),
            )
            return int(cursor.lastrowid)

    def _delete_clusters(self, conn, user_id: str, cluster_ids: Sequence[int]) -> None:
        ids = [int(value) for value in cluster_ids]
        if not ids:
            return
        for start in range(0, len(ids), 500):
            chunk = ids[start : start + 500]
            placeholders = ",".join(["%s"] * len(chunk))
            with conn.cursor() as cursor:
                cursor.execute(
                    f"DELETE FROM {self.prefix}recognize_face_clusters "
                    f"WHERE user_id = %s AND id IN ({placeholders})",
                    [user_id, *chunk],
                )

    def _delete_empty_untitled_clusters(
        self,
        conn,
        user_id: str,
        candidate_ids: Iterable[int],
        cache: _UserFaceCache,
    ) -> int:
        candidates = {
            int(cid)
            for cid in candidate_ids
            if int(cid) > 0 and int(cid) not in cache.members
        }
        if not candidates:
            return 0
        metadata = self._cluster_metadata(conn, user_id)
        to_delete = [
            cid
            for cid in candidates
            if cid in metadata and not self._is_protected(metadata[cid])
        ]
        if to_delete:
            self._delete_clusters(conn, user_id, to_delete)
            _log(
                "smart-face grouping: user=%s removed %d empty untitled clusters",
                user_id,
                len(to_delete),
            )
        return len(to_delete)

    def _write_appconfig(self, conn) -> None:
        now = str(int(time.time()))
        with conn.cursor() as cursor:
            for key, value in (
                ("clusterFaces.status", "true"),
                ("clusterFaces.lastRun", now),
            ):
                cursor.execute(
                    f"INSERT INTO {self.prefix}appconfig (appid, configkey, configvalue) "
                    "VALUES ('recognize', %s, %s) "
                    "ON DUPLICATE KEY UPDATE configvalue = VALUES(configvalue)",
                    (key, value),
                )
        conn.commit()

    def _handle_user_empty(self, conn, user_id: str) -> bool:
        cache = self._caches.pop(user_id, None)
        self._synced_users.discard(user_id)
        self._pending_full_merge.discard(user_id)
        path = self._cache_path(user_id)
        if path is not None:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass
        metadata = self._cluster_metadata(conn, user_id)
        to_delete = [
            cid for cid, info in metadata.items() if not self._is_protected(info)
        ]
        if to_delete:
            self._delete_clusters(conn, user_id, to_delete)
            conn.commit()
        _log(
            "smart-face grouping: user=%s has no detections, removed %d empty untitled clusters",
            user_id,
            len(to_delete),
        )
        return bool(to_delete)

    # ------------------------------------------------------------------
    # Incremental cache synchronisation
    # ------------------------------------------------------------------
    def _sync_cache_ids(
        self, conn, user_id: str, cache: _UserFaceCache, *, mark_missing_new: bool = True
    ) -> _UserFaceCache:
        import pymysql  # noqa: PLC0415

        cursor = conn.cursor(pymysql.cursors.SSCursor)
        try:
            cursor.execute(
                f"SELECT id, cluster_id FROM {self.prefix}recognize_face_detections "
                "WHERE user_id = %s ORDER BY id",
                (user_id,),
            )
            db_ids: list[int] = []
            db_cids: list[int] = []
            for row in cursor:
                db_ids.append(int(row[0]))
                raw_cluster = row[1]
                cluster_id = int(raw_cluster) if raw_cluster is not None else 0
                db_cids.append(cluster_id if cluster_id > 0 else 0)
        finally:
            cursor.close()
        ids_array = np.asarray(db_ids, dtype=np.int64)
        cids_array = np.asarray(db_cids, dtype=np.int64)
        size = cache.size

        if size == 0 and len(db_ids) > 0:
            loaded = self._load_cache_from_db(conn, user_id)
            if mark_missing_new:
                loaded.prune_pending()
            return loaded
        if size == 0 and len(db_ids) == 0:
            return cache

        old_ids = cache.ids[:size].copy()
        positions = np.searchsorted(old_ids, ids_array)
        found = positions < size
        clipped = np.clip(positions, 0, size - 1)
        found[found] &= old_ids[clipped[found]] == ids_array[found]
        old_positions = clipped[found]
        missing_ids = ids_array[~found]
        removed_count = size - int(old_positions.size)

        if missing_ids.size == 0 and removed_count == 0:
            if not np.array_equal(cache.cluster_ids[:size], cids_array):
                old_cids = cache.cluster_ids[:size].copy()
                cache.cluster_ids[:size] = cids_array
                cache.prune_pending()
                cache.rebuild_index()
                cache.dirty = True
                released = {
                    int(cid)
                    for cid in old_cids[old_cids > 0]
                    if int(cid) not in cache.members
                }
                if self._delete_empty_untitled_clusters(
                    conn, user_id, released, cache
                ):
                    conn.commit()
            return cache

        rows_by_id = (
            self._fetch_rows_by_ids(conn, user_id, missing_ids.tolist())
            if missing_ids.size
            else {}
        )
        total = len(ids_array)
        new_cache = _UserFaceCache(dimension=cache.dimension, capacity=total)
        new_cache.ids[:total] = ids_array
        new_cache.cluster_ids[:total] = cids_array
        new_cache.eligible[:total] = False
        new_cache.vectors[:total] = 0
        new_cache.size = total
        new_cache.max_id = int(ids_array[-1]) if total else 0

        if old_positions.size:
            found_positions = np.flatnonzero(found)
            new_cache.eligible[found_positions] = cache.eligible[old_positions]
            new_cache.vectors[found_positions] = cache.vectors[old_positions]
        for db_index in np.flatnonzero(~found).tolist():
            face_id = int(ids_array[db_index])
            row = rows_by_id.get(face_id)
            if row is None:
                continue
            parsed = self._parse_row(row, cache.dimension)
            if parsed is None:
                continue
            _fid, _cid, eligible, vector = parsed
            new_cache.eligible[db_index] = eligible
            if eligible and vector is not None:
                new_cache.vectors[db_index] = vector
            if mark_missing_new and eligible and int(cids_array[db_index]) == 0:
                new_cache.pending_new.add(face_id)
        new_cache.pending_new |= {
            int(value)
            for value in cache.pending_new
        }
        new_cache.prune_pending()
        new_cache.rebuild_index()
        new_cache.dirty = True

        if removed_count:
            removed_positions = np.setdiff1d(np.arange(size), old_positions)
            removed_cids = {
                int(cid)
                for cid in cache.cluster_ids[:size][removed_positions]
                if int(cid) > 0 and int(cid) not in new_cache.members
            }
            if removed_cids and self._delete_empty_untitled_clusters(
                conn, user_id, removed_cids, new_cache
            ):
                conn.commit()
        return new_cache

    def _append_new_rows_fast(
        self, conn, user_id: str, cache: _UserFaceCache
    ) -> dict[str, Any]:
        summary = self._empty_summary()
        while True:
            with conn.cursor() as cursor:
                cursor.execute(
                    "SELECT id, cluster_id, width, height, face_vector "
                    f"FROM {self.prefix}recognize_face_detections "
                    "WHERE user_id = %s AND id > %s ORDER BY id LIMIT %s",
                    (user_id, int(cache.max_id), int(self.batch_size)),
                )
                rows = cursor.fetchall()
            if not rows:
                break
            last_id = int(cache.max_id)
            for row in rows:
                parsed = self._parse_row(row, cache.dimension)
                if parsed is not None:
                    cache.append_parsed(parsed, mark_new=True, update_index=True)
                last_id = max(last_id, int(row["id"]))
            cache.max_id = last_id
            chunk_summary = self._process_pending(conn, user_id, cache)
            summary = self._merge_summary(summary, chunk_summary)
            if len(rows) < self.batch_size:
                break
        return summary

    # ------------------------------------------------------------------
    # Incremental assignment
    # ------------------------------------------------------------------
    def _shortlist_clusters(
        self, cache: _UserFaceCache, new_matrix: np.ndarray
    ) -> dict[int, dict[str, Any]]:
        count = cache.cluster_count
        if count <= 0:
            return {}
        active_rows = np.flatnonzero(cache.cluster_active[:count])
        if active_rows.size == 0:
            return {}
        sims = new_matrix @ cache.cluster_centroids[active_rows].T
        top_count = min(int(active_rows.size), 12)
        candidates: set[int] = set()
        for row_index in range(new_matrix.shape[0]):
            row_sims = sims[row_index]
            if active_rows.size > top_count:
                columns = np.argpartition(row_sims, -top_count)[-top_count:].tolist()
            else:
                columns = list(range(active_rows.size))
            for column in columns:
                if float(row_sims[column]) >= self.threshold - 1e-6:
                    candidates.add(int(active_rows[column]))
        payload: dict[int, dict[str, Any]] = {}
        for row in candidates:
            cluster_id = int(cache.cluster_row_ids[row])
            positions = cache.members.get(cluster_id) or []
            if not positions:
                continue
            position_array = np.asarray(positions, dtype=np.int64)
            payload[cluster_id] = {
                "members": cache.vectors[position_array].astype(np.float32),
                "centroid": cache.cluster_centroids[row].astype(np.float32, copy=True),
            }
        return payload

    def _shortlist_ungrouped(
        self,
        cache: _UserFaceCache,
        new_matrix: np.ndarray,
        *,
        exclude_ids: set[int],
    ) -> list[int]:
        ungrouped = np.flatnonzero(
            cache.eligible[: cache.size] & (cache.cluster_ids[: cache.size] == 0)
        )
        if ungrouped.size == 0:
            return []
        if exclude_ids:
            exclude_positions, exclude_found = _resolve_ids(cache, exclude_ids)
            excluded = exclude_positions[exclude_found]
            if excluded.size:
                ungrouped = ungrouped[~np.isin(ungrouped, excluded)]
        if ungrouped.size == 0:
            return []

        k_old = max(1, int(self.k_neighbors))
        heaps: list[list[tuple[float, int]]] = [[] for _ in range(new_matrix.shape[0])]
        chunk_size = 4096
        for start in range(0, ungrouped.size, chunk_size):
            chunk = ungrouped[start : start + chunk_size]
            old_matrix = cache.vectors[chunk].astype(np.float32)
            sims = new_matrix @ old_matrix.T
            for row_index in range(new_matrix.shape[0]):
                row_sims = sims[row_index]
                if chunk.size > k_old:
                    columns = np.argpartition(row_sims, -k_old)[-k_old:]
                else:
                    columns = np.arange(chunk.size)
                heap = heaps[row_index]
                for column in columns.tolist():
                    similarity = float(row_sims[column])
                    if similarity < self.weak_threshold - 1e-6:
                        continue
                    position = int(chunk[column])
                    entry = (similarity, position)
                    if len(heap) < k_old:
                        heapq.heappush(heap, entry)
                    elif entry > heap[0]:
                        heapq.heapreplace(heap, entry)
        selected: set[int] = set()
        for heap in heaps:
            selected.update(position for _similarity, position in heap)
        return sorted(selected)

    def _process_pending(
        self, conn, user_id: str, cache: _UserFaceCache
    ) -> dict[str, Any]:
        summary = self._empty_summary()
        while cache.pending_new:
            pending_ids = sorted(cache.pending_new)
            positions, found = _resolve_ids(cache, pending_ids)
            valid_positions: list[int] = []
            for position, ok in zip(positions.tolist(), found.tolist()):
                if (
                    ok
                    and cache.eligible[position]
                    and int(cache.cluster_ids[position]) == 0
                ):
                    valid_positions.append(position)
            valid_ids = {int(cache.ids[position]) for position in valid_positions}
            cache.pending_new -= cache.pending_new - valid_ids
            if not valid_positions:
                break

            batch_positions = valid_positions[: self.batch_size]
            batch_id_list = [int(cache.ids[position]) for position in batch_positions]
            batch_id_set = set(batch_id_list)
            batch_face_ids = [str(value) for value in batch_id_list]
            new_matrix = _normalise_rows(
                cache.vectors[batch_positions].astype(np.float32)
            )
            existing_payload = self._shortlist_clusters(cache, new_matrix)
            old_positions = self._shortlist_ungrouped(
                cache, new_matrix, exclude_ids=set(cache.pending_new)
            )
            old_face_ids = [str(int(cache.ids[position])) for position in old_positions]
            old_embeddings = [
                cache.vectors[position].astype(np.float32) for position in old_positions
            ]
            result = self._assign_fn(
                existing_payload,
                batch_face_ids,
                [new_matrix[row] for row in range(new_matrix.shape[0])],
                ungrouped_face_ids=old_face_ids,
                ungrouped_embeddings=old_embeddings,
                threshold=self.threshold,
                margin=self.margin,
                min_votes=self.min_votes,
                k_neighbors=self.k_neighbors,
                weak_threshold=self.weak_threshold,
                core_min_size=self.core_min_size,
            )

            db_written = False
            assigned_ids: set[int] = set()
            existing_updates: dict[int, list[int]] = defaultdict(list)
            for raw_face_id, raw_cluster_id in (
                result.get("existing_assignments") or {}
            ).items():
                try:
                    face_id = int(raw_face_id)
                    cluster_id = int(raw_cluster_id)
                except (TypeError, ValueError):
                    continue
                if face_id in batch_id_set and cluster_id > 0:
                    existing_updates[cluster_id].append(face_id)
            for cluster_id, face_ids in existing_updates.items():
                positions, found = _resolve_ids(cache, face_ids)
                updated: list[int] = []
                for position, ok in zip(positions.tolist(), found.tolist()):
                    if not ok or not cache.eligible[position]:
                        continue
                    face_id = int(cache.ids[position])
                    cache.cluster_ids[position] = cluster_id
                    cache.add_member_vector(
                        cluster_id,
                        cache.vectors[position].astype(np.float32),
                        position,
                    )
                    updated.append(face_id)
                if updated:
                    self._update_detections_cluster(conn, user_id, cluster_id, updated)
                    assigned_ids.update(updated)
                    db_written = True
                    summary["attached_existing"] += len(updated)

            for group in result.get("new_groups") or []:
                raw_group_ids: list[int] = []
                for raw_id in group.get("face_ids") or []:
                    try:
                        raw_group_ids.append(int(raw_id))
                    except (TypeError, ValueError):
                        continue
                positions, found = _resolve_ids(cache, raw_group_ids)
                eligible_ids: list[int] = []
                eligible_positions: list[int] = []
                for position, ok in zip(positions.tolist(), found.tolist()):
                    if (
                        ok
                        and cache.eligible[position]
                        and int(cache.cluster_ids[position]) == 0
                    ):
                        eligible_positions.append(position)
                        eligible_ids.append(int(cache.ids[position]))
                unique_ids = sorted(set(eligible_ids))
                if len(unique_ids) < self.min_cluster_size:
                    continue
                if not (set(unique_ids) & batch_id_set):
                    continue
                cluster_id = self._insert_cluster(conn, user_id, "")
                summary["created_cluster_ids"].append(cluster_id)
                for position in eligible_positions:
                    cache.cluster_ids[position] = cluster_id
                    cache.add_member_vector(
                        cluster_id,
                        cache.vectors[position].astype(np.float32),
                        position,
                    )
                    cache.pending_new.discard(int(cache.ids[position]))
                self._update_detections_cluster(conn, user_id, cluster_id, unique_ids)
                assigned_ids.update(unique_ids)
                summary["groups_created"] += 1
                db_written = True

            cache.pending_new.difference_update(batch_id_set)
            if db_written:
                conn.commit()
            summary["processed"] += len(batch_id_list)
            summary["assigned"] += len(assigned_ids)
            summary["unmatched"] += len(batch_id_set - assigned_ids)
            cache.dirty = True
        if summary["processed"]:
            summary["changed"] = True
        return summary

    # ------------------------------------------------------------------
    # Periodic ungrouped re-matching (Immich-style "missing" pass)
    # ------------------------------------------------------------------
    def _process_ungrouped_rematch(
        self, conn, user_id: str, cache: _UserFaceCache
    ) -> dict[str, Any]:
        summary = self._empty_summary()
        if cache.size == 0 or cache.cluster_count <= 0:
            return summary
        positions = np.flatnonzero(
            cache.eligible[: cache.size]
            & (cache.cluster_ids[: cache.size] == 0)
        )
        if positions.size == 0:
            return summary
        if cache.pending_new:
            pending_positions, pending_found = _resolve_ids(cache, cache.pending_new)
            pending_positions = pending_positions[pending_found]
            if pending_positions.size:
                positions = positions[~np.isin(positions, pending_positions)]
        if positions.size == 0:
            return summary

        checked = 0
        attached = 0
        db_written = False
        for start in range(0, positions.size, self.batch_size):
            chunk_positions = positions[start : start + self.batch_size]
            chunk_ids = [int(cache.ids[position]) for position in chunk_positions]
            chunk_face_ids = [str(value) for value in chunk_ids]
            new_matrix = _normalise_rows(
                cache.vectors[chunk_positions].astype(np.float32)
            )
            checked += len(chunk_ids)
            existing_payload = self._shortlist_clusters(cache, new_matrix)
            if not existing_payload:
                continue
            result = self._assign_fn(
                existing_payload,
                chunk_face_ids,
                [new_matrix[row] for row in range(new_matrix.shape[0])],
                threshold=self.threshold,
                margin=self.margin,
                min_votes=self.min_votes,
                k_neighbors=self.k_neighbors,
                weak_threshold=self.weak_threshold,
                core_min_size=self.core_min_size,
                create_groups=False,
            )
            existing_updates: dict[int, list[int]] = defaultdict(list)
            for raw_face_id, raw_cluster_id in (
                result.get("existing_assignments") or {}
            ).items():
                try:
                    face_id = int(raw_face_id)
                    cluster_id = int(raw_cluster_id)
                except (TypeError, ValueError):
                    continue
                if cluster_id > 0:
                    existing_updates[cluster_id].append(face_id)
            for cluster_id, face_ids in existing_updates.items():
                found_positions, found_mask = _resolve_ids(cache, face_ids)
                updated: list[int] = []
                for position, ok in zip(
                    found_positions.tolist(), found_mask.tolist()
                ):
                    if (
                        not ok
                        or not cache.eligible[position]
                        or int(cache.cluster_ids[position]) != 0
                    ):
                        continue
                    face_id = int(cache.ids[position])
                    cache.cluster_ids[position] = cluster_id
                    cache.add_member_vector(
                        cluster_id,
                        cache.vectors[position].astype(np.float32),
                        position,
                    )
                    updated.append(face_id)
                if updated:
                    self._update_detections_cluster(conn, user_id, cluster_id, updated)
                    attached += len(updated)
                    summary["attached_existing"] += len(updated)
                    db_written = True
        if db_written:
            conn.commit()
            cache.dirty = True
        summary["processed"] = checked
        summary["assigned"] = attached
        summary["unmatched"] = checked - attached
        summary["changed"] = bool(attached)
        return summary

    # ------------------------------------------------------------------
    # Conservative duplicate-cluster merging
    # ------------------------------------------------------------------
    @staticmethod
    def _merge_candidate_pairs(
        states: dict[int, dict[str, Any]], *, focus: set[int] | None
    ) -> dict[int, list[int]]:
        """Return canonical source -> target candidate pairs.

        A source is always the smaller cluster (or the higher-ID cluster when
        sizes are equal), so a merge always keeps the larger/older cluster ID.
        Candidates are shortlisted by centroid similarity; the member-level
        evidence check decides whether a pair is actually merged.
        """
        ids = sorted(states)
        if len(ids) < 2:
            return {}
        centroids = np.stack(
            [states[cid]["centroid"] for cid in ids]
        ).astype(np.float32, copy=False)
        count = len(ids)
        cluster_ids = np.asarray(ids, dtype=np.int64)
        index_of = {cid: index for index, cid in enumerate(ids)}
        pair_scores: dict[tuple[int, int], float] = {}

        def top_indices(
            scores: np.ndarray,
            candidate_indices: np.ndarray,
            limit: int,
            candidate_ids: np.ndarray | None = None,
        ) -> list[int]:
            if limit <= 0 or candidate_indices.size == 0:
                return []
            sort_ids = cluster_ids if candidate_ids is None else candidate_ids
            if candidate_indices.size <= limit:
                selected = candidate_indices
            else:
                candidate_scores = scores[candidate_indices]
                cutoff_index = candidate_scores.size - limit
                cutoff_score = np.partition(candidate_scores, cutoff_index)[cutoff_index]
                better = candidate_indices[candidate_scores > cutoff_score]
                tied = candidate_indices[candidate_scores == cutoff_score]
                tied_count = limit - better.size
                if tied.size > tied_count:
                    tied_ids = sort_ids[tied]
                    cutoff_id = np.partition(tied_ids, tied_count - 1)[tied_count - 1]
                    tied = tied[tied_ids <= cutoff_id]
                selected = np.concatenate((better, tied))
            return sorted(
                selected.tolist(),
                key=lambda index: (-float(scores[index]), int(sort_ids[index])),
            )

        def shortlist_indices(scores: np.ndarray, source_index: int) -> list[int]:
            top = top_indices(
                scores,
                np.arange(count, dtype=np.int64),
                min(count, _MERGE_CANDIDATE_TOP),
            )
            selected = [index for index in top if index != source_index]
            selected = selected[:_MERGE_CANDIDATE_TOP]
            extra = np.flatnonzero(scores >= _MERGE_CANDIDATE_FLOOR)
            if extra.size:
                extra = extra[extra != source_index]
                if selected:
                    extra = extra[
                        ~np.isin(extra, np.asarray(selected, dtype=np.int64))
                    ]
                selected.extend(
                    top_indices(
                        scores,
                        extra,
                        _MERGE_CANDIDATE_MAX - len(selected),
                    )
                )
            return selected

        def add_pair(left: int, right: int, similarity: float) -> None:
            if left == right or left not in states or right not in states:
                return
            left_size = int(states[left]["size"])
            right_size = int(states[right]["size"])
            if left_size < right_size or (left_size == right_size and left > right):
                source, target = left, right
            else:
                source, target = right, left
            edge = (source, target)
            pair_scores[edge] = max(similarity, pair_scores.get(edge, -1.0))

        if focus is not None:
            focus_ids = [cid for cid in ids if cid in focus]
            if not focus_ids:
                return {}
            for focus_cid in focus_ids:
                focus_index = index_of[focus_cid]
                sims = centroids @ centroids[focus_index]
                for index in shortlist_indices(sims, focus_index):
                    add_pair(focus_cid, ids[index], float(sims[index]))
        else:
            block_rows = max(1, min(count, 2_000_000 // max(1, count)))
            for start in range(0, count, block_rows):
                stop = min(count, start + block_rows)
                sims_block = centroids[start:stop] @ centroids.T
                for offset in range(stop - start):
                    row = sims_block[offset]
                    source_index = start + offset
                    source_cid = ids[source_index]
                    for index in shortlist_indices(row, source_index):
                        add_pair(source_cid, ids[index], float(row[index]))

        candidates_by_source: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for (source, target), similarity in pair_scores.items():
            candidates_by_source[source].append((target, similarity))
        pairs: dict[int, list[int]] = {}
        for source, candidates in candidates_by_source.items():
            target_ids = np.asarray([target for target, _ in candidates], dtype=np.int64)
            similarities = np.asarray(
                [similarity for _, similarity in candidates], dtype=np.float32
            )
            selected = top_indices(
                similarities,
                np.arange(len(candidates), dtype=np.int64),
                _MERGE_CANDIDATE_MAX,
                target_ids,
            )
            pairs[source] = [int(target_ids[index]) for index in selected]
        return pairs

    def _merge_pair_score(
        self,
        states: dict[int, dict[str, Any]],
        source_cid: int,
        target_cid: int,
        merge_threshold: float,
    ) -> tuple[int, float, float, int] | None:
        """Return a confidence score when a cluster pair clearly matches."""
        source = states.get(source_cid)
        target = states.get(target_cid)
        if source is None or target is None or source["size"] < 2:
            return None
        required_votes = min(max(1, int(self.min_votes)), int(target["size"]))
        source_matrix = source["matrix"]
        target_matrix = target["matrix"]
        if source_matrix.size == 0 or target_matrix.size == 0:
            return None
        face_centroid = source_matrix @ target["centroid"]
        votes = np.zeros(source["size"], dtype=np.int32)
        max_similarity = np.full(source["size"], -1.0, dtype=np.float32)
        block_rows = max(1, 2_000_000 // max(1, int(target["size"])))
        for start in range(0, source["size"], block_rows):
            stop = min(source["size"], start + block_rows)
            block = source_matrix[start:stop] @ target_matrix.T
            votes[start:stop] = (block >= merge_threshold - 1e-6).sum(axis=1)
            max_similarity[start:stop] = block.max(axis=1)
        support_floor = max(0.25, merge_threshold - _MERGE_MIN_SUPPORT_DELTA)
        if bool(np.any(max_similarity < support_floor - 1e-6)):
            return None
        matched = (votes >= required_votes) & (
            face_centroid >= merge_threshold - 1e-6
        )
        matched_count = int(matched.sum())
        needed = max(1, int(math.ceil(self.merge_min_fraction * source["size"] - 1e-9)))
        if matched_count < needed:
            return None
        return (
            matched_count,
            float(face_centroid[matched].mean()) if matched_count else -1.0,
            float(np.dot(source["centroid"], target["centroid"])),
            int(target["size"]),
        )

    def _merge_duplicate_clusters(
        self,
        conn,
        user_id: str,
        cache: "_UserFaceCache",
        *,
        focus_cluster_ids: Iterable[int] | None = None,
        full: bool = False,
    ) -> dict[str, Any]:
        """Merge smaller untitled automatic clusters into matching clusters.

        A candidate source cluster is merged only when at least
        ``merge_min_fraction`` (default 0.80) of its faces have at least
        ``min_votes`` target members within ``merge_threshold``
        (``threshold - merge_tolerance``, default 0.38) and their centroid
        similarity is at least that threshold, and every source face has at
        least one target neighbour above the support floor.  Named/contact
        clusters and clusters with ineligible members are never touched.
        """
        empty = {
            "changed": False,
            "merged_clusters": 0,
            "moved_faces": 0,
        }
        if cache.size == 0 or cache.cluster_count <= 0:
            return empty
        merge_threshold = max(0.0, float(self.threshold) - float(self.merge_tolerance))
        metadata = self._cluster_metadata(conn, user_id)
        protected = {
            cid for cid, info in metadata.items() if self._is_protected(info)
        }
        ineligible_ids = cache.cluster_ids[: cache.size][~cache.eligible[: cache.size]]
        protected |= {int(cid) for cid in ineligible_ids if int(cid) > 0}

        eligible_cluster_ids = sorted(
            int(cid)
            for cid in cache.members
            if int(cid) > 0
            and int(cid) in metadata
            and int(cid) not in protected
            and len(cache.members[int(cid)]) >= 2
        )
        if not eligible_cluster_ids:
            return empty
        if full and self.merge_full_cluster_limit > 0 and len(eligible_cluster_ids) > self.merge_full_cluster_limit:
            LOGGER.warning(
                "smart-face grouping: user=%s has %d automatic clusters (> %d); "
                "skipping full duplicate merge. Run 'python lib/smart_face_grouping.py "
                "--merge --user %s' with a higher "
                "SMARTFACE_GROUPING_MERGE_FULL_CLUSTER_LIMIT.",
                user_id,
                len(eligible_cluster_ids),
                self.merge_full_cluster_limit,
                user_id,
            )
            return empty
        focus: set[int] | None = None
        if focus_cluster_ids is not None:
            focus = {
                int(cid)
                for cid in focus_cluster_ids
                if int(cid) in metadata
                and int(cid) not in protected
                and int(cid) in cache.members
                and len(cache.members[int(cid)]) >= 2
            }
            if not focus:
                return empty

        states: dict[int, dict[str, Any]] = {}
        for cid in eligible_cluster_ids:
            positions = [
                int(position)
                for position in cache.members.get(cid, [])
                if 0 <= int(position) < cache.size and cache.eligible[int(position)]
            ]
            if len(positions) < 2:
                continue
            matrix = cache.vectors[np.asarray(positions, dtype=np.int64)].astype(
                np.float32
            )
            total = matrix.sum(axis=0)
            norm = float(np.linalg.norm(total))
            centroid = total / norm if norm > 0 else total
            states[cid] = {
                "positions": positions,
                "matrix": matrix,
                "total": total,
                "centroid": centroid.astype(np.float32, copy=False),
                "size": len(positions),
            }
        if len(states) < 2:
            return empty

        parent: dict[int, int] = {}
        passes_used = 0
        for _pass_index in range(_MERGE_MAX_PASSES):
            pairs_by_source = self._merge_candidate_pairs(states, focus=focus)
            if not pairs_by_source:
                break
            changed = False
            for source_cid in sorted(
                pairs_by_source, key=lambda cid: (states[cid]["size"], cid)
            ):
                source = states.get(source_cid)
                if source is None or source["size"] < 2:
                    continue
                best: tuple[tuple[int, float, float, int], int] | None = None
                for target_cid in pairs_by_source[source_cid]:
                    target = states.get(target_cid)
                    if target is None or target_cid == source_cid:
                        continue
                    source_size = int(source["size"])
                    target_size = int(target["size"])
                    if not (
                        target_size > source_size
                        or (target_size == source_size and target_cid < source_cid)
                    ):
                        continue
                    score = self._merge_pair_score(
                        states, source_cid, target_cid, merge_threshold
                    )
                    if score is None:
                        continue
                    if best is None or score > best[0]:
                        best = (score, target_cid)
                if best is None:
                    continue
                target_cid = best[1]
                target = states[target_cid]
                source = states.pop(source_cid)
                target["positions"].extend(source["positions"])
                target["matrix"] = np.vstack([target["matrix"], source["matrix"]])
                target["total"] = target["total"] + source["total"]
                norm = float(np.linalg.norm(target["total"]))
                target["centroid"] = (
                    target["total"] / norm if norm > 0 else target["total"]
                ).astype(np.float32, copy=False)
                target["size"] = len(target["positions"])
                parent[source_cid] = target_cid
                if focus is not None:
                    focus.discard(source_cid)
                changed = True
            if not changed:
                break
            passes_used = _pass_index + 1

        if not parent:
            return empty

        def resolve_root(cid: int) -> int:
            while cid in parent:
                cid = parent[cid]
            return cid

        root_by_old = {old: resolve_root(old) for old in parent}
        updates: dict[int, list[int]] = defaultdict(list)
        position_updates: list[tuple[np.ndarray, int]] = []
        for old_cid, new_cid in root_by_old.items():
            mask = cache.cluster_ids[: cache.size] == old_cid
            if not bool(np.any(mask)):
                continue
            positions = np.flatnonzero(mask)
            face_ids = [int(cache.ids[position]) for position in positions.tolist()]
            updates[new_cid].extend(face_ids)
            position_updates.append((positions, new_cid))
        moved_count = sum(len(face_ids) for face_ids in updates.values())
        removed_sources = sorted(
            cid for cid, root in root_by_old.items() if root != cid
        )
        delete_ids = [cid for cid in removed_sources if cid in metadata]
        for target_cid, face_ids in updates.items():
            self._update_detections_cluster(conn, user_id, target_cid, face_ids)
        if delete_ids:
            self._delete_clusters(conn, user_id, delete_ids)
        if moved_count or delete_ids:
            conn.commit()
            for positions, new_cid in position_updates:
                cache.cluster_ids[positions] = new_cid
            cache.rebuild_index()
            cache.dirty = True
            _log(
                "smart-face merge: user=%s merged=%d moved=%d threshold=%.3f "
                "min_fraction=%.2f passes=%d",
                user_id,
                len(removed_sources),
                moved_count,
                merge_threshold,
                self.merge_min_fraction,
                passes_used,
            )
        return {
            "changed": bool(moved_count),
            "merged_clusters": len(removed_sources),
            "moved_faces": moved_count,
        }

    # ------------------------------------------------------------------
    # Full title-preserving reconcile (migration / CLI)
    # ------------------------------------------------------------------
    def _full_reconcile_user(
        self, conn, user_id: str, cache: _UserFaceCache
    ) -> dict[str, Any]:
        started = time.perf_counter()
        metadata = self._cluster_metadata(conn, user_id)
        protected = {
            cid for cid, info in metadata.items() if self._is_protected(info)
        }
        ineligible_ids = cache.cluster_ids[: cache.size][~cache.eligible[: cache.size]]
        protected |= {int(cid) for cid in ineligible_ids if int(cid) > 0}
        old_untitled = set(metadata) - protected

        eligible_positions = np.flatnonzero(cache.eligible[: cache.size])
        remaining_mask = ~np.isin(
            cache.cluster_ids[eligible_positions], np.asarray(sorted(protected), dtype=np.int64)
        )
        remaining_positions = eligible_positions[remaining_mask]
        remaining_ids = [int(cache.ids[position]) for position in remaining_positions]

        old_member_sets: dict[int, set[int]] = {}
        if old_untitled and remaining_positions.size:
            remaining_cluster_ids = cache.cluster_ids[remaining_positions]
            remaining_id_array = cache.ids[remaining_positions]
            for cid in old_untitled:
                mask = remaining_cluster_ids == cid
                if np.any(mask):
                    old_member_sets[cid] = {
                        int(value) for value in remaining_id_array[mask].tolist()
                    }

        groups: list[list[int]] = []
        if remaining_ids:
            embeddings = [
                cache.vectors[position].astype(np.float32)
                for position in remaining_positions
            ]
            result = self._group_fn(
                [str(value) for value in remaining_ids],
                embeddings,
                threshold=self.threshold,
                margin=self.margin,
                core_min_size=self.core_min_size,
                include_proposals=False,
                k_neighbors=self.k_neighbors,
                weak_threshold=self.weak_threshold,
            )
            for group in result.get("groups") or []:
                members = []
                for raw_id in group.get("face_ids") or []:
                    try:
                        members.append(int(raw_id))
                    except (TypeError, ValueError):
                        continue
                if len(members) >= self.min_cluster_size:
                    groups.append(members)

        overlaps: list[tuple[int, int, int]] = []
        group_sets = [set(members) for members in groups]
        for group_index, member_set in enumerate(group_sets):
            for cid, old_set in old_member_sets.items():
                overlap = len(member_set & old_set)
                if overlap:
                    overlaps.append((overlap, group_index, cid))
        overlaps.sort(key=lambda item: (-item[0], item[1], item[2]))
        assigned_group: dict[int, int] = {}
        used_old: set[int] = set()
        for _overlap, group_index, cid in overlaps:
            if group_index in assigned_group or cid in used_old:
                continue
            assigned_group[group_index] = cid
            used_old.add(cid)

        desired: dict[int, int] = {face_id: 0 for face_id in remaining_ids}
        created = 0
        for group_index, members in enumerate(groups):
            target = assigned_group.get(group_index)
            if target is None:
                target = self._insert_cluster(conn, user_id, "")
                created += 1
            for face_id in members:
                desired[face_id] = target

        changes: dict[int, list[int]] = defaultdict(list)
        ungrouped_changes: list[int] = []
        for position in remaining_positions.tolist():
            face_id = int(cache.ids[position])
            old_cluster = int(cache.cluster_ids[position])
            target = desired[face_id]
            if target > 0:
                if old_cluster != target:
                    changes[target].append(face_id)
            else:
                # Older bridge versions wrote -1 for ungrouped faces; cache
                # rows cannot distinguish -1 from NULL, so normalize all
                # eligible ungrouped rows to Recognize's NULL state.
                ungrouped_changes.append(face_id)
        for target, face_ids in changes.items():
            self._update_detections_cluster(conn, user_id, target, face_ids)
        if ungrouped_changes:
            self._update_detections_ungrouped(conn, user_id, ungrouped_changes)

        if remaining_positions.size:
            cache.cluster_ids[remaining_positions] = np.asarray(
                [desired[int(cache.ids[position])] for position in remaining_positions.tolist()],
                dtype=np.int64,
            )
        cache.pending_new = set()
        delete_ids = [
            cid for cid in old_untitled if cid in metadata and cid not in used_old
        ]
        deleted = 0
        if delete_ids:
            self._delete_clusters(conn, user_id, delete_ids)
            deleted = len(delete_ids)
        cache.rebuild_index()
        cache.dirty = True
        conn.commit()
        assigned = sum(len(members) for members in groups)
        summary = {
            "reconciled": True,
            "groups": len(groups),
            "assigned": assigned,
            "ungrouped": len(remaining_positions) - assigned,
            "created": created,
            "reused": len(used_old),
            "deleted": deleted,
            "changed": bool(changes or ungrouped_changes or created or deleted),
            "seconds": round(time.perf_counter() - started, 3),
            "threshold": self.threshold,
            "margin": self.margin,
        }
        _log(
            "smart-face reconcile: user=%s groups=%d assigned=%d ungrouped=%d "
            "created=%d reused=%d deleted=%d (%.2fs)",
            user_id,
            summary["groups"],
            summary["assigned"],
            summary["ungrouped"],
            created,
            len(used_old),
            deleted,
            summary["seconds"],
        )
        return summary

    # ------------------------------------------------------------------
    # Summaries and polling
    # ------------------------------------------------------------------
    @staticmethod
    def _empty_summary() -> dict[str, Any]:
        return {
            "processed": 0,
            "assigned": 0,
            "unmatched": 0,
            "attached_existing": 0,
            "groups_created": 0,
            "created_cluster_ids": [],
            "changed": False,
        }

    @staticmethod
    def _merge_summary(
        left: dict[str, Any], right: dict[str, Any]
    ) -> dict[str, Any]:
        merged = dict(left)
        for key, value in right.items():
            if isinstance(value, bool):
                merged[key] = bool(merged.get(key)) or value
            elif isinstance(value, (int, float)):
                merged[key] = merged.get(key, 0) + value
            elif key == "created_cluster_ids":
                merged[key] = list(merged.get(key) or []) + list(value or [])
            elif key in ("groups", "assigned", "ungrouped", "created", "reused", "deleted", "reconciled"):
                merged[key] = value
        return merged

    def poll_once(self) -> dict[str, Any]:
        """Process new detections and sync changed users."""
        conn = self._connect()
        summaries: dict[str, Any] = {}
        appconfig_changed = False
        reconcile_state_changed = False
        try:
            with conn.cursor() as cursor:
                cursor.execute(
                    f"SELECT COALESCE(MAX(id), 0) AS max_id "
                    f"FROM {self.prefix}recognize_face_detections"
                )
                row = cursor.fetchone()
                global_max = int(row.get("max_id") if isinstance(row, dict) else row[0])
            now = time.monotonic()
            slow_sync = (
                not self._last_status
                or now - self._last_sync_check >= self.sync_interval
            )
            if (
                global_max == self._last_global_max
                and not slow_sync
                and not self._pending_full_merge
            ):
                return summaries
            statuses = self._user_statuses(conn)
            self._last_global_max = global_max
            if slow_sync:
                self._last_sync_check = now

            for user_id in sorted(statuses):
                detection_count, max_id, cluster_count = statuses[user_id]
                previous = self._last_status.get(user_id)
                if detection_count == 0:
                    if previous is None or previous[0] != 0:
                        if self._handle_user_empty(conn, user_id):
                            appconfig_changed = True
                    self._last_status[user_id] = (0, max_id, cluster_count)
                    continue

                cache = self._caches.get(user_id)
                loaded_from_disk = False
                loaded_from_db = False
                if cache is None:
                    cache = self._read_cache_file(user_id)
                    if cache is not None:
                        loaded_from_disk = True
                    else:
                        cache = self._load_cache_from_db(conn, user_id)
                        loaded_from_db = True
                    self._caches[user_id] = cache

                user_summary = self._empty_summary()
                fast_path = (
                    not loaded_from_disk
                    and not loaded_from_db
                    and not slow_sync
                    and previous is not None
                    and max_id > previous[1]
                    and detection_count >= previous[0]
                    and cache.max_id == previous[1]
                    and cache.size == previous[0]
                )
                if loaded_from_db:
                    self._synced_users.add(user_id)
                elif fast_path:
                    user_summary = self._merge_summary(
                        user_summary, self._append_new_rows_fast(conn, user_id, cache)
                    )
                    if cache.size != detection_count:
                        cache = self._sync_cache_ids(
                            conn, user_id, cache, mark_missing_new=True
                        )
                        self._caches[user_id] = cache
                        user_summary = self._merge_summary(
                            user_summary, self._process_pending(conn, user_id, cache)
                        )
                    self._synced_users.add(user_id)
                else:
                    needs_sync = (
                        user_id not in self._synced_users
                        or slow_sync
                        or previous is None
                        or previous[:2] != (detection_count, max_id)
                    )
                    if needs_sync:
                        cache = self._sync_cache_ids(
                            conn, user_id, cache, mark_missing_new=True
                        )
                        self._caches[user_id] = cache
                        self._synced_users.add(user_id)

                reconcile_done = False
                if user_id not in self._reconciled_users:
                    if detection_count <= self.full_regroup_limit:
                        reconcile_summary = self._full_reconcile_user(
                            conn, user_id, cache
                        )
                        reconcile_done = True
                        self._reconciled_users.add(user_id)
                        reconcile_state_changed = True
                        user_summary = self._merge_summary(
                            user_summary, reconcile_summary
                        )
                    elif user_id not in self._warned_large_users:
                        self._warned_large_users.add(user_id)
                        LOGGER.warning(
                            "smart-face grouping: user=%s has %d detections (> %d); "
                            "skipping automatic full regroup. Run "
                            "'python lib/smart_face_grouping.py --reconcile --user %s' "
                            "or raise SMARTFACE_GROUPING_FULL_REGROUP_LIMIT.",
                            user_id,
                            detection_count,
                            self.full_regroup_limit,
                            user_id,
                        )

                if cache.pending_new:
                    user_summary = self._merge_summary(
                        user_summary, self._process_pending(conn, user_id, cache)
                    )

                # Conservative automatic duplicate merge: first poll per
                # process (repairs existing split clusters), after a full
                # reconcile, immediately for newly created clusters, and
                # periodically as a safety net.  Named/contact clusters are
                # never touched.
                created_ids = [
                    int(cid)
                    for cid in (user_summary.get("created_cluster_ids") or [])
                ]
                merge_now = time.monotonic()
                last_merge = self._last_merge.get(user_id)
                merge_summary: dict[str, Any] = {}
                if last_merge is None or reconcile_done:
                    merge_summary = self._merge_duplicate_clusters(
                        conn, user_id, cache, full=True
                    )
                    self._last_merge[user_id] = merge_now
                    self._pending_full_merge.discard(user_id)
                elif created_ids:
                    merge_summary = self._merge_duplicate_clusters(
                        conn,
                        user_id,
                        cache,
                        focus_cluster_ids=created_ids,
                    )
                    self._pending_full_merge.add(user_id)
                elif (
                    user_id in self._pending_full_merge
                    and not cache.pending_new
                    and merge_now - last_merge >= self.merge_after_groups_interval
                ):
                    merge_summary = self._merge_duplicate_clusters(
                        conn, user_id, cache, full=True
                    )
                    self._last_merge[user_id] = merge_now
                    self._pending_full_merge.discard(user_id)
                elif (
                    self.merge_interval > 0
                    and merge_now - last_merge >= self.merge_interval
                    and not cache.pending_new
                ):
                    merge_summary = self._merge_duplicate_clusters(
                        conn, user_id, cache, full=True
                    )
                    self._last_merge[user_id] = merge_now
                if merge_summary.get("changed"):
                    user_summary = self._merge_summary(user_summary, merge_summary)

                rematch_now = time.monotonic()
                last_rematch = self._last_rematch.get(user_id)
                if last_rematch is None:
                    self._last_rematch[user_id] = rematch_now
                elif (
                    self.rematch_interval > 0
                    and rematch_now - last_rematch >= self.rematch_interval
                    and not cache.pending_new
                ):
                    rematch_summary = self._process_ungrouped_rematch(
                        conn, user_id, cache
                    )
                    self._last_rematch[user_id] = rematch_now
                    if rematch_summary.get("processed"):
                        user_summary = self._merge_summary(
                            user_summary, rematch_summary
                        )
                        _log(
                            "smart-face rematch: user=%s checked=%d attached=%d unmatched=%d",
                            user_id,
                            int(rematch_summary.get("processed", 0)),
                            int(rematch_summary.get("assigned", 0)),
                            int(rematch_summary.get("unmatched", 0)),
                        )
                self._maybe_save_cache(user_id, cache)
                self._last_status[user_id] = (
                    detection_count,
                    max_id,
                    cluster_count,
                )
                if user_summary.get("changed") or user_summary.get("processed"):
                    appconfig_changed = True
                    summaries[user_id] = user_summary
                    _log(
                        "smart-face grouping: user=%s detections=%d processed=%d "
                        "assigned=%d groups=%d merged=%d unmatched=%d "
                        "(cache %d rows, %.3f threshold)",
                        user_id,
                        detection_count,
                        int(user_summary.get("processed", 0)),
                        int(user_summary.get("assigned", 0)),
                        int(user_summary.get("groups_created", 0)),
                        int(user_summary.get("merged_clusters", 0)),
                        int(user_summary.get("unmatched", 0)),
                        cache.size,
                        self.threshold,
                    )

            if appconfig_changed:
                self._write_appconfig(conn)
            if reconcile_state_changed:
                self._save_reconcile_state()
        finally:
            conn.close()
        return summaries

    def run_forever(self) -> None:
        """Poll the Nextcloud database until the process stops."""
        _log(
            "smart-face grouping bridge started: interval=%.1fs sync_interval=%.0fs "
            "threshold=%.3f weak_threshold=%.3f margin=%.3f core_min_size=%d "
            "min_votes=%d k=%d batch=%d rematch_interval=%.0fs "
            "merge_tolerance=%.2f merge_min_fraction=%.2f merge_interval=%.0fs cache=%s",
            self.interval,
            self.sync_interval,
            self.threshold,
            self.weak_threshold,
            self.margin,
            self.core_min_size,
            self.min_votes,
            self.k_neighbors,
            self.batch_size,
            self.rematch_interval,
            self.merge_tolerance,
            self.merge_min_fraction,
            self.merge_interval,
            self.cache_dir or "disabled",
        )
        while True:
            try:
                self.poll_once()
            except Exception as exc:  # noqa: BLE001 - keep polling after transient errors
                LOGGER.exception("smart-face grouping poll failed: %s", exc)
            time.sleep(self.interval)


def start_grouping_thread() -> threading.Thread | None:
    """Start the grouping bridge thread if enabled in the local environment."""
    load_local_env()
    enabled = (os.environ.get("RECOGNIZE_SMART_FACE_GROUPING") or "").strip().lower()
    if enabled not in ("1", "true", "yes", "on"):
        LOGGER.info(
            "smart-face grouping bridge disabled (set RECOGNIZE_SMART_FACE_GROUPING=1 to enable)"
        )
        return None
    try:
        grouper = SmartFaceGrouper()
    except Exception as exc:  # noqa: BLE001 - detection must still start if DB config is missing
        LOGGER.warning("Could not initialise smart-face grouping bridge: %s", exc)
        return None
    thread = threading.Thread(
        target=grouper.run_forever, name="smart-face-grouping", daemon=True
    )
    thread.start()
    return thread


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the smart-face grouping bridge once or continuously"
    )
    parser.add_argument("--once", action="store_true", help="process one poll and exit")
    parser.add_argument(
        "--reconcile",
        action="store_true",
        help="full title-preserving regroup (preserves named/contact clusters)",
    )
    parser.add_argument(
        "--rematch",
        action="store_true",
        help="re-match ungrouped faces against existing clusters and exit",
    )
    parser.add_argument(
        "--merge",
        action="store_true",
        help="merge duplicate untitled clusters and exit (preserves named/contact clusters)",
    )
    parser.add_argument(
        "--user", default=None, help="limit --reconcile/--rematch/--merge to one user"
    )
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    grouper = SmartFaceGrouper()
    if args.once:
        grouper.poll_once()
        return 0
    if args.reconcile or args.rematch or args.merge:
        conn = grouper._connect()
        try:
            statuses = grouper._user_statuses(conn)
            users = [args.user] if args.user else sorted(statuses)
            for user_id in users:
                if user_id not in statuses or statuses[user_id][0] == 0:
                    continue
                cache = grouper._caches.get(user_id)
                if cache is None:
                    cache = grouper._read_cache_file(user_id)
                if cache is None:
                    cache = grouper._load_cache_from_db(conn, user_id)
                else:
                    cache = grouper._sync_cache_ids(
                        conn, user_id, cache, mark_missing_new=True
                    )
                grouper._caches[user_id] = cache
                summary: dict[str, Any] = {}
                if args.reconcile:
                    summary = grouper._full_reconcile_user(conn, user_id, cache)
                    grouper._reconciled_users.add(user_id)
                if args.rematch:
                    summary["rematch"] = grouper._process_ungrouped_rematch(
                        conn, user_id, cache
                    )
                if args.merge:
                    summary["merge"] = grouper._merge_duplicate_clusters(
                        conn, user_id, cache, full=True
                    )
                grouper._maybe_save_cache(user_id, cache, force=True)
                grouper._write_appconfig(conn)
                print(json.dumps({user_id: summary}, default=str))
            grouper._save_reconcile_state()
        finally:
            conn.close()
        return 0
    grouper.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
