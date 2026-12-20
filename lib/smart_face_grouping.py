# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face clustering bridge backed by ``smart-face-recognition``.

The former Recognize PHP HDBSCAN job fails to group small identities (its
minimum cluster size scales with library size).  This bridge reads stored face
detections from the local Nextcloud database, runs the grouping implementation
shipped with the PyPI package ``smart-face-recognition``
(``face_core.face_grouping.group_embeddings_staged``) using the package's
active profile threshold/margin, and writes the resulting identity clusters
back to the Recognize tables.

The ExApp background thread starts the polling loop when
``RECOGNIZE_SMART_FACE_GROUPING=1`` is configured in the repo-local ``.env``.
The loop is idempotent: it only re-groups a user when the detection set or the
stored cluster assignments change.  The local Nextcloud Recognize
``ClusterFacesJob`` is patched to a no-op so old HDBSCAN cannot overwrite the
groups produced here.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import threading
import time
from typing import Any

from smart_face_config import configure_package_env, load_local_env

LOGGER = logging.getLogger(os.environ.get("APP_ID", "recognize_backend"))
_PREFIX_RE = re.compile(r"^[A-Za-z0-9_]+$")
_MIN_DETECTION_SIZE_DEFAULT = 0.03


def _log(message: str, *args: Any) -> None:
    LOGGER.info(message, *args)


class SmartFaceGrouper:
    """Group Nextcloud face detections with the smart-face-recognition grouper."""

    def __init__(
        self,
        *,
        threshold: float | None = None,
        margin: float | None = None,
        core_min_size: int | None = None,
        min_cluster_size: int | None = None,
        min_detection_size: float | None = None,
    ) -> None:
        configure_package_env()
        load_local_env()

        from face_core.face_grouping import (  # noqa: PLC0415
            DEFAULT_CORE_MIN_SIZE,
            group_embeddings_staged,
        )
        from face_core.settings_store import (  # noqa: PLC0415
            active_grouping_margin,
            active_grouping_threshold,
        )

        self._group_fn = group_embeddings_staged
        self.threshold = (
            float(threshold) if threshold is not None else float(active_grouping_threshold())
        )
        self.margin = float(margin) if margin is not None else float(active_grouping_margin())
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
                os.environ.get("SMARTFACE_GROUPING_MIN_DETECTION_SIZE", _MIN_DETECTION_SIZE_DEFAULT)
            )
        )
        self.interval = max(
            1.0, float(os.environ.get("SMARTFACE_GROUPING_INTERVAL", "5"))
        )
        self.prefix = self._table_prefix()
        self.database = os.environ.get("NEXTCLOUD_DB_NAME", "")
        self.user = os.environ.get("NEXTCLOUD_DB_USER", "")
        self.password = os.environ.get("NEXTCLOUD_DB_PASSWORD", "")
        self.socket = os.environ.get("NEXTCLOUD_DB_SOCKET", "/run/mariadbd/mysqld.sock")
        self._last_signature: dict[str, tuple[int, ...]] = {}

    @staticmethod
    def _table_prefix() -> str:
        prefix = os.environ.get("NEXTCLOUD_DB_PREFIX", "oc_")
        if not _PREFIX_RE.match(prefix):
            raise ValueError(f"invalid database table prefix: {prefix!r}")
        return prefix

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

    def _user_statuses(self, conn) -> dict[str, tuple[int, ...]]:
        with conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT d.user_id AS user_id,
                       COUNT(*) AS n,
                       COALESCE(MAX(d.id), 0) AS max_id,
                       COALESCE(SUM(d.cluster_id IS NULL), 0) AS nulls,
                       COALESCE(SUM(COALESCE(d.cluster_id, -1)), 0) AS cluster_sum
                FROM {self.prefix}recognize_face_detections d
                GROUP BY d.user_id
                """
            )
            detection_rows = cursor.fetchall()
            cursor.execute(
                f"""
                SELECT user_id, COUNT(*) AS cluster_count
                FROM {self.prefix}recognize_face_clusters
                GROUP BY user_id
                """
            )
            cluster_rows = cursor.fetchall()
        statuses: dict[str, tuple[int, ...]] = {}
        cluster_counts = {
            str(row["user_id"]): int(row["cluster_count"]) for row in cluster_rows
        }
        for row in detection_rows:
            user_id = str(row["user_id"])
            statuses[user_id] = (
                int(row["n"]),
                int(row["max_id"]),
                int(row["nulls"]),
                int(row["cluster_sum"]),
                cluster_counts.get(user_id, 0),
            )
        for user_id, cluster_count in cluster_counts.items():
            if user_id not in statuses:
                statuses[user_id] = (0, 0, 0, 0, cluster_count)
        return statuses

    def _user_status(self, conn, user_id: str) -> tuple[int, ...]:
        return self._user_statuses(conn).get(user_id, (0, 0, 0, 0, 0))

    def _delete_user_clusters(self, conn, user_id: str) -> None:
        with conn.cursor() as cursor:
            cursor.execute(
                f"UPDATE {self.prefix}recognize_face_detections "
                "SET cluster_id = -1 WHERE user_id = %s",
                (user_id,),
            )
            cursor.execute(
                f"DELETE FROM {self.prefix}recognize_face_clusters WHERE user_id = %s",
                (user_id,),
            )
        conn.commit()

    def _previous_titles(self, conn, user_id: str) -> dict[frozenset[int], str]:
        with conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT c.id AS cluster_id, c.title AS title, d.id AS detection_id
                FROM {self.prefix}recognize_face_clusters c
                LEFT JOIN {self.prefix}recognize_face_detections d
                       ON d.cluster_id = c.id AND d.user_id = c.user_id
                WHERE c.user_id = %s
                """,
                (user_id,),
            )
            rows = cursor.fetchall()
        titles: dict[int, str] = {}
        members: dict[int, set[int]] = {}
        for row in rows:
            cluster_id = int(row["cluster_id"])
            titles[cluster_id] = str(row.get("title") or "")
            if row.get("detection_id") is not None:
                members.setdefault(cluster_id, set()).add(int(row["detection_id"]))
        result: dict[frozenset[int], str] = {}
        for cluster_id, member_ids in members.items():
            title = titles.get(cluster_id, "")
            if title and member_ids:
                result[frozenset(member_ids)] = title
        return result

    def _fetch_detections(self, conn, user_id: str) -> tuple[list[str], list[Any], int]:
        import numpy as np  # noqa: PLC0415

        with conn.cursor() as cursor:
            cursor.execute(
                f"""
                SELECT id, x, y, width, height, face_vector
                FROM {self.prefix}recognize_face_detections
                WHERE user_id = %s
                ORDER BY id
                """,
                (user_id,),
            )
            rows = cursor.fetchall()
        face_ids: list[str] = []
        embeddings: list[Any] = []
        for row in rows:
            try:
                width = float(row.get("width") or 0.0)
                height = float(row.get("height") or 0.0)
                if width < self.min_detection_size or height < self.min_detection_size:
                    continue
                raw_vector = row.get("face_vector")
                if isinstance(raw_vector, (bytes, bytearray)):
                    raw_vector = raw_vector.decode("utf-8")
                data = json.loads(raw_vector) if isinstance(raw_vector, str) else raw_vector
                vector = np.asarray(data, dtype=np.float32)
                if vector.ndim != 1 or vector.size == 0 or not np.all(np.isfinite(vector)):
                    continue
                if float(np.linalg.norm(vector)) <= 0.0:
                    continue
            except (TypeError, ValueError, json.JSONDecodeError):
                continue
            face_ids.append(str(int(row["id"])))
            embeddings.append(vector)
        return face_ids, embeddings, len(rows)

    def _group_user(self, conn, user_id: str) -> dict[str, Any]:
        started = time.perf_counter()
        face_ids, embeddings, total_rows = self._fetch_detections(conn, user_id)
        if not face_ids:
            self._delete_user_clusters(conn, user_id)
            _log(
                "smart-face grouping: user=%s no eligible detections (%d rows), cleared clusters",
                user_id,
                total_rows,
            )
            return {"groups": 0, "assigned": 0, "ungrouped": total_rows}

        titles = self._previous_titles(conn, user_id)
        result = self._group_fn(
            face_ids,
            embeddings,
            threshold=self.threshold,
            margin=self.margin,
            core_min_size=self.core_min_size,
            include_proposals=False,
        )
        groups: list[tuple[list[int], str]] = []
        for group in result.get("groups") or []:
            member_ids = [int(face_id) for face_id in group.get("face_ids") or []]
            if len(member_ids) < self.min_cluster_size:
                continue
            title = titles.get(frozenset(member_ids), "")
            groups.append((member_ids, title))

        assigned = sum(len(member_ids) for member_ids, _ in groups)
        with conn.cursor() as cursor:
            cursor.execute(
                f"UPDATE {self.prefix}recognize_face_detections "
                "SET cluster_id = -1 WHERE user_id = %s",
                (user_id,),
            )
            cursor.execute(
                f"DELETE FROM {self.prefix}recognize_face_clusters WHERE user_id = %s",
                (user_id,),
            )
            for member_ids, title in groups:
                cursor.execute(
                    f"INSERT INTO {self.prefix}recognize_face_clusters (title, user_id) "
                    "VALUES (%s, %s)",
                    (title, user_id),
                )
                cluster_id = int(cursor.lastrowid)
                placeholders = ",".join(["%s"] * len(member_ids))
                cursor.execute(
                    f"UPDATE {self.prefix}recognize_face_detections "
                    f"SET cluster_id = %s WHERE user_id = %s AND id IN ({placeholders})",
                    [cluster_id, user_id, *member_ids],
                )
            now = str(int(time.time()))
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
        summary = {
            "groups": len(groups),
            "assigned": assigned,
            "ungrouped": total_rows - assigned,
            "eligible": len(face_ids),
            "seconds": round(time.perf_counter() - started, 3),
            "threshold": self.threshold,
            "margin": self.margin,
            "core_min_size": self.core_min_size,
        }
        _log(
            "smart-face grouping: user=%s detections=%d eligible=%d groups=%d "
            "assigned=%d ungrouped=%d threshold=%.3f margin=%.3f core_min_size=%d (%.2fs)",
            user_id,
            total_rows,
            len(face_ids),
            summary["groups"],
            summary["assigned"],
            summary["ungrouped"],
            self.threshold,
            self.margin,
            self.core_min_size,
            summary["seconds"],
        )
        return summary

    def poll_once(self) -> dict[str, Any]:
        """Re-group users whose stored detections or clusters changed."""
        conn = self._connect()
        summaries: dict[str, Any] = {}
        try:
            statuses = self._user_statuses(conn)
            for user_id in sorted(statuses):
                current = statuses[user_id]
                if self._last_signature.get(user_id) == current:
                    continue
                if current[0] == 0:
                    self._delete_user_clusters(conn, user_id)
                    self._last_signature[user_id] = self._user_status(conn, user_id)
                    _log(
                        "smart-face grouping: user=%s has no detections, cleared orphan clusters",
                        user_id,
                    )
                    continue
                summaries[user_id] = self._group_user(conn, user_id)
                self._last_signature[user_id] = self._user_status(conn, user_id)
        finally:
            conn.close()
        return summaries

    def run_forever(self) -> None:
        """Poll the Nextcloud database until the process stops."""
        _log(
            "smart-face grouping bridge started: interval=%.1fs threshold=%.3f margin=%.3f "
            "core_min_size=%d min_cluster_size=%d",
            self.interval,
            self.threshold,
            self.margin,
            self.core_min_size,
            self.min_cluster_size,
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
    parser = argparse.ArgumentParser(description="Run the smart-face grouping bridge once or continuously")
    parser.add_argument("--once", action="store_true", help="group once and exit")
    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )
    grouper = SmartFaceGrouper()
    if args.once:
        grouper.poll_once()
        return 0
    grouper.run_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
