# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Persistent derived-result caches (embeddings and detector predictions).

Caches live outside the repository by convention.  The NPZ embedding cache is
keyed by the SHA-256 of the exact evaluated image file and protected by a
pipeline signature covering model configuration, code and dependency versions.
A cache with a different signature (or corrupt cache) is ignored and rebuilt,
never silently mixed.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical_json_sha256(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()


class EmbeddingCache:
    """NPZ-backed cache of per-image production pipeline results."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path | None, signature: str):
        self.path = Path(path).expanduser() if path is not None else None
        self.signature = str(signature)
        self.metadata: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "signature": self.signature,
            "entries": {},
        }
        self.arrays: dict[str, np.ndarray] = {}
        self.status = "disabled" if self.path is None else "empty"
        self.loaded_entries = 0
        if self.path is not None:
            self._load()

    def _load(self) -> None:
        assert self.path is not None
        if not self.path.is_file():
            self.status = "empty"
            return
        try:
            with np.load(self.path, allow_pickle=False) as archive:
                if "__metadata__" not in archive.files:
                    raise ValueError("missing __metadata__")
                metadata = json.loads(str(archive["__metadata__"].item()))
                if int(metadata.get("schema_version", -1)) != self.SCHEMA_VERSION:
                    self.status = "schema_mismatch"
                    return
                if metadata.get("signature") != self.signature:
                    self.status = "signature_mismatch"
                    return
                arrays = {
                    key: np.asarray(archive[key], dtype=np.float32)
                    for key in archive.files
                    if key != "__metadata__"
                }
            self.metadata = metadata
            self.metadata.setdefault("entries", {})
            self.arrays = arrays
            self.loaded_entries = len(self.metadata["entries"])
            self.status = "loaded"
        except Exception as exc:  # noqa: BLE001 - corrupt optional cache must not block evaluation
            self.status = f"invalid: {exc}"
            self.metadata = {
                "schema_version": self.SCHEMA_VERSION,
                "signature": self.signature,
                "entries": {},
            }
            self.arrays = {}

    def get(self, image_sha256: str) -> tuple[dict[str, Any] | None, np.ndarray | None]:
        entry = self.metadata.get("entries", {}).get(image_sha256)
        if entry is None:
            return None, None
        vector = None
        vector_key = entry.get("vector_key")
        if vector_key is not None:
            vector = self.arrays.get(vector_key)
            if vector is None:
                return None, None
        return entry, vector

    def put(self, image_sha256: str, entry: dict[str, Any], vector: np.ndarray | None) -> None:
        stored = dict(entry)
        if vector is not None:
            vector_key = f"v_{len(self.arrays):08d}"
            self.arrays[vector_key] = np.asarray(vector, dtype=np.float32)
            stored["vector_key"] = vector_key
        else:
            stored.pop("vector_key", None)
        self.metadata.setdefault("entries", {})[image_sha256] = stored

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                np.savez_compressed(
                    handle,
                    __metadata__=np.asarray(
                        json.dumps(self.metadata, sort_keys=True, ensure_ascii=False)
                    ),
                    **self.arrays,
                )
            os.replace(temporary_path, self.path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()


class DetectionCache:
    """JSON-backed cache of raw WIDER detection outputs."""

    SCHEMA_VERSION = 1

    def __init__(self, path: str | Path | None, signature: str):
        self.path = Path(path).expanduser() if path is not None else None
        self.signature = str(signature)
        self.metadata: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "signature": self.signature,
            "entries": {},
        }
        self.status = "disabled" if self.path is None else "empty"
        if self.path is not None and self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if (
                    int(loaded.get("schema_version", -1)) == self.SCHEMA_VERSION
                    and loaded.get("signature") == self.signature
                ):
                    self.metadata = loaded
                    self.metadata.setdefault("entries", {})
                    self.status = "loaded"
                else:
                    self.status = "signature_mismatch"
            except Exception as exc:  # noqa: BLE001
                self.status = f"invalid: {exc}"

    def get(self, image_sha256: str) -> dict[str, Any] | None:
        return self.metadata.get("entries", {}).get(image_sha256)

    def put(self, image_sha256: str, entry: dict[str, Any]) -> None:
        self.metadata.setdefault("entries", {})[image_sha256] = entry

    def flush(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                json.dump(self.metadata, handle, sort_keys=True, ensure_ascii=False)
            os.replace(temporary_path, self.path)
            temporary_path = None
        finally:
            if temporary_path is not None and temporary_path.exists():
                temporary_path.unlink()
