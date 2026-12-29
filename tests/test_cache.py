# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json

import numpy as np

from evaluation.cache import (
    DetectionCache,
    EmbeddingCache,
    canonical_json_sha256,
    sha256_bytes,
    sha256_file,
)


def test_file_and_canonical_hashes(tmp_path):
    path = tmp_path / "file.bin"
    payload = b"recognize_backend"
    path.write_bytes(payload)
    assert sha256_file(path) == sha256_bytes(payload)
    assert canonical_json_sha256({"b": 1, "a": 2}) == canonical_json_sha256({"a": 2, "b": 1})
    assert canonical_json_sha256({"a": 2}) != canonical_json_sha256({"a": 3})


def test_embedding_cache_roundtrip_and_vector_persistence(tmp_path):
    path = tmp_path / "embeddings.npz"
    cache = EmbeddingCache(path, "signature-1")
    assert cache.status == "empty"
    vector = np.asarray([0.6, 0.8], dtype=np.float32)
    cache.put("digest-a", {"status": "ok", "face_count": 1, "multiple_faces": False}, vector)
    cache.put("digest-b", {"status": "no_face", "face_count": 0, "multiple_faces": False}, None)
    cache.flush()

    reloaded = EmbeddingCache(path, "signature-1")
    assert reloaded.status == "loaded"
    assert reloaded.loaded_entries == 2
    entry, stored_vector = reloaded.get("digest-a")
    assert entry["status"] == "ok"
    assert np.allclose(stored_vector, vector)
    missing_entry, missing_vector = reloaded.get("digest-b")
    assert missing_entry["status"] == "no_face"
    assert missing_vector is None
    assert reloaded.get("unknown") == (None, None)


def test_embedding_cache_rejects_signature_mismatch(tmp_path):
    path = tmp_path / "embeddings.npz"
    cache = EmbeddingCache(path, "signature-1")
    cache.put("digest-a", {"status": "ok"}, np.ones(2, dtype=np.float32))
    cache.flush()
    other = EmbeddingCache(path, "signature-2")
    assert other.status == "signature_mismatch"
    assert other.loaded_entries == 0
    assert other.get("digest-a") == (None, None)


def test_embedding_cache_ignores_corrupt_file(tmp_path):
    path = tmp_path / "corrupt.npz"
    path.write_bytes(b"not an npz file")
    cache = EmbeddingCache(path, "signature")
    assert cache.status.startswith("invalid")
    assert cache.get("digest") == (None, None)
    # A corrupt cache can still be rebuilt and flushed.
    cache.put("digest", {"status": "ok"}, np.ones(2, dtype=np.float32))
    cache.flush()
    reloaded = EmbeddingCache(path, "signature")
    assert reloaded.status == "loaded"


def test_embedding_cache_ignores_missing_vector_key(tmp_path):
    path = tmp_path / "partial.npz"
    cache = EmbeddingCache(path, "sig")
    cache.put("digest", {"status": "ok"}, np.ones(2, dtype=np.float32))
    cache.flush()
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    metadata = json.loads(str(data["__metadata__"].item()))
    # Simulate a truncated file that lost its vector arrays.
    data = {"__metadata__": np.asarray(json.dumps(metadata))}
    np.savez(path, **data)
    reloaded = EmbeddingCache(path, "sig")
    assert reloaded.status == "loaded"
    # A missing vector array makes the cache lookup a miss so stale/incomplete
    # caches are rebuilt instead of silently mixing entries.
    assert reloaded.get("digest") == (None, None)


def test_detection_cache_roundtrip_and_mismatch(tmp_path):
    path = tmp_path / "detections.json"
    cache = DetectionCache(path, "sig-a")
    assert cache.status == "empty"
    cache.put("img-sha", {"status": "ok", "boxes": [[1, 2, 3, 4, 0.9]]})
    cache.flush()
    reloaded = DetectionCache(path, "sig-a")
    assert reloaded.status == "loaded"
    assert reloaded.get("img-sha")["boxes"] == [[1, 2, 3, 4, 0.9]]
    mismatched = DetectionCache(path, "sig-b")
    assert mismatched.status == "signature_mismatch"
    assert mismatched.get("img-sha") is None
    corrupt = DetectionCache(path, "sig-a")
    path.write_text("{broken", encoding="utf-8")
    corrupt = DetectionCache(path, "sig-a")
    assert corrupt.status.startswith("invalid")
