# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Provenance, environment metadata and reproducible dataset manifests."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

from .cache import canonical_json_sha256, sha256_file

RELEVANT_ENV_VARS = (
    "APP_ID",
    "APP_PERSISTENT_STORAGE",
    "COMPUTE_DEVICE",
    "RECOGNIZE_FACE_MODEL",
    "RECOGNIZE_FACE_DET_SIZE",
    "RECOGNIZE_FACE_DECODE_SIZE",
    "RECOGNIZE_BATCH_SIZE",
    "RECOGNIZE_VRAM_BUDGET",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)

PACKAGE_NAMES = (
    "numpy",
    "pillow",
    "opencv-python-headless",
    "opencv-python",
    "onnxruntime",
    "onnxruntime-gpu",
    "insightface",
    "scikit-learn",
    "scipy",
    "matplotlib",
    "psutil",
    "nc-py-api",
    "pytest",
)


def _package_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {}
    for name in PACKAGE_NAMES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _git_info(repo_root: Path | None) -> dict[str, Any]:
    if repo_root is None:
        repo_root = Path(__file__).resolve().parents[1]
    info: dict[str, Any] = {"repository_root": str(repo_root)}
    try:
        commit = subprocess.run(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        info["commit"] = commit
        status = subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout
        info["dirty"] = bool(status.strip())
        info["modified_files"] = [
            line[3:] for line in status.splitlines() if line.strip()
        ][:50]
    except Exception as exc:  # noqa: BLE001 - provenance should never abort an eval
        info["error"] = str(exc)
    face_file = repo_root / "lib" / "classifiers" / "face.py"
    if face_file.is_file():
        info["face_pipeline_sha256"] = sha256_file(face_file)
    return info


def _memory_total_bytes() -> int | None:
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:  # noqa: BLE001
        return None


def _gpu_metadata(pipeline_info: dict[str, Any] | None) -> dict[str, Any]:
    info: dict[str, Any] = {
        "nvidia_smi": shutil.which("nvidia-smi") is not None,
        "torch_cuda_available": None,
        "onnxruntime_providers": [],
    }
    try:
        import onnxruntime

        info["onnxruntime_providers"] = list(onnxruntime.get_available_providers())
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # type: ignore

        info["torch_cuda_available"] = bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        pass
    if pipeline_info:
        info["active_model_providers"] = pipeline_info.get("providers", {})
    active_cuda = False
    if pipeline_info:
        for providers in pipeline_info.get("providers", {}).values():
            if "CUDAExecutionProvider" in providers:
                active_cuda = True
    info["gpu_inference_active"] = active_cuda
    return info


def collect_provenance(
    *,
    repo_root: str | Path | None = None,
    pipeline_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Collect software, model, hardware and repository provenance."""
    repo_path = Path(repo_root).resolve() if repo_root is not None else Path(__file__).resolve().parents[1]
    environment = {
        name: os.environ.get(name)
        for name in RELEVANT_ENV_VARS
        if os.environ.get(name) is not None
    }
    gpu = _gpu_metadata(pipeline_info)
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "suite_version": "1.0.0",
        "git": _git_info(repo_path),
        "python": {
            "version": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "hardware": {
            "cpu_count": os.cpu_count(),
            "memory_total_bytes": _memory_total_bytes(),
            "gpu": gpu,
        },
        "packages": _package_versions(),
        "environment": environment,
        "pipeline": pipeline_info or {},
    }


def _item_hash(item, cache: dict[str, str]) -> tuple[str, int]:
    metadata = getattr(item, "metadata", {}) or {}
    path = getattr(item, "path", None)
    if metadata.get("evaluated_sha256"):
        return str(metadata["evaluated_sha256"]), int(metadata.get("evaluated_size", 0))
    if path is None:
        raise ValueError(f"Cannot hash item without path: {item}")
    if path not in cache:
        cache[path] = sha256_file(path)
    return cache[path], int(Path(path).stat().st_size)


def build_dataset_manifest(
    bundle,
    *,
    include_item_paths: bool = True,
) -> dict[str, Any]:
    """Build a manifest with checksums for evaluated items and protocol files.

    The manifest records seed/selection hashes, image-level SHA-256 digests of
    the exact files evaluated (including exported LFW JPEGs), pair hashes and
    protocol file checksums.  It contains no embeddings or image pixels.
    """
    file_hash_cache: dict[str, str] = {}
    items: list[dict[str, Any]] = []
    for item in bundle.items:
        digest, size = _item_hash(item, file_hash_cache)
        metadata = getattr(item, "metadata", {}) or {}
        item.metadata["evaluated_sha256"] = digest
        item.metadata["evaluated_size"] = size
        record: dict[str, Any] = {
            "id": str(item.id),
            "label": str(item.label),
            "sha256": digest,
            "size": int(size),
        }
        if include_item_paths:
            record["path"] = str(item.path)
            if getattr(item, "source_path", None):
                record["source_path"] = str(item.source_path)
        if metadata.get("relative_path"):
            record["relative_path"] = str(metadata["relative_path"])
        items.append(record)

    protocol_records: list[dict[str, Any]] = []
    for protocol_file in getattr(bundle, "protocol_files", []) or []:
        path = Path(protocol_file)
        if not path.is_file():
            continue
        digest = sha256_file(path)
        protocol_records.append(
            {"path": str(path.resolve()), "size": int(path.stat().st_size), "sha256": digest}
        )

    pairs_records: list[dict[str, Any]] = []
    for pair in getattr(bundle, "pairs", None) or []:
        record = {
            "left": str(pair.left),
            "right": str(pair.right),
            "label": bool(pair.label),
            "group": pair.group,
        }
        pairs_records.append(record)

    selection_payload = [
        [record["id"], record["label"], record["sha256"]] for record in items
    ]
    content_payload = sorted(
        [record["id"], record["label"], record["sha256"]] for record in items
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "dataset": getattr(bundle, "name", "unknown"),
        "description": getattr(bundle, "description", ""),
        "metadata": getattr(bundle, "metadata", {}) or {},
        "item_count": len(items),
        "selection_sha256": canonical_json_sha256(selection_payload),
        "content_sha256": canonical_json_sha256(content_payload),
        "items": items,
        "protocol_files": protocol_records,
        "pairs_count": len(pairs_records),
        "pairs": pairs_records,
    }
    if protocol_records:
        manifest["protocol_sha256"] = canonical_json_sha256(
            [[record["path"], record["sha256"]] for record in protocol_records]
        )
    if pairs_records:
        manifest["pairs_sha256"] = canonical_json_sha256(
            [[record["left"], record["right"], record["label"], record["group"]] for record in pairs_records]
        )
    return manifest
