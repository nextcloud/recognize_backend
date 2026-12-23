# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared local configuration for the smart-face-recognition integration.

The PyPI package ``smart-face-recognition`` resolves its data directory from
``FACE_DATA_DIR`` when ``face_core.config`` is imported.  This module loads the
ignored repo-local ``.env`` file (for local deployments), prepares the package
settings file and points the package at the configured data directory before
any package module is imported.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE_PROFILE = "maximum_accuracy"
PACKAGE_TILING = "off"
PACKAGE_EMBEDDING_MODEL = "buffalo_l"
# SCRFD is the preferred production detector: on the benchmark problem images
# it finds the real faces only, without RetinaFace's neck/ear/fence boxes that
# used to be grouped into large mixed clusters.  When the optional SCRFD ONNX
# model is not provisioned, the integration falls back to RetinaFace (with the
# strict confidence and landmark filters in smart_face.py).
PACKAGE_DETECTOR_BACKEND = "scrfd"
PACKAGE_FALLBACK_DETECTOR_BACKEND = "retinaface"
PACKAGE_SECONDARY_MODE = "off"
PACKAGE_MIN_CONFIDENCE = 0.65

PACKAGE_SETTINGS = {
    "recognition_profile": PACKAGE_PROFILE,
    "tiled_detection": PACKAGE_TILING,
    "embedding_model": PACKAGE_EMBEDDING_MODEL,
    "detector_backend": PACKAGE_DETECTOR_BACKEND,
}

_ENV_LOADED = False


def load_local_env() -> None:
    """Load ``KEY=VALUE`` lines from the repo-local ``.env`` without overriding env."""
    global _ENV_LOADED
    if _ENV_LOADED:
        return
    _ENV_LOADED = True
    path = REPO_ROOT / ".env"
    if not path.is_file():
        return
    try:
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key:
                os.environ.setdefault(key, value)
    except OSError:
        pass


def smart_face_data_dir() -> Path:
    """Return the smart-face-recognition data directory for production."""
    load_local_env()
    raw = (os.environ.get("RECOGNIZE_SMART_FACE_DATA_DIR") or "").strip()
    if raw:
        return Path(raw).expanduser()
    return Path.home() / ".local" / "share" / "recognize_backend" / "smart_face"


def ensure_package_settings(data_dir: Path | None = None) -> Path:
    """Create the package data directory and its default settings file if missing."""
    directory = Path(data_dir) if data_dir is not None else smart_face_data_dir()
    directory.mkdir(parents=True, exist_ok=True)
    for sub in ("images", "embeddings", "scraped"):
        (directory / sub).mkdir(exist_ok=True)
    settings_path = directory / "settings.json"
    if not settings_path.exists():
        settings_path.write_text(
            json.dumps(PACKAGE_SETTINGS, indent=2) + "\n",
            encoding="utf-8",
        )
    return settings_path


def configure_package_env() -> Path:
    """Export ``FACE_DATA_DIR`` and return the prepared package data directory."""
    load_local_env()
    directory = smart_face_data_dir()
    ensure_package_settings(directory)
    os.environ.setdefault("FACE_DATA_DIR", str(directory))
    return directory
