# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face recognition task processor backed by ``smart-face-recognition``.

The production face task now uses the PyPI package
``smart-face-recognition`` (``FaceService`` + ``Buffalo_L`` embeddings instead
of the former InsightFace-only pipeline).  Each input image is downloaded to a
temporary file by the task loop and loaded as bytes here; detection and
embedding extraction run through the package's public
``detect_faces_with_embeddings`` method.

Output keeps the existing Recognize TaskProcessing contract: one JSON object
per line with normalised ``x``/``y``/``width``/``height`` fractions in
``[0, 1]``, the detector ``score``, ``angle`` and the L2-normalised 512-dim
``vector``.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from pathlib import Path

from smart_face_config import PACKAGE_PROFILE, PACKAGE_TILING, configure_package_env

from ._processor import Processor

PROVIDER_ID = "recognize_backend:image:facerecognition"
PROVIDER_NAME = "Recognize Face Recognition (smart-face-recognition)"
DEFAULT_MODEL = "smart-face-recognition/Buffalo_L"
MODEL_PACK = DEFAULT_MODEL
EXPECTED_RUNTIME = 15
MIN_SCORE = 0.5
MAX_IMAGE_BYTES = 100 * 1024 * 1024

LOGGER = logging.getLogger(os.environ.get("APP_ID", "recognize_backend"))

_SERVICE = None
_SERVICE_LOCK = threading.Lock()


def _load_service():
    """Lazily build and configure the shared package FaceService."""
    global _SERVICE
    if _SERVICE is not None:
        return _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            return _SERVICE
        data_dir = configure_package_env()
        from face_service import FaceService, FaceServiceConfig

        service = FaceService(
            FaceServiceConfig(data_dir=data_dir, max_image_bytes=MAX_IMAGE_BYTES)
        )
        # Keep the package's validated maximum_accuracy profile for grouping
        # thresholds, but disable the tiled detector pass: package 1.5.0
        # returns duplicate, tile-clipped boxes on large high-resolution
        # photos (and tiling makes single-image detection 8-35x slower).
        service.configure_detection(profile=PACKAGE_PROFILE, tiling=PACKAGE_TILING)
        LOGGER.info(
            "smart-face-recognition ready: model=%s data_dir=%s",
            service.model_name or "Buffalo_L",
            data_dir,
        )
        _SERVICE = service
        return _SERVICE


def _normalise_vector(values) -> list[float] | None:
    try:
        vector = [float(value) for value in values]
    except (TypeError, ValueError):
        return None
    if not vector or not all(math.isfinite(value) for value in vector):
        return None
    norm = math.sqrt(sum(value * value for value in vector))
    if norm <= 0.0:
        return None
    return [value / norm for value in vector]


def detect_image_bytes(data: bytes) -> str:
    """Run package detection + embeddings for one encoded image."""
    service = _load_service()
    result = service.detect_faces_with_embeddings(
        data, include_embeddings=True, min_score=MIN_SCORE
    )
    width = float(result.get("width") or 0.0)
    height = float(result.get("height") or 0.0)
    if width <= 0.0 or height <= 0.0:
        return ""
    lines: list[str] = []
    for face in result.get("faces") or []:
        box = face.get("box")
        vector = _normalise_vector(face.get("embedding") or [])
        if box is None or vector is None:
            continue
        left, top = float(box.left), float(box.top)
        box_width = float(box.right - box.left)
        box_height = float(box.bottom - box.top)
        if box_width <= 0.0 or box_height <= 0.0:
            continue
        lines.append(
            json.dumps(
                {
                    "x": left / width,
                    "y": top / height,
                    "width": box_width / width,
                    "height": box_height / height,
                    "score": float(face.get("score", 0.0)),
                    "angle": 0.0,
                    "vector": vector,
                },
                separators=(",", ":"),
            )
        )
    return "\n".join(lines)


def _load(path: str):
    """Read the downloaded image file into bytes (the file is removed afterwards)."""
    try:
        return Path(path).read_bytes()
    except OSError as exc:
        LOGGER.warning("Could not read downloaded face image %s: %s", path, exc)
        return None


def _infer(items: list) -> list[str]:
    """Infer a batch of encoded images, isolating per-image failures."""
    results: list[str] = []
    for item in items:
        if item is None:
            results.append("")
            continue
        try:
            results.append(detect_image_bytes(item))
        except Exception as exc:  # noqa: BLE001 - one unreadable photo must not fail the task
            LOGGER.warning("smart-face-recognition failed on an image: %s", exc)
            results.append("")
    return results


def build() -> Processor:
    """Build the TaskProcessing processor for ``recognize:image:facerecognition``."""
    batch_size = max(1, int(os.environ.get("SMARTFACE_BATCH_SIZE", "4")))
    return Processor(load=_load, infer=_infer, batch_size=batch_size)
