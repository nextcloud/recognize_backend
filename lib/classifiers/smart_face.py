# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face recognition task processor backed by ``smart-face-recognition``.

The production face task uses the PyPI package ``smart-face-recognition``
(``FaceService`` + ``Buffalo_L`` embeddings instead of the former
InsightFace-only pipeline).  Each input image is downloaded to a temporary
file by the task loop, decoded in the loader thread (EXIF orientation, JPEG
draft decoding, longest side capped by ``SMARTFACE_DECODE_SIZE``) and passed
as an RGB array; detection and embedding extraction run through the package's
``detect_faces_detailed`` method.

The preferred detector is SCRFD (``det_10g.onnx`` from the Buffalo_L pack),
which is already installed in the package's model cache.  When the optional
SCRFD model is not available, the service falls back to the calibrated
RetinaFace detector.  MTCNN, OpenCV Haar and the uncalibrated dlib/Haar
fallbacks produced false faces with high scores on maps, charts, logos, icons,
screenshots and document pages, so they are never accepted.  This module also
filters every result by detector backend and confidence so an older package
version stays safe.

Output keeps the existing Recognize TaskProcessing contract: one JSON object
per line with normalised ``x``/``y``/``width``/``height`` fractions in
``[0, 1]``, the detector ``score``, ``angle`` and the L2-normalised 512-dim
``vector``.
"""
from __future__ import annotations

import io
import json
import logging
import math
import os
import threading
from pathlib import Path

from smart_face_config import (
    PACKAGE_DETECTOR_BACKEND,
    PACKAGE_FALLBACK_DETECTOR_BACKEND,
    PACKAGE_MIN_CONFIDENCE,
    PACKAGE_PROFILE,
    PACKAGE_SECONDARY_MODE,
    PACKAGE_TILING,
    configure_package_env,
)

from ._processor import Processor

PROVIDER_ID = "recognize_backend:image:facerecognition"
PROVIDER_NAME = "Recognize Face Recognition (smart-face-recognition)"
DEFAULT_MODEL = "smart-face-recognition/Buffalo_L"
MODEL_PACK = DEFAULT_MODEL
EXPECTED_RUNTIME = 15
ALLOWED_DETECTOR_BACKENDS = frozenset(
    {PACKAGE_DETECTOR_BACKEND, PACKAGE_FALLBACK_DETECTOR_BACKEND}
)
MAX_IMAGE_BYTES = 100 * 1024 * 1024
DEFAULT_DECODE_SIZE = 1600
DEFAULT_MIN_FACE_SIZE = 0.03

LOGGER = logging.getLogger(os.environ.get("APP_ID", "recognize_backend"))


def _min_score_from_env() -> float:
    raw = os.environ.get("SMARTFACE_MIN_CONFIDENCE", "").strip()
    if not raw:
        return PACKAGE_MIN_CONFIDENCE
    try:
        value = float(raw)
    except ValueError:
        LOGGER.warning("Ignoring invalid SMARTFACE_MIN_CONFIDENCE=%r", raw)
        return PACKAGE_MIN_CONFIDENCE
    if not math.isfinite(value) or value < 0.50 or value > 0.95:
        LOGGER.warning("Ignoring out-of-range SMARTFACE_MIN_CONFIDENCE=%r", raw)
        return PACKAGE_MIN_CONFIDENCE
    return value


def _min_face_size_from_env() -> float:
    raw = os.environ.get("SMARTFACE_MIN_FACE_SIZE", "").strip()
    if not raw:
        return DEFAULT_MIN_FACE_SIZE
    try:
        value = float(raw)
    except ValueError:
        LOGGER.warning("Ignoring invalid SMARTFACE_MIN_FACE_SIZE=%r", raw)
        return DEFAULT_MIN_FACE_SIZE
    if not math.isfinite(value) or value < 0.0 or value > 0.5:
        LOGGER.warning("Ignoring out-of-range SMARTFACE_MIN_FACE_SIZE=%r", raw)
        return DEFAULT_MIN_FACE_SIZE
    return value


def _decode_size_from_env() -> int:
    raw = os.environ.get("SMARTFACE_DECODE_SIZE", "").strip()
    if not raw:
        return DEFAULT_DECODE_SIZE
    try:
        return max(0, int(raw))
    except ValueError:
        LOGGER.warning("Ignoring invalid SMARTFACE_DECODE_SIZE=%r", raw)
        return DEFAULT_DECODE_SIZE


DECODE_SIZE = _decode_size_from_env()
MIN_FACE_SIZE = _min_face_size_from_env()
MIN_SCORE = _min_score_from_env()

_SERVICE = None
_SERVICE_LOCK = threading.Lock()
_ACTIVE_DETECTOR_BACKEND = PACKAGE_DETECTOR_BACKEND


def _load_service():
    """Lazily build and configure the shared package FaceService."""
    global _SERVICE
    if _SERVICE is not None:
        return _SERVICE
    with _SERVICE_LOCK:
        if _SERVICE is not None:
            return _SERVICE
        global _ACTIVE_DETECTOR_BACKEND
        data_dir = configure_package_env()
        from face_core.scrfd_detector import get_scrfd_detector
        from face_service import FaceService, FaceServiceConfig

        service = FaceService(
            FaceServiceConfig(data_dir=data_dir, max_image_bytes=MAX_IMAGE_BYTES)
        )
        scrfd_status = get_scrfd_detector().status()
        if scrfd_status.get("available"):
            detector_backend = PACKAGE_DETECTOR_BACKEND
        else:
            detector_backend = PACKAGE_FALLBACK_DETECTOR_BACKEND
            LOGGER.warning(
                "SCRFD detector unavailable (%s); falling back to RetinaFace",
                scrfd_status.get("error") or "model not found",
            )
        # Keep the package's validated maximum_accuracy profile for grouping
        # thresholds, disable tiling (duplicate tile-clipped boxes and 8-35x
        # slower on large photos) and secondary detectors (MTCNN/OpenCV Haar
        # false faces on maps, charts and logos).
        service.configure_detection(
            profile=PACKAGE_PROFILE,
            tiling=PACKAGE_TILING,
            detector_backend=detector_backend,
            min_confidence=MIN_SCORE,
            secondary_mode=PACKAGE_SECONDARY_MODE,
        )
        _ACTIVE_DETECTOR_BACKEND = detector_backend
        LOGGER.info(
            "smart-face-recognition ready: model=%s data_dir=%s detector=%s "
            "scrfd_model=%s min_score=%.2f",
            service.model_name or "Buffalo_L",
            data_dir,
            detector_backend,
            getattr(get_scrfd_detector(), "model_path", None) or "not found",
            MIN_SCORE,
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


def _box_edges(box) -> tuple[float, float, float, float] | None:
    """Return ``(left, top, right, bottom)`` for a dict or FaceBox."""
    try:
        if isinstance(box, dict):
            edges = (
                float(box["left"]),
                float(box["top"]),
                float(box["right"]),
                float(box["bottom"]),
            )
        else:
            edges = (
                float(box.left),
                float(box.top),
                float(box.right),
                float(box.bottom),
            )
    except (AttributeError, KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(value) for value in edges):
        return None
    return edges


def _landmark_stats(face: dict, width: float, height: float) -> tuple[int, int]:
    """Return ``(inside_image, valid_points)`` for predicted landmarks.

    Malformed landmark data returns ``(0, 0)`` so it does not reject a face;
    non-finite coordinates are ignored.
    """
    landmarks = face.get("landmarks")
    if not isinstance(landmarks, (list, tuple)) or not landmarks:
        return 0, 0
    inside = 0
    total = 0
    for point in landmarks:
        try:
            x = float(point[0])
            y = float(point[1])
        except (IndexError, TypeError, ValueError):
            return 0, 0
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        total += 1
        if 0.0 <= x <= width and 0.0 <= y <= height:
            inside += 1
    return inside, total


def _landmarks_in_image(face: dict, width: float, height: float) -> bool:
    """Return whether at least one predicted landmark lies inside the image.

    RetinaFace occasionally extrapolates a face from a bright image border or
    the back of a head with all five landmarks outside the frame.  Such a
    candidate has no visible facial features and must not become a face crop.
    Faces without a landmark list are kept so alternative detectors and test
    doubles stay compatible.
    """
    inside, total = _landmark_stats(face, width, height)
    return total == 0 or inside > 0


def _in_image_landmarks(
    face: dict, width: float, height: float
) -> list[tuple[float, float]] | None:
    """Return five finite landmarks only when all lie inside the image.

    Returns ``None`` for malformed lists, lists with fewer than five points or
    partial faces whose landmarks extend outside the image border.  Those keep
    the older, lenient compatibility behaviour instead of being rejected by
    the full geometry check.
    """
    landmarks = face.get("landmarks")
    if not isinstance(landmarks, (list, tuple)) or len(landmarks) < 5:
        return None
    points: list[tuple[float, float]] = []
    for point in landmarks[:5]:
        try:
            x = float(point[0])
            y = float(point[1])
        except (IndexError, TypeError, ValueError):
            return None
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if x < 0.0 or x > width or y < 0.0 or y > height:
            return None
        points.append((x, y))
    return points


def _implausible_face_geometry(
    face: dict, edges: tuple[float, float, float, float], width: float, height: float
) -> bool:
    """Reject boxes whose five landmarks cannot describe a real face.

    SCRFD and RetinaFace occasionally place a box on a logo, reflection or
    texture and report eye/mouth points in the wrong order or outside the box.
    The check requires only basic facial layout so real rotated and partially
    visible faces pass; any candidate without five in-image landmarks is left
    to the earlier backend/confidence/landmark filters.
    """
    points = _in_image_landmarks(face, width, height)
    if points is None:
        return False
    left, top, right, bottom = edges
    box_width = right - left
    box_height = bottom - top
    if box_width <= 0.0 or box_height <= 0.0:
        return True
    aspect = box_width / box_height
    if aspect < 0.35 or aspect > 2.5:
        return True
    margin_x = box_width * 0.25
    margin_y = box_height * 0.25
    if any(
        x < left - margin_x
        or x > right + margin_x
        or y < top - margin_y
        or y > bottom + margin_y
        for x, y in points
    ):
        return True
    left_eye, right_eye, nose, mouth_left, mouth_right = points
    eye_distance = math.hypot(
        right_eye[0] - left_eye[0], right_eye[1] - left_eye[1]
    )
    if eye_distance < box_width * 0.12 or eye_distance > box_width * 1.05:
        return True
    if abs(right_eye[1] - left_eye[1]) > box_height * 0.40:
        return True
    eye_mid_y = (left_eye[1] + right_eye[1]) / 2.0
    mouth_mid_y = (mouth_left[1] + mouth_right[1]) / 2.0
    if eye_mid_y < top - box_height * 0.08 or eye_mid_y > top + box_height * 0.72:
        return True
    if mouth_mid_y < eye_mid_y + box_height * 0.12:
        return True
    if mouth_mid_y > bottom + box_height * 0.12:
        return True
    nose_y = nose[1]
    if nose_y < eye_mid_y - box_height * 0.18 or nose_y > mouth_mid_y + box_height * 0.18:
        return True
    return False


def _diagnostic_landmarks(face: dict) -> list[list[float]] | None:
    landmarks = face.get("landmarks")
    if not isinstance(landmarks, (list, tuple)) or not landmarks:
        return None
    points: list[list[float]] = []
    for point in landmarks:
        try:
            x = float(point[0])
            y = float(point[1])
        except (IndexError, TypeError, ValueError):
            return None
        if math.isfinite(x) and math.isfinite(y):
            points.append([x, y])
    return points or None


def _diagnostic_quality(face: dict) -> tuple[float | None, list[str] | None]:
    score = face.get("quality_score")
    quality_score = None
    if isinstance(score, (int, float)) and math.isfinite(float(score)):
        quality_score = float(score)
    flags = face.get("quality_flags")
    quality_flags = None
    if isinstance(flags, (list, tuple)):
        quality_flags = [str(flag) for flag in flags]
    elif flags is not None:
        quality_flags = [str(flags)]
    return quality_score, quality_flags


def _evaluate_result(result: object) -> dict | None:
    """Apply the production filters and return accepted outputs + decisions.

    Diagnostic records never include embedding vectors; only vector validity
    and dimension metadata are kept.
    """
    if not isinstance(result, dict):
        return None
    try:
        width = float(result.get("width") or 0.0)
        height = float(result.get("height") or 0.0)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(width) and math.isfinite(height)) or width <= 0.0 or height <= 0.0:
        return None
    accepted: list[dict] = []
    decisions: list[dict] = []
    for index, face in enumerate(result.get("faces") or []):
        if not isinstance(face, dict):
            decisions.append(
                {"index": index, "decision": "rejected", "reason": "malformed_face_entry"}
            )
            continue
        backend = str(face.get("detector_backend") or "").strip().lower()
        try:
            score = float(face.get("detection_confidence"))
        except (TypeError, ValueError):
            score = None
        if score is not None and not math.isfinite(score):
            score = None
        edges = _box_edges(face.get("box"))
        raw_embedding = face.get("embedding") or []
        vector = _normalise_vector(raw_embedding)
        inside_count, total_count = _landmark_stats(face, width, height)
        quality_score, quality_flags = _diagnostic_quality(face)
        record: dict = {
            "index": index,
            "detector_backend": backend or None,
            "detection_confidence": score,
            "raw_box_pixels": (
                {
                    "left": edges[0],
                    "top": edges[1],
                    "right": edges[2],
                    "bottom": edges[3],
                }
                if edges is not None
                else None
            ),
            "landmarks": _diagnostic_landmarks(face),
            "landmarks_inside_image": inside_count,
            "landmarks_total": total_count,
            "quality_score": quality_score,
            "quality_flags": quality_flags,
            "embedding_dimension": len(raw_embedding)
            if isinstance(raw_embedding, (list, tuple))
            else None,
            "embedding_valid": vector is not None,
            "decision": "rejected",
            "reason": None,
            "final_box_normalized": None,
        }
        reason: str | None = None
        if backend not in ALLOWED_DETECTOR_BACKENDS:
            reason = "unsupported_detector_backend"
        elif score is None or score < MIN_SCORE:
            reason = "invalid_or_low_confidence"
        elif not _landmarks_in_image(face, width, height):
            reason = "all_landmarks_outside_image"
        elif edges is None:
            reason = "invalid_box"
        elif vector is None:
            reason = "invalid_embedding"
        if reason is not None:
            record["reason"] = reason
            decisions.append(record)
            continue
        left, top, right, bottom = edges
        # Clamp the box to the decoded image so TaskProcessing never receives
        # normalised coordinates outside [0, 1] (which would produce a wrong
        # crop in Recognize). A box clipped away completely is rejected.
        left = max(0.0, min(width, left))
        right = max(0.0, min(width, right))
        top = max(0.0, min(height, top))
        bottom = max(0.0, min(height, bottom))
        box_width = right - left
        box_height = bottom - top
        if box_width <= 0.0 or box_height <= 0.0:
            record["reason"] = "degenerate_box_after_clipping"
            decisions.append(record)
            continue
        if _implausible_face_geometry(face, (left, top, right, bottom), width, height):
            record["reason"] = "implausible_face_geometry"
            decisions.append(record)
            continue
        normalised = {
            "x": left / width,
            "y": top / height,
            "width": box_width / width,
            "height": box_height / height,
        }
        if (
            normalised["width"] < MIN_FACE_SIZE
            or normalised["height"] < MIN_FACE_SIZE
        ):
            record["reason"] = "face_too_small"
            decisions.append(record)
            continue
        record["decision"] = "accepted"
        record["reason"] = "accepted"
        record["final_box_normalized"] = normalised
        decisions.append(record)
        accepted.append(
            {
                "decision": record,
                "output": {
                    **normalised,
                    "score": score,
                    "angle": 0.0,
                    "vector": vector,
                },
            }
        )
    return {"width": width, "height": height, "accepted": accepted, "decisions": decisions}


def _decode_image_bytes(data: bytes, max_side: int | None = None):
    """Decode encoded image bytes to an RGB array, optionally downscaled.

    Runs in the download/loader thread so decoding overlaps with downloads and
    inference.  JPEG images use libjpeg draft decoding for large reductions,
    EXIF orientation is applied and the longest side is capped at
    ``max_side`` (default ``DECODE_SIZE``, ``0`` keeps full resolution).
    """
    if not isinstance(data, (bytes, bytearray, memoryview)):
        return None
    if len(data) > MAX_IMAGE_BYTES:
        LOGGER.warning("Skipping face image larger than %d bytes", MAX_IMAGE_BYTES)
        return None
    limit = int(DECODE_SIZE if max_side is None else max_side)
    try:
        import numpy as np
        from PIL import Image, ImageOps

        with Image.open(io.BytesIO(bytes(data))) as pil:
            width, height = pil.size
            if limit > 0 and max(width, height) > limit:
                scale = float(limit) / float(max(width, height))
                if (pil.format or "") in ("JPEG", "MPO"):
                    try:
                        pil.draft(
                            "RGB",
                            (
                                max(1, math.ceil(width * scale)),
                                max(1, math.ceil(height * scale)),
                            ),
                        )
                    except Exception:  # noqa: BLE001 - optional draft optimization
                        pass
            try:
                orientation = pil.getexif().get(0x0112, 1)
            except Exception:  # noqa: BLE001 - ignore malformed EXIF
                orientation = 1
            image = (
                ImageOps.exif_transpose(pil)
                if orientation not in (None, 1)
                else pil
            )
            if image.mode != "RGB":
                image = image.convert("RGB")
            if limit > 0 and max(image.size) > limit:
                image.thumbnail((limit, limit), Image.Resampling.LANCZOS)
            return np.array(image, dtype=np.uint8)
    except Exception as exc:  # noqa: BLE001 - one unreadable photo must not fail the task
        LOGGER.warning("Could not decode downloaded face image: %s", exc)
        return None


def _format_detections(result: object) -> str:
    evaluation = _evaluate_result(result)
    if evaluation is None:
        return ""
    return "\n".join(
        json.dumps(item["output"], separators=(",", ":"))
        for item in evaluation["accepted"]
    )


def detect_image_bytes(data: bytes) -> str:
    """Run package detection + embeddings for one encoded image."""
    service = _load_service()
    return _format_detections(
        service.detect_faces_detailed(data, include_embeddings=True)
    )


def detect_image_array(image) -> str:
    """Run package detection + embeddings for one decoded RGB array."""
    service = _load_service()
    return _format_detections(
        service.detect_faces_detailed(image, include_embeddings=True)
    )


def _diagnostic_report(service, result: object) -> dict:
    evaluation = _evaluate_result(result)
    if evaluation is None:
        return {"error": "invalid_detection_result"}
    return {
        "image": {"width": evaluation["width"], "height": evaluation["height"]},
        "config": {
            "model": getattr(service, "model_name", None) or "Buffalo_L",
            "profile": PACKAGE_PROFILE,
            "detector_backend": _ACTIVE_DETECTOR_BACKEND,
            "min_confidence": MIN_SCORE,
            "min_face_size": MIN_FACE_SIZE,
            "secondary_mode": PACKAGE_SECONDARY_MODE,
            "tiling": PACKAGE_TILING,
            "decode_size": DECODE_SIZE,
        },
        "accepted_count": len(evaluation["accepted"]),
        "faces": evaluation["decisions"],
    }


def diagnose_image_bytes(data: bytes) -> dict:
    """Return local, read-only detection diagnostics for one encoded image.

    The report contains every raw candidate, its filtering reason and the
    final normalised box.  Embedding vectors are never included.
    """
    service = _load_service()
    result = service.detect_faces_detailed(data, include_embeddings=True)
    return _diagnostic_report(service, result)


def diagnose_image_array(image) -> dict:
    """Return diagnostics for one decoded RGB array through the production path."""
    service = _load_service()
    result = service.detect_faces_detailed(image, include_embeddings=True)
    return _diagnostic_report(service, result)


def diagnose_image_file(path: str | Path) -> dict:
    """Decode a local image with the production loader and return diagnostics."""
    image = _load(str(path))
    if image is None:
        return {"error": "invalid_image"}
    return diagnose_image_array(image)


def _load(path: str):
    """Read and decode a downloaded image in the loader thread."""
    try:
        if os.path.getsize(path) > MAX_IMAGE_BYTES:
            LOGGER.warning(
                "Skipping downloaded face image %s larger than %d bytes",
                path,
                MAX_IMAGE_BYTES,
            )
            return None
        data = Path(path).read_bytes()
    except OSError as exc:
        LOGGER.warning("Could not read downloaded face image %s: %s", path, exc)
        return None
    return _decode_image_bytes(data)


def _infer(items: list) -> list[str]:
    """Infer a batch of decoded images, isolating per-image failures."""
    results: list[str] = []
    for item in items:
        if item is None:
            results.append("")
            continue
        try:
            if isinstance(item, (bytes, bytearray, memoryview)):
                results.append(detect_image_bytes(bytes(item)))
            else:
                results.append(detect_image_array(item))
        except Exception as exc:  # noqa: BLE001 - one unreadable photo must not fail the task
            LOGGER.warning("smart-face-recognition failed on an image: %s", exc)
            results.append("")
    return results


def build() -> Processor:
    """Build the TaskProcessing processor for ``recognize:image:facerecognition``."""
    batch_size = max(1, int(os.environ.get("SMARTFACE_BATCH_SIZE", "4")))
    return Processor(load=_load, infer=_infer, batch_size=batch_size)
