# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adapter around the production face pipeline in ``lib/classifiers/face.py``.

Nothing in this module re-implements detection, alignment or embedding: it
loads the production ``FacePipeline`` (exposed by ``face.build_pipeline()``)
and calls its real methods.  Image decoding, detection, alignment, embedding,
largest-face selection and JSON output follow the exact production code path.

An optional evaluation-only neutral border padding (``image_padding > 0``) can
be applied to decoded images before they enter the production pipeline.  It is
disabled by default and exists solely to diagnose detector framing limits on
tightly cropped datasets (for example CFP or LFW center crops); it never
changes production code, model weights, thresholds or alignment.
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

from .cache import EmbeddingCache, canonical_json_sha256, sha256_file

REPO_ROOT = Path(__file__).resolve().parents[1]


def configure_face_environment(
    *,
    storage_root: str | Path | None = None,
    model_pack: str | None = None,
    det_size: int | None = None,
    decode_size: int | None = None,
    force_cpu: bool | None = None,
) -> None:
    """Configure environment variables read by the production face module.

    Must be called before ``classifiers.face`` is imported in a fresh process
    for changes to model pack/detection/decode sizes to take effect.
    """
    os.environ.setdefault("APP_ID", "recognize_backend")
    if storage_root is not None:
        os.environ["APP_PERSISTENT_STORAGE"] = str(Path(storage_root).expanduser())
    elif not os.environ.get("APP_PERSISTENT_STORAGE"):
        default_storage = (
            Path(os.environ.get("RECOGNIZE_EVAL_STORAGE", Path.home() / ".cache" / "recognize_backend_eval" / "storage"))
        )
        os.environ["APP_PERSISTENT_STORAGE"] = str(default_storage.expanduser())
    if model_pack is not None:
        os.environ["RECOGNIZE_FACE_MODEL"] = str(model_pack)
    if det_size is not None:
        os.environ["RECOGNIZE_FACE_DET_SIZE"] = str(int(det_size))
    if decode_size is not None:
        os.environ["RECOGNIZE_FACE_DECODE_SIZE"] = str(int(decode_size))
    if force_cpu:
        os.environ["COMPUTE_DEVICE"] = "cpu"


def _import_face_module():
    lib_dir = str(REPO_ROOT / "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    return importlib.import_module("classifiers.face")


def load_production_pipeline(
    *,
    storage_root: str | Path | None = None,
    model_pack: str | None = None,
    det_size: int | None = None,
    decode_size: int | None = None,
    force_cpu: bool | None = None,
    image_padding: int = 0,
) -> "ProductionFacePipeline":
    """Load the production face pipeline and return an evaluation adapter.

    ``image_padding`` is an evaluation-only diagnostic option that adds a
    neutral gray border of that many pixels around each decoded image before
    detection.  The default ``0`` keeps the exact production input.
    """
    configure_face_environment(
        storage_root=storage_root,
        model_pack=model_pack,
        det_size=det_size,
        decode_size=decode_size,
        force_cpu=force_cpu,
    )
    face_module = _import_face_module()
    raw_pipeline = face_module.build_pipeline()
    return ProductionFacePipeline(
        raw_pipeline, face_module=face_module, image_padding=image_padding
    )


class ProductionFacePipeline:
    """Evaluation adapter wrapping ``classifiers.face.FacePipeline``."""

    def __init__(
        self,
        pipeline: Any,
        *,
        face_module: Any | None = None,
        image_padding: int = 0,
    ):
        padding = int(image_padding)
        if padding < 0:
            raise ValueError("image_padding must be zero or greater")
        self.pipeline = pipeline
        self.face_module = face_module
        self.image_padding = padding
        self._metadata_cache: dict[str, Any] | None = None

    def _prepare_image(self, image: Any) -> Any:
        """Apply optional evaluation-only border padding to a decoded image."""
        if self.image_padding <= 0:
            return image
        import cv2

        pad = self.image_padding
        return cv2.copyMakeBorder(
            image,
            pad,
            pad,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=(128, 128, 128),
        )

    # ------------------------------------------------------------------
    # Access to the production methods (used by benchmarks as well)
    # ------------------------------------------------------------------
    def load_image(self, path: str) -> Any:
        return self.pipeline.load(path)

    def detect(self, image: Any) -> tuple[Any, Any]:
        return self.pipeline.detect(image)

    def align(self, image: Any, keypoints: Any) -> Any:
        return self.pipeline.align(image, keypoints)

    def embed_crops(self, crops: list[Any]) -> list[np.ndarray]:
        return self.pipeline.embed(crops)

    def infer_batch(self, images: list[Any]) -> list[str]:
        return self.pipeline.infer_items(images)

    def provider_info(self) -> dict[str, list[str]]:
        try:
            return self.pipeline.provider_info()
        except Exception:  # noqa: BLE001 - optional metadata
            return {}

    # ------------------------------------------------------------------
    # Provenance / cache signature
    # ------------------------------------------------------------------
    def metadata(self) -> dict[str, Any]:
        if self._metadata_cache is not None:
            return self._metadata_cache
        face_module = self.face_module
        storage_path = None
        model_pack = None
        det_size = None
        decode_size = None
        recognition_size = None
        try:
            if face_module is not None:
                model_pack = getattr(face_module, "MODEL_PACK", None)
                det_size = getattr(face_module, "DET_SIZE", None)
                decode_size = getattr(face_module, "DECODE_SIZE", None)
                from nc_py_api.ex_app import persistent_storage

                storage_path = os.path.join(persistent_storage(), "insightface")
        except Exception:  # noqa: BLE001
            pass
        try:
            recognition_size = int(self.pipeline.recognition_size)
        except Exception:  # noqa: BLE001
            try:
                recognition_size = int(self.pipeline.recognizer.input_size[0])
            except Exception:  # noqa: BLE001
                recognition_size = None
        model_files: list[dict[str, Any]] = []
        if storage_path and model_pack:
            model_dir = Path(storage_path) / "models" / str(model_pack)
            if model_dir.is_dir():
                for model_file in sorted(model_dir.glob("*.onnx")):
                    model_files.append(
                        {
                            "name": model_file.name,
                            "size": int(model_file.stat().st_size),
                            "sha256": sha256_file(model_file),
                        }
                    )
        providers = self.provider_info()
        metadata = {
            "adapter": "classifiers.face.FacePipeline",
            "model_pack": model_pack,
            "det_size": det_size,
            "decode_size": decode_size,
            "recognition_size": recognition_size,
            "storage_root": storage_path,
            "model_files": model_files,
            "providers": providers,
            "face_pipeline_sha256": sha256_file(REPO_ROOT / "lib" / "classifiers" / "face.py")
            if (REPO_ROOT / "lib" / "classifiers" / "face.py").is_file()
            else None,
            "evaluation_image_padding_pixels": self.image_padding,
            "evaluation_preprocessing": (
                f"diagnostic_only: {self.image_padding}px neutral-gray border before production pipeline"
                if self.image_padding > 0
                else "production_exact"
            ),
        }
        self._metadata_cache = metadata
        return metadata

    def cache_signature(self) -> str:
        """Return a stable signature that invalidates caches on pipeline changes."""
        import cv2
        import insightface
        import onnxruntime
        import PIL

        metadata = self.metadata()
        payload = {
            "schema": 1,
            "model_pack": metadata.get("model_pack"),
            "det_size": metadata.get("det_size"),
            "decode_size": metadata.get("decode_size"),
            "recognition_size": metadata.get("recognition_size"),
            "face_pipeline_sha256": metadata.get("face_pipeline_sha256"),
            "model_files": metadata.get("model_files", []),
            "providers": metadata.get("providers", {}),
            "versions": {
                "insightface": getattr(insightface, "__version__", None),
                "onnxruntime": getattr(onnxruntime, "__version__", None),
                "numpy": np.__version__,
                "opencv": getattr(cv2, "__version__", None),
                "pillow": getattr(PIL, "__version__", None),
            },
        }
        # Preserve cache compatibility for the default production-exact path.
        if self.image_padding > 0:
            payload["evaluation_image_padding_pixels"] = self.image_padding
        return canonical_json_sha256(payload)

    # ------------------------------------------------------------------
    # Extraction and detection helpers
    # ------------------------------------------------------------------
    def extract_path(self, path: str) -> dict[str, Any]:
        """Run the production pipeline on one image and select the largest face."""
        started = time.perf_counter()
        try:
            image = self.load_image(path)
        except Exception as exc:  # noqa: BLE001 - corrupt images must be counted
            return {
                "status": "unreadable",
                "vector": None,
                "selected_face": None,
                "face_count": 0,
                "multiple_faces": False,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
            }
        if image is None or getattr(image, "size", 0) == 0:
            return {
                "status": "unreadable",
                "vector": None,
                "selected_face": None,
                "face_count": 0,
                "multiple_faces": False,
                "error": None,
                "elapsed_seconds": time.perf_counter() - started,
            }
        image = self._prepare_image(image)
        try:
            outputs = self.infer_batch([image])
            output = outputs[0] if outputs else ""
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "embedding_error",
                "vector": None,
                "selected_face": None,
                "face_count": 0,
                "multiple_faces": False,
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
            }
        faces: list[dict[str, Any]] = []
        for line in output.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                face = json.loads(line)
            except json.JSONDecodeError:
                continue
            faces.append(face)
        if not faces:
            return {
                "status": "no_face",
                "vector": None,
                "selected_face": None,
                "face_count": 0,
                "multiple_faces": False,
                "error": None,
                "elapsed_seconds": time.perf_counter() - started,
            }
        # Select the largest detected face (normalised width * height).
        selected_index = 0
        selected_area = -1.0
        for index, face in enumerate(faces):
            area = float(face.get("width", 0.0)) * float(face.get("height", 0.0))
            if area > selected_area:
                selected_area = area
                selected_index = index
        selected = faces[selected_index]
        try:
            vector = np.asarray(selected.get("vector", []), dtype=np.float32).ravel()
            norm = float(np.linalg.norm(vector))
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "embedding_error",
                "vector": None,
                "selected_face": None,
                "face_count": len(faces),
                "multiple_faces": len(faces) > 1,
                "error": f"invalid vector: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
            }
        if vector.size == 0 or not np.all(np.isfinite(vector)) or not np.isfinite(norm) or norm <= 1e-10:
            return {
                "status": "embedding_error",
                "vector": None,
                "selected_face": None,
                "face_count": len(faces),
                "multiple_faces": len(faces) > 1,
                "error": "zero or non-finite embedding norm",
                "elapsed_seconds": time.perf_counter() - started,
            }
        vector = vector / norm
        face_summary = {
            "bbox_norm": [
                float(selected.get("x", 0.0)),
                float(selected.get("y", 0.0)),
                float(selected.get("width", 0.0)),
                float(selected.get("height", 0.0)),
            ],
            "score": float(selected.get("score", 0.0)),
            "angle": float(selected.get("angle", 0.0)),
            "selected_index": int(selected_index),
        }
        return {
            "status": "ok",
            "vector": vector.astype(np.float32),
            "selected_face": face_summary,
            "face_count": len(faces),
            "multiple_faces": len(faces) > 1,
            "face_scores": [float(face.get("score", 0.0)) for face in faces],
            "error": None,
            "elapsed_seconds": time.perf_counter() - started,
        }

    def detect_path(
        self,
        path: str,
        *,
        score_threshold: float | None = None,
    ) -> dict[str, Any]:
        """Run the production detector on one image for detection benchmarks.

        ``score_threshold`` optionally lowers the SCRFD candidate score
        cutoff (the production app uses the InsightFace default 0.5) for the
        duration of this call.  This is an evaluation-only score cutoff: the
        detector weights, preprocessing, NMS and ``det_size`` are unchanged.
        It allows a full recall/precision curve on WIDER FACE.
        """
        started = time.perf_counter()
        try:
            image = self.load_image(path)
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "unreadable",
                "boxes": [],
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
            }
        if image is None or getattr(image, "size", 0) == 0:
            return {
                "status": "unreadable",
                "boxes": [],
                "error": None,
                "elapsed_seconds": time.perf_counter() - started,
            }
        image = self._prepare_image(image)
        detector = getattr(self.pipeline, "detector", None)
        previous_threshold = getattr(detector, "det_thresh", None) if detector is not None else None
        patched = False
        try:
            if score_threshold is not None and detector is not None:
                detector.det_thresh = float(score_threshold)
                patched = True
            bboxes, _kpss = self.detect(image)
            height, width = image.shape[:2]
            boxes: list[list[float]] = []
            if bboxes is not None:
                for row in np.asarray(bboxes, dtype=np.float64).reshape(-1, 5):
                    x1, y1, x2, y2, score = (float(value) for value in row[:5])
                    boxes.append([x1, y1, x2 - x1, y2 - y1, score])
            return {
                "status": "ok",
                "boxes": boxes,
                "image_width": int(width),
                "image_height": int(height),
                "error": None,
                "elapsed_seconds": time.perf_counter() - started,
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "status": "detection_error",
                "boxes": [],
                "error": f"{type(exc).__name__}: {exc}",
                "elapsed_seconds": time.perf_counter() - started,
            }
        finally:
            if patched and detector is not None:
                detector.det_thresh = previous_threshold


def extract_dataset_items(
    pipeline: ProductionFacePipeline,
    items: Iterable[Any],
    *,
    cache: EmbeddingCache | None = None,
    progress: Callable[[str], None] | None = None,
    flush_every: int = 100,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run the production pipeline over image items with optional caching.

    Returns ``(records_by_item_id, processing_counts)``.  Each record contains
    ``status``, ``vector`` (normalised np.ndarray or None), ``selected_face``,
    ``face_count`` and ``multiple_faces``.  Item metadata is annotated with
    the SHA-256 and size of the exact file evaluated for the manifest.
    """
    from .cache import sha256_file

    started = time.monotonic()
    counts: dict[str, Any] = {
        "images_considered": 0,
        "images_embedded": 0,
        "identities_embedded": 0,
        "unreadable": 0,
        "no_face": 0,
        "multiple_faces": 0,
        "embedding_errors": 0,
        "images_loaded_from_cache": 0,
        "images_processed": 0,
    }
    labels_embedded: set[str] = set()
    records: dict[str, dict[str, Any]] = {}
    dirty = 0
    for index, item in enumerate(items, start=1):
        counts["images_considered"] += 1
        try:
            digest = sha256_file(item.path)
            size = int(Path(item.path).stat().st_size)
        except OSError as exc:
            # Missing/unreadable files cannot be cached; count them as
            # unreadable so a partial dataset does not abort an evaluation.
            counts["unreadable"] += 1
            records[item.id] = {
                "item_id": item.id,
                "label": item.label,
                "path": item.path,
                "status": "unreadable",
                "vector": None,
                "selected_face": None,
                "face_count": 0,
                "multiple_faces": False,
                "face_scores": [],
                "error": f"{type(exc).__name__}: {exc}",
                "from_cache": False,
            }
            if progress is not None and index % 50 == 0:
                progress(
                    f"processed {index} images "
                    f"(embedded={counts['images_embedded']}, cache={counts['images_loaded_from_cache']})"
                )
            continue
        item.metadata["evaluated_sha256"] = digest
        item.metadata["evaluated_size"] = size
        cached_entry = None
        cached_vector = None
        if cache is not None:
            cached_entry, cached_vector = cache.get(digest)
        if cached_entry is not None and cached_entry.get("status") == "ok" and cached_vector is None:
            cached_entry = None
        if cached_entry is not None:
            record = {
                "item_id": item.id,
                "label": item.label,
                "path": item.path,
                "status": cached_entry.get("status", "ok"),
                "vector": None,
                "selected_face": cached_entry.get("selected_face"),
                "face_count": int(cached_entry.get("face_count", 0)),
                "multiple_faces": bool(cached_entry.get("multiple_faces", False)),
                "face_scores": cached_entry.get("face_scores", []),
                "error": cached_entry.get("error"),
                "from_cache": True,
            }
            if record["status"] == "ok" and cached_vector is not None:
                norm = float(np.linalg.norm(cached_vector))
                if np.isfinite(norm) and norm > 1e-10:
                    record["vector"] = (cached_vector / norm).astype(np.float32)
                else:
                    record["status"] = "embedding_error"
                    record["error"] = "invalid cached embedding norm"
            counts["images_loaded_from_cache"] += 1
        else:
            result = pipeline.extract_path(item.path)
            record = {
                "item_id": item.id,
                "label": item.label,
                "path": item.path,
                "status": result["status"],
                "vector": result.get("vector"),
                "selected_face": result.get("selected_face"),
                "face_count": int(result.get("face_count", 0)),
                "multiple_faces": bool(result.get("multiple_faces", False)),
                "face_scores": result.get("face_scores", []),
                "error": result.get("error"),
                "from_cache": False,
            }
            counts["images_processed"] += 1
            if cache is not None:
                cache_entry = {
                    "status": record["status"],
                    "selected_face": record["selected_face"],
                    "face_count": record["face_count"],
                    "multiple_faces": record["multiple_faces"],
                    "face_scores": record["face_scores"],
                    "error": record["error"],
                }
                cache.put(digest, cache_entry, record["vector"])
                dirty += 1
                if flush_every > 0 and dirty >= flush_every:
                    cache.flush()
                    dirty = 0
        status = record["status"]
        if status == "unreadable":
            counts["unreadable"] += 1
        elif status == "no_face":
            counts["no_face"] += 1
        elif status == "embedding_error":
            counts["embedding_errors"] += 1
        elif status == "ok":
            counts["images_embedded"] += 1
            labels_embedded.add(str(record["label"]))
            if record["multiple_faces"]:
                counts["multiple_faces"] += 1
        else:
            # Defensive: cache entries should only contain known statuses.
            counts["embedding_errors"] += 1
        records[item.id] = record
        if progress is not None and (index == 1 or index % 50 == 0 or index == counts["images_considered"]):
            # Progress is emitted periodically by the caller-facing helper.
            pass
        if progress is not None and index % 50 == 0:
            progress(
                f"processed {index} images "
                f"(embedded={counts['images_embedded']}, cache={counts['images_loaded_from_cache']})"
            )
    if cache is not None and dirty:
        cache.flush()
    counts["identities_embedded"] = len(labels_embedded)
    counts["elapsed_seconds"] = round(time.monotonic() - started, 3)
    counts["embedding_cache_status"] = cache.status if cache is not None else "disabled"
    return records, counts
