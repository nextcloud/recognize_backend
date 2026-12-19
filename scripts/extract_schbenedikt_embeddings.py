#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extract embeddings with the real SchBenedikt/face pipeline.

This helper is meant to be executed with the Python environment of a
SchBenedikt/face checkout (the evaluation comparison script shells out to it
when ``--schbenedikt-python`` is given).  It uses the real
``face_core.face_recognition_engine.FaceRecognitionEngine`` and
``face_core.utils.load_and_preprocess_image``; nothing of the external
pipeline is re-implemented here.

It reads a recognize_backend evaluation manifest (items with id/label/path),
selects the largest detected face per image (the same one-embedding-per-image
protocol as the recognize_backend evaluation), and writes:

* an NPZ embeddings cache compatible with the evaluation suite
  (``vectors``, ``labels``, ``ids``, ``metadata``);
* a JSON status file with per-item detection/embedding outcomes and
  provenance of the external checkout and model weights.

Example (run from the recognize_backend repository root)::

    FACE_DATA_DIR=/tmp/face-eval-data \
    /path/to/face/.venv/bin/python scripts/extract_schbenedikt_embeddings.py \
        --face-repo /path/to/face \
        --manifest evaluation/results/lfw_people_seed2026/manifest.json \
        --output-npz /path/to/cache/schbenedikt_lfw_people.npz
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_info(repo: Path) -> dict[str, Any]:
    info: dict[str, Any] = {}
    try:
        info["commit"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        info["dirty"] = bool(status)
        info["dirty_files"] = [line for line in status.splitlines() if line.strip()]
        diff = subprocess.run(
            ["git", "-C", str(repo), "diff"],
            check=False,
            capture_output=True,
        ).stdout
        if diff:
            info["tracked_diff_sha256"] = hashlib.sha256(diff).hexdigest()
        info["describe"] = subprocess.run(
            ["git", "-C", str(repo), "describe", "--tags", "--always", "--dirty"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001 - provenance is best effort
        pass
    return info


def _model_files(deepface_home: Path) -> list[dict[str, Any]]:
    """Hash only the weights used by the configured active pipeline.

    Older helper versions hashed every file in ``~/.deepface/weights``
    (several unused 0.5 GB age/gender/race models).  That added minutes of
    CPU time per extraction process without improving provenance, so the
    manifest is limited to the active Buffalo_L model directory, the
    RetinaFace detector weights and an explicitly configured SCRFD model.
    """
    files: list[dict[str, Any]] = []
    candidates: list[Path] = []
    if deepface_home.is_dir():
        for name in ("buffalo_l", "retinaface.h5"):
            path = deepface_home / name
            if path.is_dir():
                candidates.extend(sorted(path.rglob("*")))
            elif path.is_file():
                candidates.append(path)
    scrfd_path = os.environ.get("FACE_SCRFD_MODEL_PATH")
    if scrfd_path:
        candidates.append(Path(scrfd_path).expanduser())
    seen: set[Path] = set()
    for path in candidates:
        if path in seen or not path.is_file():
            continue
        if path.suffix.lower() not in {".onnx", ".h5", ".pb", ".tflite", ".bin"}:
            continue
        seen.add(path)
        try:
            name = str(path.relative_to(deepface_home))
        except ValueError:
            name = str(path)
        files.append(
            {
                "name": name,
                "size": int(path.stat().st_size),
                "sha256": _sha256_file(path),
            }
        )
    return files


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--face-repo", required=True, help="SchBenedikt/face checkout path")
    parser.add_argument("--manifest", required=True, help="recognize_backend manifest JSON with items")
    parser.add_argument("--output-npz", required=True, help="Output embeddings NPZ path")
    parser.add_argument("--output-status", default=None, help="Optional output JSON status path")
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test aid: process at most N items")
    parser.add_argument(
        "--pad-pixels",
        type=int,
        default=0,
        help="Evaluation-only diagnostic: add a neutral gray (128) border of N pixels before detection",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    repo = Path(args.face_repo).expanduser().resolve()
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    # Isolate settings/data of the external app; the comparison only needs
    # model inference and must not touch an existing face application index.
    os.environ.setdefault("FACE_DATA_DIR", "/tmp/face-eval-data")

    import cv2
    import deepface
    from face_core.config import FACE_DETECTION_BACKENDS, FACE_EMBEDDING_MODEL
    from face_core.face_recognition_engine import FaceRecognitionEngine
    from face_core.settings_store import (
        active_detector_backends,
        active_embedding_model,
        active_tiled_detection,
    )
    from face_core.utils import load_and_preprocess_image

    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    items = manifest.get("items", [])
    if args.limit > 0:
        items = items[: args.limit]
    if args.pad_pixels < 0:
        raise SystemExit("--pad-pixels must be zero or greater")
    pad_pixels = int(args.pad_pixels)

    engine = FaceRecognitionEngine()
    try:
        from face_core.settings_store import (
            active_detection_policy,
            active_grouping_margin,
            active_grouping_threshold,
            active_recognition_policy,
        )
    except Exception:  # noqa: BLE001 - older face revisions lack these helpers
        active_detection_policy = active_grouping_margin = None
        active_grouping_threshold = active_recognition_policy = None
    vectors: list[np.ndarray] = []
    labels: list[str] = []
    ids: list[str] = []
    records: list[dict[str, Any]] = []
    started = time.perf_counter()

    for index, item in enumerate(items, start=1):
        item_id = str(item["id"])
        label = str(item["label"])
        path = Path(str(item["path"]))
        record: dict[str, Any] = {
            "id": item_id,
            "label": label,
            "path": str(path),
            "status": "ok",
            "face_count": 0,
            "multiple_faces": False,
            "selected_face": None,
            "error": None,
            "from_cache": False,
        }
        image_started = time.perf_counter()
        try:
            image = load_and_preprocess_image(path)
            if image is None:
                record["status"] = "unreadable"
            else:
                if pad_pixels > 0:
                    image = np.pad(
                        image,
                        ((pad_pixels, pad_pixels), (pad_pixels, pad_pixels), (0, 0)),
                        mode="constant",
                        constant_values=128,
                    )
                faces = engine.detect_faces(image)
                record["face_count"] = len(faces)
                record["multiple_faces"] = len(faces) > 1
                record["face_boxes"] = [list(map(int, face)) for face in faces]
                diagnostics = dict(getattr(engine, "last_detection_diagnostics", {}) or {})
                record["detection_profile"] = diagnostics.get("profile")
                record["detectors_used"] = list(diagnostics.get("detectors_used") or [])
                record["detection_passes"] = len(diagnostics.get("passes") or [])
                if not faces:
                    record["status"] = "no_face"
                else:
                    # (top, right, bottom, left) boxes; largest face wins.
                    selected = max(
                        faces,
                        key=lambda box: max(0, int(box[1]) - int(box[3]))
                        * max(0, int(box[2]) - int(box[0])),
                    )
                    record["selected_face"] = list(map(int, selected))
                    embedding = engine.extract_face_embedding(image, selected)
                    if embedding is None or not np.any(embedding):
                        record["status"] = "embedding_error"
                    else:
                        vector = np.asarray(embedding, dtype=np.float32)
                        norm = float(np.linalg.norm(vector))
                        if norm <= 0.0:
                            record["status"] = "embedding_error"
                        else:
                            vector = vector / norm
                            vectors.append(vector)
                            labels.append(label)
                            ids.append(item_id)
        except Exception as exc:  # noqa: BLE001 - record per-item failure
            record["status"] = "embedding_error"
            record["error"] = f"{type(exc).__name__}: {exc}"
        record["elapsed_seconds"] = round(time.perf_counter() - image_started, 3)
        records.append(record)
        if index == 1 or index % 25 == 0 or index == len(items):
            embedded = sum(1 for entry in records if entry["status"] == "ok")
            print(
                f"processed {index}/{len(items)} embedded={embedded} "
                f"no_face={sum(1 for entry in records if entry['status'] == 'no_face')} "
                f"elapsed={time.perf_counter() - started:.1f}s",
                flush=True,
            )

    output_npz = Path(args.output_npz).expanduser()
    output_npz.parent.mkdir(parents=True, exist_ok=True)
    status_path = (
        Path(args.output_status).expanduser()
        if args.output_status
        else output_npz.with_name(output_npz.stem + "_status.json")
    )

    deepface_home = Path.home() / ".deepface" / "weights"
    provenance = {
        "pipeline": "SchBenedikt/face FaceRecognitionEngine (real external pipeline)",
        "face_repo": str(repo),
        "git": _git_info(repo),
        "face_data_dir": os.environ.get("FACE_DATA_DIR"),
        "configured_embedding_model": FACE_EMBEDDING_MODEL,
        "active_embedding_model": active_embedding_model(),
        "configured_detector_backends": list(FACE_DETECTION_BACKENDS),
        "active_detector_backends": active_detector_backends(),
        "active_tiled_detection": active_tiled_detection(),
        "active_detection_policy": active_detection_policy().to_dict() if active_detection_policy else None,
        "active_recognition_profile": (
            active_recognition_policy().name if active_recognition_policy else None
        ),
        "active_grouping_threshold": (
            active_grouping_threshold() if active_grouping_threshold else None
        ),
        "active_grouping_margin": active_grouping_margin() if active_grouping_margin else None,
        "pad_pixels": pad_pixels,
        "deepface_version": getattr(deepface, "__version__", None),
        "opencv_version": getattr(cv2, "__version__", None),
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "model_files": _model_files(deepface_home),
        "manifest": str(Path(args.manifest).expanduser().resolve()),
        "manifest_items": len(items),
        "items_processed": len(records),
        "images_embedded": len(vectors),
        "no_face": sum(1 for record in records if record["status"] == "no_face"),
        "unreadable": sum(1 for record in records if record["status"] == "unreadable"),
        "embedding_errors": sum(1 for record in records if record["status"] == "embedding_error"),
        "multiple_faces": sum(1 for record in records if record["multiple_faces"]),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
        "selection_protocol": "largest detected face per image",
    }

    matrix = (
        np.stack(vectors).astype(np.float32)
        if vectors
        else np.zeros((0, 512), dtype=np.float32)
    )
    np.savez(
        output_npz,
        vectors=matrix,
        labels=np.asarray(labels, dtype=str),
        ids=np.asarray(ids, dtype=str),
        metadata=np.asarray(json.dumps(provenance, sort_keys=True, ensure_ascii=False)),
    )
    status_payload = {
        "provenance": provenance,
        "records": records,
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(
        json.dumps(status_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {output_npz} and {status_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
