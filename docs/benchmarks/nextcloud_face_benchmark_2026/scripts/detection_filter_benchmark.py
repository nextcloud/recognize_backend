#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline detection/filter benchmark for the production face integration.

Runs the Recognize Backend production filter
(``lib/classifiers/smart_face.py``) with the installed
``smart-face-recognition`` package over the local 1,383-image benchmark and
compares the accepted detections with the benchmark ground truth (expected
main-face box). It reports:

* accepted detections vs expected main faces (IoU >= 0.5),
* extra detections and missed main faces,
* rejection reasons of the integration filter (backend, confidence, landmark
  visibility, degenerate boxes, invalid embeddings),
* box clipping statistics and a bounds check of all final boxes,
* per-image detection latency and total wall time,
* an optional grouping pass with the package grouper and the benchmark
  evaluator (``evaluate_grouping.py``),
* an optional threshold check on the hard-case images (0.60 vs 0.50).

Only aggregate results, anonymized file names and boxes are written. No images
or embeddings are committed and no Nextcloud database is touched.

Usage (from the repository root, inside the ExApp virtual environment):

    RECOGNIZE_SMART_FACE_DATA_DIR=~/.local/share/recognize_backend/smart_face \
    python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/detection_filter_benchmark.py

Use ``--self-test`` for a model-free check of the evaluation logic and
``--limit N`` for a quick run on the first N images.
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib
import importlib.metadata
import importlib.util
import json
import multiprocessing as mp
import os
import pickle
import platform
import statistics
import sys
import time
import types
from datetime import datetime, timezone
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BENCH_DIR / "data"
DEFAULT_IMAGES = BENCH_DIR / "images"
MATCH_IOU = 0.5
GROUPING_DEFAULTS = {
    "threshold": 0.37,
    "margin": 0.05,
    "core_min_size": 3,
    "min_cluster_size": 2,
    "min_detection_size": 0.03,
}
THRESHOLD_HARD_CASE_VALUES = (0.6, 0.5)

_SMART_FACE = None


# ---------------------------------------------------------------------------
# Pure helpers (also used by --self-test and unit tests)
# ---------------------------------------------------------------------------

def bbox_iou(a, b):
    """Return intersection-over-union for two normalised ``(x, y, w, h)`` boxes."""
    ax1, ay1, aw, ah = (float(value) for value in a)
    bx1, by1, bw, bh = (float(value) for value in b)
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def box_was_clipped(raw_box, width, height, tolerance=1e-6):
    """Return whether a raw pixel box extends outside the decoded image."""
    if not raw_box or not width or not height:
        return False
    return (
        raw_box["left"] < -tolerance
        or raw_box["top"] < -tolerance
        or raw_box["right"] > width + tolerance
        or raw_box["bottom"] > height + tolerance
    )


def box_within_normalized_bounds(box, tolerance=1e-9):
    """Return whether a normalized box is inside ``[0, 1]`` and non-degenerate."""
    try:
        x, y, width, height = (float(value) for value in box)
    except (TypeError, ValueError):
        return False
    return (
        x >= -tolerance
        and y >= -tolerance
        and width > 0.0
        and height > 0.0
        and x + width <= 1.0 + tolerance
        and y + height <= 1.0 + tolerance
    )


def evaluate_results(results, manifest, match_iou=MATCH_IOU):
    """Compare accepted detections with the expected main face per image.

    ``results`` is a list of per-image records with ``file``, ``accepted``
    (``box``/``score``/``clipped``) and ``decisions`` (``decision``/``reason``/
    ``detection_confidence``/``raw_box_pixels``). The detection with the
    largest IoU against the expected main-face box is the main face if its IoU
    reaches ``match_iou``; all other accepted detections are extras. Images
    without a matching accepted detection count as missed main faces.
    """
    expected = {item["file"]: item for item in manifest["files"]}
    total_expected = len(expected)
    by_file = {record["file"]: record for record in results}
    errors = [
        {"file": record["file"], "error": record["error"]}
        for record in results
        if record.get("error")
    ]

    reason_counts = collections.Counter()
    rejected_files = collections.defaultdict(list)
    main_detected = 0
    extra_detections = 0
    files_with_multiple = 0
    images_without_detection = 0
    missed_main = []
    extra_files = []
    clipped_boxes = 0
    out_of_bounds_boxes = 0
    accepted_total = 0
    candidate_total = 0
    decisions_total = 0
    low_confidence_rejected = []

    for file_name in sorted(expected):
        record = by_file.get(file_name)
        if record is None:
            continue
        ground = expected[file_name]
        accepted = record.get("accepted") or []
        decisions = record.get("decisions") or []
        accepted_total += len(accepted)
        candidate_total += len(decisions)
        decisions_total += len(decisions)
        if not accepted:
            images_without_detection += 1
        if len(accepted) > 1:
            files_with_multiple += 1
        clipped_boxes += sum(1 for item in accepted if item.get("clipped"))
        for item in accepted:
            if not box_within_normalized_bounds(item.get("box") or ()):
                out_of_bounds_boxes += 1
        for decision in decisions:
            if decision.get("decision") != "accepted":
                reason = str(decision.get("reason") or "unknown")
                reason_counts[reason] += 1
                rejected_files[reason].append(file_name)
                if reason == "invalid_or_low_confidence":
                    low_confidence_rejected.append(
                        {
                            "file": file_name,
                            "detection_confidence": decision.get("detection_confidence"),
                        }
                    )
        if not decisions:
            candidate_total += len(accepted)

        expected_box = (
            ground["expected_face_x"],
            ground["expected_face_y"],
            ground["expected_face_width"],
            ground["expected_face_height"],
        )
        scored = [
            (bbox_iou(item.get("box") or (0.0, 0.0, 0.0, 0.0), expected_box), index, item)
            for index, item in enumerate(accepted)
        ]
        scored.sort(key=lambda entry: entry[0], reverse=True)
        if scored and scored[0][0] >= match_iou:
            main_detected += 1
            extras = scored[1:]
        else:
            extras = scored
            best = scored[0] if scored else None
            missed_main.append(
                {
                    "file": file_name,
                    "subject": ground.get("subject"),
                    "accepted_detections": len(accepted),
                    "best_iou": round(best[0], 6) if best else None,
                    "best_score": best[2].get("score") if best else None,
                    "candidate_reasons": [
                        decision.get("reason")
                        for decision in decisions
                        if decision.get("decision") != "accepted"
                    ],
                }
            )
        extra_detections += len(extras)
        if extras:
            extra_files.append(
                {
                    "file": file_name,
                    "extras": len(extras),
                    "accepted": len(accepted),
                    "scores": [
                        round(float(item.get("score") or 0.0), 4)
                        for _, _, item in extras
                    ],
                }
            )

    unprocessed = sorted(set(expected) - set(by_file))
    expected_processed = sum(1 for file_name in expected if file_name in by_file)
    return {
        "images_total": total_expected,
        "images_processed": len(results) - len(errors),
        "expected_images_processed": expected_processed,
        "images_without_detection": images_without_detection,
        "errors": errors,
        "unprocessed_files": len(unprocessed),
        "accepted_detections": accepted_total,
        "raw_candidates": candidate_total,
        "diagnostic_decisions": decisions_total,
        "rejected_candidates": sum(reason_counts.values()),
        "rejection_reasons": dict(sorted(reason_counts.items())),
        "landmark_rejected_files": sorted(rejected_files.get("all_landmarks_outside_image", [])),
        "low_confidence_rejected": low_confidence_rejected,
        "main_faces_detected": main_detected,
        "main_faces_missed": expected_processed - main_detected,
        "main_detection_recall": (
            round(main_detected / expected_processed, 6) if expected_processed else None
        ),
        "missed_main_faces": missed_main,
        "extra_detections": extra_detections,
        "files_with_multiple_detections": files_with_multiple,
        "extra_detection_files": extra_files,
        "boxes_clamped": clipped_boxes,
        "boxes_out_of_normalized_bounds": out_of_bounds_boxes,
    }


def threshold_hard_cases(results, manifest, match_iou=MATCH_IOU):
    """Select files that exercise boundary filters and extra detections.

    Includes images with rejected candidates, missed main faces and images
    with more than one accepted detection (extra faces, partial border faces,
    duplicates and depicted faces from the extra-detection audit).
    """
    expected = {item["file"]: item for item in manifest["files"]}
    selected = set()
    for record in results:
        accepted = record.get("accepted") or []
        decisions = record.get("decisions") or []
        if any(decision.get("decision") != "accepted" for decision in decisions):
            selected.add(record["file"])
        if len(accepted) > 1:
            selected.add(record["file"])
        ground = expected.get(record["file"])
        if ground is None or not accepted:
            if ground is not None:
                selected.add(record["file"])
            continue
        expected_box = (
            ground["expected_face_x"],
            ground["expected_face_y"],
            ground["expected_face_width"],
            ground["expected_face_height"],
        )
        if max(bbox_iou(item.get("box") or (0, 0, 0, 0), expected_box) for item in accepted) < match_iou:
            selected.add(record["file"])
    return sorted(selected)


def summarize_subset(results, manifest, match_iou=MATCH_IOU):
    """Return the main benchmark counts for a subset of image results."""
    by_file = {record["file"]: record for record in results}
    expected = {item["file"]: item for item in manifest["files"]}
    accepted_total = 0
    main_detected = 0
    extra_detections = 0
    reasons = collections.Counter()
    files = []
    for file_name in sorted(by_file):
        record = by_file[file_name]
        ground = expected.get(file_name)
        accepted = record.get("accepted") or []
        accepted_total += len(accepted)
        for decision in record.get("decisions") or []:
            if decision.get("decision") != "accepted":
                reasons[str(decision.get("reason") or "unknown")] += 1
        main = False
        extras = len(accepted)
        if ground is not None and accepted:
            expected_box = (
                ground["expected_face_x"],
                ground["expected_face_y"],
                ground["expected_face_width"],
                ground["expected_face_height"],
            )
            ious = sorted(
                (bbox_iou(item.get("box") or (0, 0, 0, 0), expected_box) for item in accepted),
                reverse=True,
            )
            if ious and ious[0] >= match_iou:
                main = True
                extras = len(accepted) - 1
        main_detected += int(main)
        extra_detections += extras
        files.append(
            {
                "file": file_name,
                "accepted": len(accepted),
                "scores": [round(float(item.get("score") or 0.0), 4) for item in accepted],
                "main_detected": main,
                "extra_detections": extras,
                "rejected_reasons": [
                    decision.get("reason")
                    for decision in record.get("decisions") or []
                    if decision.get("decision") != "accepted"
                ],
            }
        )
    return {
        "images": len(by_file),
        "accepted_detections": accepted_total,
        "main_faces_detected": main_detected,
        "main_faces_missed": len(by_file) - main_detected,
        "extra_detections": extra_detections,
        "rejection_reasons": dict(sorted(reasons.items())),
        "files": files,
    }


def evaluator_rows(rows):
    """Convert snapshot rows to the dict shape used by ``evaluate_grouping``."""
    return [
        {
            "file": row["file"],
            "cluster_id": int(row["cluster_id"]),
            "detection_id": row["detection_id"],
            "bbox": (
                float(row["x"]),
                float(row["y"]),
                float(row["width"]),
                float(row["height"]),
            ),
        }
        for row in rows
    ]


def build_snapshot_rows(results, groups, min_cluster_size=2):
    """Return offline snapshot rows and cluster assignments for all detections.

    Only detections in groups of at least ``min_cluster_size`` faces are
    assigned; all other detections keep cluster id ``-1``.
    """
    assignment = {}
    valid_groups = []
    for group in groups:
        member_ids = [str(face_id) for face_id in group.get("face_ids") or []]
        if len(member_ids) >= min_cluster_size:
            valid_groups.append(sorted(member_ids))
    valid_groups.sort(key=lambda members: members[0])
    for index, member_ids in enumerate(valid_groups, 1):
        for face_id in member_ids:
            assignment[face_id] = index

    rows = []
    for record in sorted(results, key=lambda item: item["file"]):
        for index, item in enumerate(record.get("accepted") or []):
            face_id = f"{record['file']}::{index}"
            x, y, width, height = (float(value) for value in item["box"])
            rows.append(
                {
                    "file": record["file"],
                    "cluster_id": assignment.get(face_id, -1),
                    "detection_id": face_id,
                    "x": x,
                    "y": y,
                    "width": width,
                    "height": height,
                }
            )
    return rows


# ---------------------------------------------------------------------------
# Worker functions
# ---------------------------------------------------------------------------

def _import_smart_face(backend_lib):
    lib_dir = Path(backend_lib).resolve()
    if str(lib_dir) not in sys.path:
        sys.path.insert(0, str(lib_dir))
    if "classifiers" not in sys.modules:
        package = types.ModuleType("classifiers")
        package.__path__ = [str(lib_dir / "classifiers")]
        sys.modules["classifiers"] = package
    return importlib.import_module("classifiers.smart_face")


def _set_thread_env():
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ.setdefault(key, "1")


def _limit_worker_threads(threads):
    """Limit ONNX Runtime and OpenCV threads per worker process.

    ONNX Runtime sessions created by DeepFace/RetinaFace default to one
    intra-op thread per CPU core. Six workers would create hundreds of
    competing threads on an 8-core CPU and slow the benchmark down by an order
    of magnitude. Limiting each worker to one thread keeps the aggregate CPU
    use bounded; detection results are unchanged.
    """
    count = max(1, int(threads))
    try:
        import onnxruntime as ort

        original = ort.SessionOptions
        if not getattr(original, "_smartface_thread_limited", False):
            def _limited_session_options(*args, **kwargs):
                options = original(*args, **kwargs)
                options.intra_op_num_threads = count
                options.inter_op_num_threads = 1
                return options

            _limited_session_options._smartface_thread_limited = True
            ort.SessionOptions = _limited_session_options
    except Exception:  # noqa: BLE001 - optional runtime
        pass
    try:
        import cv2

        cv2.setNumThreads(count)
    except Exception:  # noqa: BLE001 - optional runtime
        pass


def _init_worker(backend_lib, threshold=None, threads=2):
    global _SMART_FACE
    _set_thread_env()
    _limit_worker_threads(threads)
    _SMART_FACE = _import_smart_face(backend_lib)
    service = _SMART_FACE._load_service()
    if threshold is not None:
        _SMART_FACE.MIN_SCORE = float(threshold)
        service.configure_detection(
            profile=_SMART_FACE.PACKAGE_PROFILE,
            tiling=_SMART_FACE.PACKAGE_TILING,
            detector_backend=_SMART_FACE.PACKAGE_DETECTOR_BACKEND,
            min_confidence=float(threshold),
            secondary_mode=_SMART_FACE.PACKAGE_SECONDARY_MODE,
        )
    return _SMART_FACE


def _process_image(path_str):
    started = time.perf_counter()
    path = Path(path_str)
    record = {
        "file": path.name,
        "width": 0.0,
        "height": 0.0,
        "seconds": 0.0,
        "error": None,
        "accepted": [],
        "decisions": [],
    }
    try:
        data = path.read_bytes()
        service = _SMART_FACE._load_service()
        result = service.detect_faces_detailed(data, include_embeddings=True)
        evaluation = _SMART_FACE._evaluate_result(result)
        if evaluation is None:
            raise ValueError("invalid_detection_result")
        width = float(evaluation["width"])
        height = float(evaluation["height"])
        record["width"] = width
        record["height"] = height
        for item in evaluation["accepted"]:
            output = item["output"]
            decision = item["decision"]
            record["accepted"].append(
                {
                    "box": [
                        output["x"],
                        output["y"],
                        output["width"],
                        output["height"],
                    ],
                    "score": float(output["score"]),
                    "vector": [float(value) for value in output["vector"]],
                    "clipped": box_was_clipped(decision.get("raw_box_pixels"), width, height),
                }
            )
        for decision in evaluation["decisions"]:
            record["decisions"].append(
                {
                    "decision": decision.get("decision"),
                    "reason": decision.get("reason"),
                    "detector_backend": decision.get("detector_backend"),
                    "detection_confidence": decision.get("detection_confidence"),
                    "landmarks_inside_image": decision.get("landmarks_inside_image"),
                    "landmarks_total": decision.get("landmarks_total"),
                    "raw_box_pixels": decision.get("raw_box_pixels"),
                    "accepted_box": decision.get("final_box_normalized"),
                }
            )
    except Exception as exc:  # noqa: BLE001 - one unreadable image must not fail the run
        record["error"] = f"{type(exc).__name__}: {exc}"
    record["seconds"] = round(time.perf_counter() - started, 4)
    return record


def _group_detections(results, **grouping):
    import numpy as np
    from face_core.face_grouping import group_embeddings_staged

    face_ids = []
    embeddings = []
    for record in sorted(results, key=lambda item: item["file"]):
        for index, item in enumerate(record.get("accepted") or []):
            x, y, width, height = (float(value) for value in item["box"])
            if width < grouping["min_detection_size"] or height < grouping["min_detection_size"]:
                continue
            face_ids.append(f"{record['file']}::{index}")
            embeddings.append(np.asarray(item["vector"], dtype=np.float32))
    started = time.perf_counter()
    if not face_ids:
        return {"groups": [], "eligible": 0, "seconds": 0.0}
    result = group_embeddings_staged(
        face_ids,
        embeddings,
        threshold=float(grouping["threshold"]),
        margin=float(grouping["margin"]),
        core_min_size=int(grouping["core_min_size"]),
        include_proposals=False,
    )
    groups = result.get("groups") or []
    return {
        "groups": groups,
        "eligible": len(face_ids),
        "seconds": round(time.perf_counter() - started, 4),
    }


def _load_evaluator():
    path = Path(__file__).resolve().with_name("evaluate_grouping.py")
    spec = importlib.util.spec_from_file_location("benchmark_evaluate_grouping", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def _quantile(values, fraction):
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int(round(fraction * (len(ordered) - 1)))))
    return ordered[index]


# ---------------------------------------------------------------------------
# Self-test
# ---------------------------------------------------------------------------

def run_self_test():
    """Model-free checks for the benchmark evaluation helpers."""
    manifest = {
        "files": [
            {
                "file": "a.jpg",
                "subject": "subject_1",
                "expected_face_x": 0.1,
                "expected_face_y": 0.1,
                "expected_face_width": 0.2,
                "expected_face_height": 0.2,
            },
            {
                "file": "b.jpg",
                "subject": "subject_1",
                "expected_face_x": 0.5,
                "expected_face_y": 0.5,
                "expected_face_width": 0.2,
                "expected_face_height": 0.2,
            },
            {
                "file": "c.jpg",
                "subject": "subject_2",
                "expected_face_x": 0.5,
                "expected_face_y": 0.5,
                "expected_face_width": 0.2,
                "expected_face_height": 0.2,
            },
        ]
    }
    results = [
        {
            "file": "a.jpg",
            "error": None,
            "accepted": [
                {"box": [0.1, 0.1, 0.2, 0.2], "score": 0.95, "clipped": True},
                {"box": [0.6, 0.6, 0.1, 0.1], "score": 0.7, "clipped": False},
            ],
            "decisions": [
                {"decision": "accepted", "reason": "accepted"},
                {"decision": "accepted", "reason": "accepted"},
                {
                    "decision": "rejected",
                    "reason": "all_landmarks_outside_image",
                    "detection_confidence": 0.9,
                },
            ],
        },
        {
            "file": "b.jpg",
            "error": None,
            "accepted": [],
            "decisions": [],
        },
        {
            "file": "c.jpg",
            "error": None,
            "accepted": [{"box": [0.0, 0.0, 0.1, 0.1], "score": 0.8, "clipped": False}],
            "decisions": [{"decision": "accepted", "reason": "accepted"}],
        },
    ]
    report = evaluate_results(results, manifest)
    assert report["images_total"] == 3
    assert report["accepted_detections"] == 3
    assert report["raw_candidates"] == 4
    assert report["rejected_candidates"] == 1
    assert report["rejection_reasons"] == {"all_landmarks_outside_image": 1}
    assert report["landmark_rejected_files"] == ["a.jpg"]
    assert report["main_faces_detected"] == 1
    assert report["main_faces_missed"] == 2
    assert report["extra_detections"] == 2
    assert report["files_with_multiple_detections"] == 1
    assert report["boxes_clamped"] == 1
    assert report["boxes_out_of_normalized_bounds"] == 0
    assert sorted(item["file"] for item in report["missed_main_faces"]) == ["b.jpg", "c.jpg"]
    assert threshold_hard_cases(results, manifest) == ["a.jpg", "b.jpg", "c.jpg"]
    subset = summarize_subset(results, manifest)
    assert subset["images"] == 3
    assert subset["main_faces_detected"] == 1
    assert subset["main_faces_missed"] == 2
    assert subset["extra_detections"] == 2
    rows = build_snapshot_rows(
        results,
        [
            {"face_ids": ["a.jpg::0", "a.jpg::1"]},
            {"face_ids": ["c.jpg::0"]},
        ],
        min_cluster_size=2,
    )
    assert [(row["file"], row["cluster_id"]) for row in rows] == [
        ("a.jpg", 1),
        ("a.jpg", 1),
        ("c.jpg", -1),
    ]
    evaluator = _load_evaluator()
    evaluator_manifest = {
        "benchmark": "self-test",
        "selection": {"identity_count": 2},
        "files": manifest["files"],
    }
    evaluator_report, _ = evaluator.evaluate(
        evaluator_rows(rows),
        evaluator_manifest,
        {item["file"]: item for item in evaluator_manifest["files"]},
    )
    assert evaluator_report["detections_total"] == 3
    assert evaluator_report["extra_unlabelled_detections"] == 1
    assert evaluator_report["mixed_clusters"] == 0
    assert box_was_clipped({"left": -1, "top": 0, "right": 10, "bottom": 10}, 10, 10)
    assert not box_was_clipped({"left": 0, "top": 0, "right": 10, "bottom": 10}, 10, 10)
    assert box_within_normalized_bounds((0.1, 0.1, 0.2, 0.2))
    assert not box_within_normalized_bounds((0.9, 0.1, 0.2, 0.2))
    print("self-test passed")
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Offline detection/filter benchmark for lib/classifiers/smart_face.py"
    )
    parser.add_argument("--self-test", action="store_true", help="Run model-free checks and exit")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--manifest", type=Path, default=DATA_DIR / "manifest.json")
    parser.add_argument("--backend-lib", type=Path, default=Path(__file__).resolve().parents[4] / "lib")
    parser.add_argument("--data-dir", type=Path, help="Set RECOGNIZE_SMART_FACE_DATA_DIR for the workers")
    parser.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 4))
    parser.add_argument(
        "--worker-threads",
        type=int,
        default=2,
        help="ONNX Runtime/OpenCV threads per worker (default 2: 4 workers x 2 threads on 8 cores)",
    )
    parser.add_argument("--limit", type=int, help="Process only the first N benchmark images")
    parser.add_argument("--json-out", type=Path, default=DATA_DIR / "detection_filter_benchmark.json")
    parser.add_argument(
        "--snapshot-out",
        type=Path,
        default=DATA_DIR / "offline_post_filter_snapshot.csv",
    )
    parser.add_argument("--skip-grouping", action="store_true")
    parser.add_argument("--skip-threshold-check", action="store_true")
    parser.add_argument(
        "--cache-out",
        type=Path,
        help="Write raw detection results (including vectors) to a local pickle cache",
    )
    parser.add_argument(
        "--cache-in",
        type=Path,
        help="Reuse raw detection results from a local pickle cache instead of re-running detection",
    )
    parser.add_argument("--threshold", type=float, default=GROUPING_DEFAULTS["threshold"])
    parser.add_argument("--margin", type=float, default=GROUPING_DEFAULTS["margin"])
    parser.add_argument("--core-min-size", type=int, default=GROUPING_DEFAULTS["core_min_size"])
    parser.add_argument("--min-cluster-size", type=int, default=GROUPING_DEFAULTS["min_cluster_size"])
    parser.add_argument(
        "--min-detection-size",
        type=float,
        default=GROUPING_DEFAULTS["min_detection_size"],
    )
    return parser.parse_args(argv)


def _run_pool(backend_lib, files, workers, threshold=None, threads=2):
    _set_thread_env()
    try:
        context = mp.get_context("fork")
    except ValueError:  # pragma: no cover - non-POSIX fallback
        context = mp.get_context()
    results = []
    started = time.perf_counter()
    with context.Pool(
        processes=max(1, workers),
        initializer=_init_worker,
        initargs=(str(backend_lib), threshold, threads),
    ) as pool:
        for index, record in enumerate(
            pool.imap_unordered(_process_image, [str(path) for path in files], chunksize=2),
            1,
        ):
            results.append(record)
            if index % 50 == 0 or index == len(files):
                elapsed = time.perf_counter() - started
                print(
                    f"{index}/{len(files)} processed in {elapsed:.1f}s "
                    f"({index / elapsed:.2f} img/s), errors={sum(1 for item in results if item['error'])}",
                    file=sys.stderr,
                    flush=True,
                )
    results.sort(key=lambda item: item["file"])
    return results, round(time.perf_counter() - started, 3)


def main(argv=None):
    args = _parse_args(argv)
    if args.self_test:
        return run_self_test()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    all_files = [item["file"] for item in manifest["files"]]
    if args.limit is not None:
        all_files = all_files[: max(0, args.limit)]
    images = []
    missing = []
    for name in all_files:
        path = args.images / name
        if path.is_file():
            images.append(path)
        else:
            missing.append(name)
    if missing:
        print(f"error: {len(missing)} benchmark images missing, first: {missing[:5]}", file=sys.stderr)
        return 2
    if not images:
        print("error: no benchmark images found", file=sys.stderr)
        return 2

    if args.data_dir:
        os.environ["RECOGNIZE_SMART_FACE_DATA_DIR"] = str(args.data_dir)
    _set_thread_env()

    module = _import_smart_face(args.backend_lib)
    config = {
        "model": getattr(module, "DEFAULT_MODEL", None),
        "profile": module.PACKAGE_PROFILE,
        "detector_backend": module.PACKAGE_DETECTOR_BACKEND,
        "min_confidence": module.MIN_SCORE,
        "secondary_mode": module.PACKAGE_SECONDARY_MODE,
        "tiling": module.PACKAGE_TILING,
        "package_version": importlib.metadata.version("smart-face-recognition"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "workers": max(1, args.workers),
        "worker_threads": max(1, args.worker_threads),
        "match_iou": MATCH_IOU,
    }
    print(f"Benchmarking {len(images)} images with {config['workers']} workers", file=sys.stderr)

    started_at = datetime.now(timezone.utc).isoformat()
    if args.cache_in:
        cached = pickle.loads(args.cache_in.read_bytes())
        results = cached["results"]
        wall_seconds = float(cached.get("wall_seconds") or 0.0)
        started_at = cached.get("started_at") or started_at
        print(f"Reused detection cache: {args.cache_in} ({len(results)} results)", file=sys.stderr)
    else:
        results, wall_seconds = _run_pool(
            args.backend_lib,
            images,
            args.workers,
            threads=args.worker_threads,
        )
        if args.cache_out:
            args.cache_out.parent.mkdir(parents=True, exist_ok=True)
            args.cache_out.write_bytes(
                pickle.dumps(
                    {
                        "results": results,
                        "wall_seconds": wall_seconds,
                        "started_at": started_at,
                    }
                )
            )
            print(f"Wrote detection cache -> {args.cache_out}", file=sys.stderr)
    detection = evaluate_results(results, manifest)
    latencies = [item["seconds"] for item in results if not item["error"]]
    timing = {
        "wall_seconds": wall_seconds,
        "images_per_second": round(len(results) / wall_seconds, 3) if wall_seconds else None,
        "image_seconds_mean": round(statistics.mean(latencies), 4) if latencies else None,
        "image_seconds_p50": round(statistics.median(latencies), 4) if latencies else None,
        "image_seconds_p95": (
            round(_quantile(latencies, 0.95), 4) if latencies else None
        ),
        "image_seconds_max": round(max(latencies), 4) if latencies else None,
        "workers": max(1, args.workers),
    }

    report = {
        "benchmark": manifest.get("benchmark"),
        "generated_utc": started_at,
        "config": config,
        "detection": detection,
        "timing": timing,
        "grouping": None,
        "threshold_check": None,
    }

    grouping_config = {
        "threshold": args.threshold,
        "margin": args.margin,
        "core_min_size": args.core_min_size,
        "min_cluster_size": args.min_cluster_size,
        "min_detection_size": args.min_detection_size,
    }
    if not args.skip_grouping:
        print("Running offline grouping benchmark", file=sys.stderr)
        grouped = _group_detections(results, **grouping_config)
        rows = build_snapshot_rows(
            results,
            grouped["groups"],
            min_cluster_size=args.min_cluster_size,
        )
        evaluator = _load_evaluator()
        ground_truth = {item["file"]: item for item in manifest["files"]}
        grouping_report, _outcomes = evaluator.evaluate(
            evaluator_rows(rows),
            manifest,
            ground_truth,
        )
        grouping_report["offline_reproduction"] = True
        grouping_report["note"] = (
            "Offline reproduction of the grouping-bridge configuration from the "
            "detections accepted by the production filter; cluster IDs are local "
            "to this snapshot."
        )
        report["grouping"] = {
            "config": grouping_config,
            "eligible_detections": grouped["eligible"],
            "grouping_seconds": grouped["seconds"],
            "result": grouping_report,
        }
        args.snapshot_out.parent.mkdir(parents=True, exist_ok=True)
        with args.snapshot_out.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=["file", "cluster_id", "detection_id", "x", "y", "width", "height"],
            )
            writer.writeheader()
            writer.writerows(rows)
        print(f"Wrote offline snapshot rows: {len(rows)} -> {args.snapshot_out}", file=sys.stderr)

    if not args.skip_threshold_check:
        hard_cases = threshold_hard_cases(results, manifest)
        hard_paths = [args.images / name for name in hard_cases]
        print(f"Threshold check on {len(hard_paths)} hard-case images (0.60 vs 0.50)", file=sys.stderr)
        hard_case_set = set(hard_cases)
        baseline_subset = summarize_subset(
            [record for record in results if record["file"] in hard_case_set],
            manifest,
        )
        low_results, low_wall = _run_pool(
            args.backend_lib,
            hard_paths,
            min(args.workers, 4),
            threshold=0.5,
            threads=args.worker_threads,
        )
        low_subset = summarize_subset(low_results, manifest)
        changes = []
        baseline_by_file = {item["file"]: item for item in baseline_subset["files"]}
        low_by_file = {item["file"]: item for item in low_subset["files"]}
        for file_name in hard_cases:
            before = baseline_by_file.get(file_name, {})
            after = low_by_file.get(file_name, {})
            if (
                before.get("accepted") != after.get("accepted")
                or before.get("main_detected") != after.get("main_detected")
                or before.get("rejected_reasons") != after.get("rejected_reasons")
            ):
                changes.append(
                    {
                        "file": file_name,
                        "accepted_060": before.get("accepted"),
                        "accepted_050": after.get("accepted"),
                        "main_detected_060": before.get("main_detected"),
                        "main_detected_050": after.get("main_detected"),
                        "extra_060": before.get("extra_detections"),
                        "extra_050": after.get("extra_detections"),
                        "rejected_060": before.get("rejected_reasons"),
                        "rejected_050": after.get("rejected_reasons"),
                        "scores_050": after.get("scores"),
                    }
                )
        report["threshold_check"] = {
            "note": (
                "Selected hard-case images (rejected candidates, multiple accepted "
                "detections, missed main faces) re-run with min_confidence=0.50; "
                "not a full benchmark run. Both thresholds keep the landmark filter."
            ),
            "images_checked": hard_cases,
            "thresholds": list(THRESHOLD_HARD_CASE_VALUES),
            "at_060": baseline_subset,
            "at_050": low_subset,
            "at_050_wall_seconds": low_wall,
            "changes": changes,
        }
        print(
            f"0.50 subset: main={low_subset['main_faces_detected']}/{low_subset['images']} "
            f"extras={low_subset['extra_detections']} reasons={low_subset['rejection_reasons']}",
            file=sys.stderr,
        )

    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")

    print(
        f"Detection: {detection['accepted_detections']} accepted "
        f"({detection['main_faces_detected']} main, {detection['extra_detections']} extra, "
        f"{detection['main_faces_missed']} missed), "
        f"rejected={detection['rejected_candidates']}, wall={wall_seconds}s",
        file=sys.stderr,
    )
    if report["grouping"]:
        result = report["grouping"]["result"]
        print(
            f"Grouping: {result['clusters_created']} clusters, "
            f"{result['identities_fully_intact']} intact identities, "
            f"pairwise F1={result['pairwise_f1']}, mixed={result['mixed_clusters']}",
            file=sys.stderr,
        )
    print(f"Wrote benchmark report -> {args.json_out}", file=sys.stderr)
    return 0 if not detection["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
