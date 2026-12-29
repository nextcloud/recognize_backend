#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Re-run the 2026 face benchmark with the improved package and integration.

Runs the production detection/filter path
(``lib/classifiers/smart_face.py``) with smart-face-recognition 1.8.0 (SCRFD
primary detector, ``maximum_accuracy`` profile, ``min_confidence=0.60``,
tiling/secondary detectors disabled) over:

* the original 1,383-image grouping benchmark,
* the 1,726-image extension grouping benchmark (LFW, CelebA remaining,
  CASIA-WebFace, CFP),
* the 80-image WIDER multi-face detection subset.

Then groups all 3,109 grouping images together with the package's
Immich-inspired core/minFaces mutual-kNN grouper (core threshold 0.45, weak-edge
threshold 0.36, core_min_size 3, margin 0.05, k=20, bounded core-attachment
refinement with attach_tolerance 0.015) and evaluates the
original benchmark, the extension benchmark, each extension dataset and the
combined library. It also runs an incremental holdout simulation with
``assign_new_faces_incremental`` (multi-vote, title/id-preserving bridge
behaviour, trust-aware prototypes).

Only aggregate JSON/CSV artifacts (anonymized file names, boxes, scores and
cluster IDs) are written. Vectors are kept in a local cache outside the
repository (default ``/tmp/improvements_detections_cache.pkl``).

Usage (from the repository root, backend virtual environment):

    python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/improvements_benchmark.py \
        --images-original /path/to/original/images \
        --images-extension /path/to/extension/images \
        --workers 6 --worker-threads 2
"""
from __future__ import annotations

import argparse
import collections
import csv
import importlib.metadata
import json
import multiprocessing as mp
import os
import pickle
import platform
import random
import statistics
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BENCH_DIR / "data"
OUT_DIR_DEFAULT = DATA_DIR / "improvements"
SCRIPT_DIR = Path(__file__).resolve().parent
LIB_DIR = Path(__file__).resolve().parents[4] / "lib"
DEFAULT_ORIGINAL_IMAGES = Path(
    os.environ.get("NEXTCLOUD_FACE_BENCH_IMAGES", str(BENCH_DIR / "images"))
)
DEFAULT_EXTENSION_IMAGES = Path(
    os.environ.get(
        "NEXTCLOUD_FACE_BENCH_EXT_IMAGES",
        str(BENCH_DIR.parent / "nextcloud_face_benchmark_2026_ext" / "images"),
    )
)
DEFAULT_CACHE = Path("/tmp/improvements_detections_cache.pkl")
GROUPING_CONFIG = {
    "threshold": 0.45,
    "weak_threshold": 0.36,
    "margin": 0.05,
    "core_min_size": 3,
    "min_cluster_size": 2,
    "min_detection_size": 0.03,
    "k_neighbors": 20,
    "attach_tolerance": 0.015,
}


if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import detection_filter_benchmark as DFB  # noqa: E402
import evaluate_grouping as EVALUATOR  # noqa: E402
import evaluate_wider as WIDER_EVAL  # noqa: E402


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n", encoding="utf-8")


def _write_snapshot(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["file", "cluster_id", "detection_id", "x", "y", "width", "height"]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _timing(records, wall_seconds, workers):
    seconds = sorted(float(record.get("seconds") or 0.0) for record in records)
    total = len(records)

    def quantile(fraction):
        if not seconds:
            return None
        index = min(len(seconds) - 1, max(0, int(round(fraction * (len(seconds) - 1)))))
        return round(seconds[index], 4)

    return {
        "wall_seconds": round(float(wall_seconds), 3),
        "images_per_second": round(total / wall_seconds, 3) if wall_seconds else None,
        "image_seconds_mean": round(statistics.fmean(seconds), 4) if seconds else None,
        "image_seconds_p50": quantile(0.5),
        "image_seconds_p95": quantile(0.95),
        "image_seconds_max": round(max(seconds), 4) if seconds else None,
        "workers": workers,
    }


def _run_detection_set(name, images_dir, files, backend_lib, workers, worker_threads):
    paths = []
    missing = []
    for filename in files:
        path = images_dir / filename
        if path.is_file():
            paths.append(path)
        else:
            missing.append(filename)
    if missing:
        raise FileNotFoundError(f"{name}: missing {len(missing)} images, first: {missing[:5]}")
    print(f"[detect] {name}: {len(paths)} images, workers={workers} threads={worker_threads}", file=sys.stderr, flush=True)
    records, wall = DFB._run_pool(
        str(backend_lib),
        paths,
        workers,
        threshold=0.6,
        threads=worker_threads,
    )
    errors = [record for record in records if record.get("error")]
    if errors:
        print(f"[detect] {name}: {len(errors)} errors, first: {errors[0]['file']}: {errors[0]['error']}", file=sys.stderr, flush=True)
    timing = _timing(records, wall, workers)
    print(
        f"[detect] {name}: {len(records)} processed in {timing['wall_seconds']}s "
        f"({timing['images_per_second']} img/s), errors={len(errors)}",
        file=sys.stderr,
        flush=True,
    )
    return records, timing


def _group_combined(records):
    import numpy as np
    from face_core.face_grouping import group_embeddings_staged

    face_ids = []
    embeddings = []
    for record in sorted(records, key=lambda item: item["file"]):
        for index, item in enumerate(record.get("accepted") or []):
            x, y, width, height = (float(value) for value in item["box"])
            if width < GROUPING_CONFIG["min_detection_size"] or height < GROUPING_CONFIG["min_detection_size"]:
                continue
            face_ids.append(f"{record['file']}::{index}")
            embeddings.append(np.asarray(item["vector"], dtype=np.float32))
    started = time.perf_counter()
    result = group_embeddings_staged(
        face_ids,
        embeddings,
        threshold=GROUPING_CONFIG["threshold"],
        margin=GROUPING_CONFIG["margin"],
        core_min_size=GROUPING_CONFIG["core_min_size"],
        include_proposals=False,
        k_neighbors=GROUPING_CONFIG["k_neighbors"],
        weak_threshold=GROUPING_CONFIG["weak_threshold"],
        attach_tolerance=GROUPING_CONFIG["attach_tolerance"],
    )
    result["grouping_seconds_wall"] = round(time.perf_counter() - started, 4)
    return result, face_ids, embeddings


def _evaluate_subset(name, rows, manifest, outcome_prefix=None, out_dir=None):
    ground_truth = {item["file"]: item for item in manifest["files"]}
    eval_rows = DFB.evaluator_rows(rows)
    report, outcomes = EVALUATOR.evaluate(eval_rows, manifest, ground_truth)
    report["offline_reproduction"] = True
    report["note"] = (
        "Offline reproduction of the improved production configuration; cluster IDs "
        "are local to the combined grouping snapshot (original + extension)."
    )
    if out_dir is not None and outcome_prefix:
        out_path = out_dir / f"{outcome_prefix}_outcomes.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if outcomes:
            with out_path.open("w", newline="", encoding="utf-8") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=list(outcomes[0].keys()), lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(outcomes)
    return report, outcomes


def _submanifest(manifest, files, benchmark_name):
    selected = [item for item in manifest["files"] if item["file"] in files]
    subjects = {item.get("subject") for item in selected}
    result = dict(manifest)
    result["benchmark"] = benchmark_name
    result["files"] = selected
    selection = dict(manifest.get("selection") or {})
    selection["identity_count"] = len(subjects)
    selection["image_count"] = len(selected)
    result["selection"] = selection
    return result, {item["file"] for item in selected}


def _incremental_holdout(combined_records, combined_rows, original_files, extension_files,
                         original_manifest, extension_manifest):
    from face_core.face_grouping import assign_new_faces_incremental

    rows_by_file = collections.defaultdict(list)
    for row in combined_rows:
        rows_by_file[row["file"]].append({
            "detection_id": row["detection_id"],
            "cluster_id": row["cluster_id"],
            "bbox": (row["x"], row["y"], row["width"], row["height"]),
        })
    gt = {}
    for manifest in (original_manifest, extension_manifest):
        for item in manifest["files"]:
            gt[item["file"]] = item
    vector_by_face = {}
    for record in combined_records:
        for index, item in enumerate(record.get("accepted") or []):
            face_id = f"{record['file']}::{index}"
            vector_by_face[face_id] = item["vector"]

    labelled = {}
    for filename, item in gt.items():
        drs = rows_by_file.get(filename, [])
        if not drs:
            continue
        expected = (
            item["expected_face_x"], item["expected_face_y"],
            item["expected_face_width"], item["expected_face_height"],
        )
        chosen = max(drs, key=lambda row: EVALUATOR.bbox_iou(row["bbox"], expected))
        labelled[chosen["detection_id"]] = {
            "subject": item["subject"],
            "cluster_id": chosen["cluster_id"],
            "file": filename,
        }

    cluster_members = collections.defaultdict(list)
    for row in combined_rows:
        cluster_members[row["cluster_id"]].append(row["detection_id"])
    cluster_subjects = collections.defaultdict(list)
    for face_id, info in labelled.items():
        cid = info["cluster_id"]
        if cid > 0:
            cluster_subjects[cid].append(info["subject"])
    cluster_info = {}
    for cid, subjects in cluster_subjects.items():
        counts = collections.Counter(subjects)
        majority, count = counts.most_common(1)[0]
        cluster_info[cid] = {
            "majority_subject": majority,
            "pure": len(counts) == 1,
            "labelled": len(subjects),
        }

    rng = random.Random(42)
    holdout_ids = set()
    for cid in sorted(cluster_info):
        info = cluster_info[cid]
        if info["labelled"] < 3:
            continue
        labelled_ids = sorted(
            face_id for face_id, item in labelled.items()
            if item["cluster_id"] == cid
        )
        count = len(labelled_ids)
        # Hold out ~15% (at least 1, keeping at least 2 faces in the cluster).
        hold_count = max(1, int(round(count * 0.15)))
        hold_count = min(hold_count, max(0, count - 2))
        if hold_count:
            holdout_ids.update(rng.sample(labelled_ids, hold_count))

    existing_clusters = {}
    for cid, members in cluster_members.items():
        if cid <= 0 or cid not in cluster_info:
            continue
        kept = [
            vector_by_face[face_id]
            for face_id in members
            if face_id in vector_by_face and face_id not in holdout_ids
        ]
        if kept:
            existing_clusters[cid] = kept

    new_ids = sorted(holdout_ids)
    new_vectors = [vector_by_face[face_id] for face_id in new_ids]
    ungrouped_rows = [
        row for row in combined_rows
        if row["cluster_id"] <= 0 and row["detection_id"] in labelled
    ]
    ungrouped_ids = [row["detection_id"] for row in ungrouped_rows]
    ungrouped_vectors = [vector_by_face[face_id] for face_id in ungrouped_ids]

    started = time.perf_counter()
    result = assign_new_faces_incremental(
        existing_clusters,
        new_ids,
        new_vectors,
        ungrouped_face_ids=ungrouped_ids,
        ungrouped_embeddings=ungrouped_vectors,
        threshold=GROUPING_CONFIG["threshold"],
        weak_threshold=GROUPING_CONFIG["weak_threshold"],
        margin=GROUPING_CONFIG["margin"],
        min_votes=2,
        k_neighbors=GROUPING_CONFIG["k_neighbors"],
        core_min_size=GROUPING_CONFIG["core_min_size"],
    )
    seconds = time.perf_counter() - started

    assignments = result.get("existing_assignments") or {}
    new_groups = result.get("new_groups") or []
    group_for_face = {}
    for group in new_groups:
        for face_id in group.get("face_ids") or []:
            group_for_face[str(face_id)] = group

    attached_correct = 0
    attached_wrong = 0
    attached_mixed_cluster = 0
    attached_details = []
    for face_id, cid in assignments.items():
        info = labelled.get(face_id)
        if info is None:
            continue
        cluster = cluster_info.get(cid, {})
        matches_subject = info["subject"] == cluster.get("majority_subject")
        if matches_subject:
            attached_correct += 1
            if not cluster.get("pure"):
                attached_mixed_cluster += 1
        else:
            attached_wrong += 1
            attached_details.append({
                "file": info["file"],
                "true_subject": info["subject"],
                "cluster_id": cid,
                "cluster_subject": cluster.get("majority_subject"),
                "cluster_pure": bool(cluster.get("pure")),
            })

    new_group_correct = 0
    new_group_wrong = 0
    for face_id in new_ids:
        group = group_for_face.get(face_id)
        if group is None:
            continue
        info = labelled.get(face_id)
        if info is None:
            continue
        members = [str(member) for member in group.get("face_ids") or []]
        labelled_subjects = {
            labelled[member]["subject"] for member in members if member in labelled
        }
        correct = len(labelled_subjects) == 1 and info["subject"] in labelled_subjects
        if correct:
            new_group_correct += 1
        else:
            new_group_wrong += 1

    unmatched = set(str(face_id) for face_id in (result.get("unmatched_new") or []))
    held_out = len(new_ids)
    assigned_total = attached_correct + attached_wrong + new_group_correct + new_group_wrong
    wrong_total = attached_wrong + new_group_wrong
    correct_total = attached_correct + new_group_correct
    return {
        "benchmark": "incremental holdout simulation (15% held out from clusters with >=3 labelled faces)",
        "config": {
            "threshold": GROUPING_CONFIG["threshold"],
            "weak_threshold": GROUPING_CONFIG["weak_threshold"],
            "margin": GROUPING_CONFIG["margin"],
            "attach_tolerance": GROUPING_CONFIG["attach_tolerance"],
            "min_votes": 2,
            "core_min_size": GROUPING_CONFIG["core_min_size"],
            "k_neighbors": GROUPING_CONFIG["k_neighbors"],
            "seed": 42,
            "holdout_fraction": 0.15,
        },
        "existing_clusters": len(existing_clusters),
        "existing_ungrouped_labelled_candidates": len(ungrouped_ids),
        "held_out_faces": held_out,
        "attached_to_existing": len(assignments),
        "attached_correct": attached_correct,
        "attached_to_existing_mixed_cluster": attached_mixed_cluster,
        "attached_wrong": attached_wrong,
        "new_group_faces": new_group_correct + new_group_wrong,
        "new_group_correct": new_group_correct,
        "new_group_wrong": new_group_wrong,
        "unmatched_new": len(unmatched),
        "assigned_held_out": assigned_total,
        "correct_assignments": correct_total,
        "wrong_assignments": wrong_total,
        "assignment_precision": round(correct_total / assigned_total, 6) if assigned_total else None,
        "assignment_coverage": round(assigned_total / held_out, 6) if held_out else None,
        "new_groups_created": len(new_groups),
        "ungrouped_candidates_used_in_new_groups": sum(
            1 for group in new_groups for face_id in group.get("face_ids") or []
            if str(face_id) in set(ungrouped_ids)
        ),
        "seconds": round(seconds, 4),
        "note": (
            "Existing mixed clusters are preserved (never split or renamed); "
            "attached_to_existing_mixed_cluster counts correct-subject attachments "
            "into such pre-existing clusters."
        ),
        "diagnostics": result.get("diagnostics"),
        "attached_wrong_details": attached_details[:20],
    }


def _parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images-original", type=Path, default=DEFAULT_ORIGINAL_IMAGES)
    parser.add_argument("--images-extension", type=Path, default=DEFAULT_EXTENSION_IMAGES)
    parser.add_argument("--manifest-original", type=Path, default=DATA_DIR / "manifest.json")
    parser.add_argument("--manifest-extension", type=Path, default=DATA_DIR / "extension" / "manifest.json")
    parser.add_argument("--manifest-wider", type=Path, default=DATA_DIR / "extension" / "wider_manifest.json")
    parser.add_argument("--backend-lib", type=Path, default=LIB_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--cache-out", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--cache-in", type=Path)
    parser.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    parser.add_argument("--worker-threads", type=int, default=2)
    parser.add_argument("--data-dir", type=Path, help="RECOGNIZE_SMART_FACE_DATA_DIR for detection workers")
    parser.add_argument("--skip-threshold-check", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    original_manifest = _read_json(args.manifest_original)
    extension_manifest = _read_json(args.manifest_extension)
    wider_manifest = _read_json(args.manifest_wider)
    original_files = [item["file"] for item in original_manifest["files"]]
    extension_files = [item["file"] for item in extension_manifest["files"]]
    wider_files = [item["file"] for item in wider_manifest["files"]]
    original_set = set(original_files)
    extension_set = set(extension_files)
    wider_set = set(wider_files)
    overlap = (original_set & extension_set) | (original_set & wider_set) | (extension_set & wider_set)
    if overlap:
        raise ValueError(f"file name collisions between benchmark sets: {sorted(overlap)[:5]}")

    if args.data_dir:
        os.environ["RECOGNIZE_SMART_FACE_DATA_DIR"] = str(args.data_dir)
    else:
        tmp_data_dir = Path(tempfile.mkdtemp(prefix="sf_improvements_bench_"))
        os.environ["RECOGNIZE_SMART_FACE_DATA_DIR"] = str(tmp_data_dir)
    DFB._set_thread_env()

    smart_face = DFB._import_smart_face(args.backend_lib)
    scrfd_status = {}
    try:
        from face_core.scrfd_detector import get_scrfd_detector
        scrfd_status = get_scrfd_detector().status()
    except Exception as exc:  # pragma: no cover - report only
        scrfd_status = {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    try:
        package_version = importlib.metadata.version("smart-face-recognition")
    except Exception:  # pragma: no cover
        package_version = None
    config = {
        "model": getattr(smart_face, "DEFAULT_MODEL", None),
        "profile": smart_face.PACKAGE_PROFILE,
        "detector_backend": smart_face.PACKAGE_DETECTOR_BACKEND,
        "fallback_detector_backend": getattr(smart_face, "PACKAGE_FALLBACK_DETECTOR_BACKEND", None),
        "scrfd_status": scrfd_status,
        "min_confidence": smart_face.MIN_SCORE,
        "secondary_mode": smart_face.PACKAGE_SECONDARY_MODE,
        "tiling": smart_face.PACKAGE_TILING,
        "package_version": package_version,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "workers": args.workers,
        "worker_threads": args.worker_threads,
        "match_iou": DFB.MATCH_IOU,
    }

    cache_payload = None
    used_detection_cache = bool(args.cache_in and args.cache_in.is_file())
    if used_detection_cache:
        with args.cache_in.open("rb") as handle:
            cache_payload = pickle.load(handle)
        print(f"[cache] loaded {args.cache_in}", file=sys.stderr, flush=True)
        original_results = cache_payload["original_results"]
        extension_results = cache_payload["extension_results"]
        wider_results = cache_payload["wider_results"]
        timings = cache_payload.get("timings") or {}
        # Keep the current worker configuration in the report.
        for key in ("original", "extension", "wider"):
            if key in timings:
                timings[key]["workers"] = args.workers
                timings[key]["worker_threads"] = args.worker_threads
    else:
        original_results, original_timing = _run_detection_set(
            "original", args.images_original, original_files,
            args.backend_lib, args.workers, args.worker_threads,
        )
        extension_results, extension_timing = _run_detection_set(
            "extension", args.images_extension, extension_files,
            args.backend_lib, args.workers, args.worker_threads,
        )
        wider_results, wider_timing = _run_detection_set(
            "wider", args.images_extension, wider_files,
            args.backend_lib, args.workers, args.worker_threads,
        )
        timings = {
            "original": original_timing,
            "extension": extension_timing,
            "wider": wider_timing,
        }
        cache_payload = {
            "config": config,
            "original_results": original_results,
            "extension_results": extension_results,
            "wider_results": wider_results,
            "timings": timings,
        }
        args.cache_out.parent.mkdir(parents=True, exist_ok=True)
        with args.cache_out.open("wb") as handle:
            pickle.dump(cache_payload, handle)
        print(f"[cache] wrote {args.cache_out}", file=sys.stderr, flush=True)

    # --- Detection evaluation -------------------------------------------------
    original_detection = DFB.evaluate_results(original_results, original_manifest)
    extension_detection = DFB.evaluate_results(extension_results, extension_manifest)

    extension_subdetection = {}
    for dataset_name in sorted({item.get("dataset") for item in extension_manifest["files"]}):
        subset_files = {
            item["file"] for item in extension_manifest["files"]
            if item.get("dataset") == dataset_name
        }
        sub_manifest, _ = _submanifest(
            extension_manifest,
            subset_files,
            f"{extension_manifest['benchmark']}-{dataset_name}",
        )
        subset_records = [record for record in extension_results if record["file"] in subset_files]
        extension_subdetection[dataset_name] = DFB.evaluate_results(subset_records, sub_manifest)

    _write_snapshot(
        out_dir / "wider_snapshot.csv",
        [
            {
                "file": record["file"],
                "cluster_id": -1,
                "detection_id": f"{record['file']}::{index}",
                "x": float(item["box"][0]),
                "y": float(item["box"][1]),
                "width": float(item["box"][2]),
                "height": float(item["box"][3]),
            }
            for record in sorted(wider_results, key=lambda item: item["file"])
            for index, item in enumerate(record.get("accepted") or [])
        ],
    )
    wider_rows_by_file = WIDER_EVAL.load_snapshot(out_dir / "wider_snapshot.csv")
    wider_report = WIDER_EVAL.evaluate(wider_rows_by_file, wider_manifest)
    _write_json(out_dir / "wider.json", wider_report)

    detection_filter_report = {
        "benchmark": "nextcloud-face-grouping-2026 improvements (smart-face-recognition 1.8.0, core/minFaces kNN + bounded refinement)",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": config,
        "detection": original_detection,
        "timing": timings.get("original"),
        "grouping": None,
        "threshold_check": None,
    }
    _write_json(out_dir / "detection_filter_benchmark.json", detection_filter_report)

    _write_json(
        out_dir / "extension_detection.json",
        {
            "benchmark": "nextcloud-face-grouping-2026 extension detection",
            "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "config": config,
            "timing": timings.get("extension"),
            "combined": extension_detection,
            "by_dataset": extension_subdetection,
            "wider": {
                "timing": timings.get("wider"),
                "result": wider_report,
            },
        },
    )

    # --- Grouping on original + extension detections -------------------------
    combined_records = list(original_results) + list(extension_results)
    combined_records.sort(key=lambda item: item["file"])
    print(
        f"[group] grouping {sum(len(item.get('accepted') or []) for item in combined_records)} "
        f"detections across {len(combined_records)} images",
        file=sys.stderr,
        flush=True,
    )
    grouping_result, _face_ids, _embeddings = _group_combined(combined_records)
    groups = grouping_result.get("groups") or []
    combined_rows = DFB.build_snapshot_rows(
        combined_records, groups, min_cluster_size=GROUPING_CONFIG["min_cluster_size"],
    )
    _write_snapshot(out_dir / "snapshot_combined.csv", combined_rows)
    original_rows = [row for row in combined_rows if row["file"] in original_set]
    extension_rows = [row for row in combined_rows if row["file"] in extension_set]
    _write_snapshot(out_dir / "snapshot_original.csv", original_rows)
    _write_snapshot(out_dir / "snapshot_extension.csv", extension_rows)

    original_grouping, _ = _evaluate_subset(
        "original", original_rows, original_manifest, "original", out_dir,
    )
    extension_grouping, _ = _evaluate_subset(
        "extension", extension_rows, extension_manifest, "extension", out_dir,
    )

    extension_by_dataset = {}
    old_name_map = {
        "casia": "casia",
        "lfw": "lfw",
        "cfp": "cfp",
        "celeb_remaining": "celeb",
    }
    for dataset_name in sorted({item.get("dataset") for item in extension_manifest["files"]}):
        subset_files = {
            item["file"] for item in extension_manifest["files"]
            if item.get("dataset") == dataset_name
        }
        sub_manifest, _ = _submanifest(
            extension_manifest,
            subset_files,
            f"{extension_manifest['benchmark']}-{dataset_name}",
        )
        subset_rows = [row for row in extension_rows if row["file"] in subset_files]
        out_name = old_name_map.get(dataset_name, dataset_name)
        report, _ = _evaluate_subset(
            out_name, subset_rows, sub_manifest, f"extension_{out_name}", out_dir,
        )
        extension_by_dataset[out_name] = report
        _write_json(out_dir / f"{out_name}.json", report)

    # CelebA extended = original + celeb_remaining (matches previous PR25 file).
    celeb_manifest_path = DATA_DIR / "extension" / "celeb_combined_manifest.json"
    if celeb_manifest_path.is_file():
        celeb_manifest = _read_json(celeb_manifest_path)
        celeb_files = {item["file"] for item in celeb_manifest["files"]}
        celeb_rows = [row for row in combined_rows if row["file"] in celeb_files]
        celeb_report, _ = _evaluate_subset(
            "celeb_extended", celeb_rows, celeb_manifest, "extension_celeb_extended", out_dir,
        )
        extension_by_dataset["celeb_extended"] = celeb_report
        _write_json(out_dir / "celeb_extended.json", celeb_report)

    # Combined manifest for cross-dataset mixed-cluster check.
    combined_manifest = {
        "benchmark": "nextcloud-local-face-grouping-2026-combined-original-ext",
        "files": list(original_manifest["files"]) + list(extension_manifest["files"]),
        "selection": {
            "identity_count": len({
                item.get("subject")
                for item in list(original_manifest["files"]) + list(extension_manifest["files"])
            }),
            "image_count": len(original_manifest["files"]) + len(extension_manifest["files"]),
        },
    }
    combined_grouping, _ = _evaluate_subset(
        "combined", combined_rows, combined_manifest, "combined", out_dir,
    )

    _write_json(out_dir / "original_grouping.json", original_grouping)
    _write_json(out_dir / "extension_grouping.json", extension_grouping)
    _write_json(out_dir / "combined_grouping.json", combined_grouping)

    diagnostics = grouping_result.get("diagnostics") or {}
    stages = grouping_result.get("stages") or {}
    grouping_report = {
        "benchmark": "nextcloud-face-grouping-2026 improvements (SCRFD + Immich-inspired mutual kNN)",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": GROUPING_CONFIG,
        "combined_images": len(combined_records),
        "combined_detections_total": len(combined_rows),
        "eligible_detections": diagnostics.get("faces_valid"),
        "grouping_seconds": grouping_result.get("grouping_seconds_wall"),
        "package_total_seconds": diagnostics.get("total_seconds"),
        "diagnostics": diagnostics,
        "stages": {
            key: {k: v for k, v in value.items() if k not in ("groups", "proposals")}
            for key, value in stages.items()
        },
        "original": original_grouping,
        "extension": extension_grouping,
        "extension_by_dataset": extension_by_dataset,
        "combined": combined_grouping,
    }
    _write_json(out_dir / "grouping_summary.json", grouping_report)

    # Attach grouping info to detection_filter_benchmark.json (same shape as PR25).
    detection_filter_report["grouping"] = {
        "config": {
            "threshold": GROUPING_CONFIG["threshold"],
            "weak_threshold": GROUPING_CONFIG["weak_threshold"],
            "margin": GROUPING_CONFIG["margin"],
            "core_min_size": GROUPING_CONFIG["core_min_size"],
            "attach_tolerance": GROUPING_CONFIG["attach_tolerance"],
            "min_cluster_size": GROUPING_CONFIG["min_cluster_size"],
            "min_detection_size": GROUPING_CONFIG["min_detection_size"],
        },
        "eligible_detections": len([face_id for face_id in _face_ids]),
        "grouping_seconds": grouping_result.get("grouping_seconds_wall"),
        "result": original_grouping,
    }

    # --- Threshold check at 0.50 on original hard cases (optional) -----------
    if not args.skip_threshold_check:
        hard_cases = DFB.threshold_hard_cases(original_results, original_manifest)
        hard_paths = [args.images_original / name for name in hard_cases]
        print(
            f"[threshold] {len(hard_paths)} hard-case images at min_confidence=0.50",
            file=sys.stderr,
            flush=True,
        )
        low_results, low_wall = DFB._run_pool(
            str(args.backend_lib),
            hard_paths,
            min(args.workers, 4),
            threshold=0.5,
            threads=args.worker_threads,
        )
        hard_set = set(hard_cases)
        baseline_subset = DFB.summarize_subset(
            [record for record in original_results if record["file"] in hard_set],
            original_manifest,
        )
        low_subset = DFB.summarize_subset(low_results, original_manifest)
        baseline_by_file = {item["file"]: item for item in baseline_subset["files"]}
        low_by_file = {item["file"]: item for item in low_subset["files"]}
        changes = []
        for file_name in hard_cases:
            before = baseline_by_file.get(file_name, {})
            after = low_by_file.get(file_name, {})
            if (
                before.get("accepted") != after.get("accepted")
                or before.get("main_detected") != after.get("main_detected")
                or before.get("rejected_reasons") != after.get("rejected_reasons")
            ):
                changes.append({
                    "file": file_name,
                    "before": before,
                    "after": after,
                })
        detection_filter_report["threshold_check"] = {
            "note": "SCRFD threshold check at min_confidence 0.50 vs 0.60 on hard cases",
            "images_checked": len(hard_paths),
            "thresholds": [0.6, 0.5],
            "at_060": {k: v for k, v in baseline_subset.items() if k != "files"},
            "at_050": {k: v for k, v in low_subset.items() if k != "files"},
            "at_050_wall_seconds": low_wall,
            "changes": changes,
        }
        _write_json(out_dir / "threshold_check.json", detection_filter_report["threshold_check"])

    _write_json(out_dir / "detection_filter_benchmark.json", detection_filter_report)

    # --- Incremental holdout simulation --------------------------------------
    print("[incremental] holdout simulation", file=sys.stderr, flush=True)
    incremental_report = _incremental_holdout(
        combined_records,
        combined_rows,
        original_set,
        extension_set,
        original_manifest,
        extension_manifest,
    )
    _write_json(out_dir / "incremental_holdout.json", incremental_report)

    run_summary = {
        "benchmark": "nextcloud_face_benchmark_2026 improvements re-run",
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "detection_cache_used": used_detection_cache,
        "config": config,
        "timing": timings,
        "inputs": {
            "original_images": len(original_files),
            "extension_images": len(extension_files),
            "wider_images": len(wider_files),
        },
        "detection": {
            "original_main_faces_detected": original_detection.get("main_faces_detected"),
            "original_accepted_detections": original_detection.get("accepted_detections"),
            "original_extra_detections": original_detection.get("extra_detections"),
            "extension_main_faces_detected": extension_detection.get("main_faces_detected"),
            "extension_accepted_detections": extension_detection.get("accepted_detections"),
            "wider_precision": wider_report.get("precision_all_gt"),
            "wider_recall_eligible": wider_report.get("recall_eligible_gt"),
        },
        "grouping": {
            "combined_images": len(combined_records),
            "combined_detections_total": len(combined_rows),
            "eligible_detections": grouping_result.get("diagnostics", {}).get("faces_valid"),
            "grouping_seconds": grouping_result.get("grouping_seconds_wall"),
            "original_pairwise_f1": original_grouping.get("pairwise_f1"),
            "original_precision": original_grouping.get("pairwise_precision"),
            "original_recall": original_grouping.get("pairwise_recall"),
            "original_mixed_clusters": original_grouping.get("mixed_clusters"),
            "extension_pairwise_f1": extension_grouping.get("pairwise_f1"),
            "extension_precision": extension_grouping.get("pairwise_precision"),
            "extension_recall": extension_grouping.get("pairwise_recall"),
            "extension_mixed_clusters": extension_grouping.get("mixed_clusters"),
            "combined_mixed_clusters": combined_grouping.get("mixed_clusters"),
        },
        "incremental_holdout": {
            "held_out_faces": incremental_report["held_out_faces"],
            "attached_to_existing": incremental_report["attached_to_existing"],
            "attached_correct": incremental_report["attached_correct"],
            "attached_wrong": incremental_report["attached_wrong"],
            "assignment_precision": incremental_report["assignment_precision"],
            "assignment_coverage": incremental_report["assignment_coverage"],
            "seconds": incremental_report["seconds"],
        },
    }
    _write_json(out_dir / "run_summary.json", run_summary)
    print(json.dumps(run_summary, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
