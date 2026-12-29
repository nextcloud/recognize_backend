#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate the production SCRFD face detector on WIDER FACE validation.

Implements the official WIDER FACE validation protocol (global min-max score
normalisation, per-image greedy matching with IoU 0.5 and pixel-inclusive box
overlap, ignore handling from the official ``wider_{easy,medium,hard}_val.mat``
files, 1000-threshold PR grid and VOC-style AP).

The production detector is loaded through ``classifiers.face.build_pipeline``.
For the full recall/precision curve the SCRFD candidate score cutoff is
temporarily relaxed (default 0.02); detector weights, preprocessing, NMS and
``det_size`` are unchanged.  A second AP is reported after removing boxes
below the production score cutoff (0.5) to show production behaviour.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.cache import DetectionCache, canonical_json_sha256, sha256_file  # noqa: E402
from evaluation.datasets.wider import discover_wider_layout  # noqa: E402
from evaluation.metrics.detection import (  # noqa: E402
    detection_scenario_diagnostics,
    evaluate_detection,
    load_wider_mat_ground_truth,
    parse_wider_annotations,
)
from evaluation.pipeline import load_production_pipeline  # noqa: E402
from evaluation.provenance import collect_provenance  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    markdown_table,
    plot_detection,
    plot_scenario_diagnostics,
    write_csv,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--wider-root", required=True)
    parser.add_argument("--annotations", default=None)
    parser.add_argument("--ground-truth-dir", default=None)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default="wider_face_val")
    parser.add_argument("--storage-root", default=None)
    parser.add_argument("--model-pack", default=None)
    parser.add_argument("--det-size", type=int, default=None)
    parser.add_argument("--decode-size", type=int, default=None)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument("--cache", default=None, help="External JSON detection cache path")
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.02,
        help="SCRFD candidate score cutoff for the WIDER PR curve (production default is 0.5).",
    )
    parser.add_argument(
        "--production-threshold",
        type=float,
        default=0.5,
        help="Production app score cutoff used for the secondary AP and scenario diagnostics.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Smoke-test aid: evaluate only the first N images.")
    parser.add_argument("--skip-diagnostics", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-manifest", action="store_true")
    parser.add_argument("--cache-flush-every", type=int, default=400)
    return parser.parse_args(argv)


def _parse_gt_file_annotation(image_path: Path, annotation_file: Path) -> dict[str, Any]:
    return {"image": str(image_path), "sha256": sha256_file(image_path), "size": int(image_path.stat().st_size)}


def _detection_cache_signature(pipeline_signature: str, score_threshold: float, annotations_sha: str, mats_sha: str) -> str:
    return canonical_json_sha256(
        {
            "schema": 1,
            "pipeline_signature": pipeline_signature,
            "score_threshold": float(score_threshold),
            "annotations_sha256": annotations_sha,
            "ground_truth_mats_sha256": mats_sha,
        }
    )


def _filter_predictions(
    predictions: dict[str, list[list[float]]],
    threshold: float,
) -> dict[str, list[list[float]]]:
    filtered: dict[str, list[list[float]]] = {}
    for key, boxes in predictions.items():
        if not boxes:
            continue
        selected = [box for box in boxes if float(box[4]) >= threshold]
        if selected:
            filtered[key] = selected
    return filtered


def _write_report(
    path: Path,
    *,
    run_name: str,
    summary: dict[str, Any],
) -> None:
    lines = [f"# Face detection evaluation: `{run_name}`", ""]
    lines.append(f"- Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"- WIDER FACE candidate score cutoff: {summary['parameters']['score_threshold']}")
    lines.append(f"- Production score cutoff: {summary['parameters']['production_threshold']}")
    lines.append(f"- Official protocol: {summary['protocol']}")
    lines.append("")
    lines.append("## Official WIDER FACE validation AP")
    lines.append("")
    rows = []
    for setting in ("easy", "medium", "hard"):
        block = summary["settings"][setting]
        rows.append(
            [
                setting,
                block["ap"],
                block["ap_production_filtered"],
                block["total_ground_truth_faces"],
                block["predictions_total"],
                block["predictions_ignored"],
                block["predictions_evaluated"],
                block["images"],
                block["images_skipped_no_gt_boxes"],
            ]
        )
    lines.append(
        markdown_table(
            [
                "Setting",
                "AP (full score range)",
                "AP (>= production threshold)",
                "GT faces",
                "Predictions",
                "Ignored predictions",
                "Evaluated predictions",
                "Images",
                "Images without GT boxes",
            ],
            rows,
        )
    )
    lines.append("")
    counts = summary["detection_counts"]
    lines.append("## Detection processing")
    lines.append("")
    lines.append(
        markdown_table(
            ["Field", "Value"],
            [
                ["Images requested", counts.get("images_requested")],
                ["Images detected", counts.get("images_detected")],
                ["Detection errors", counts.get("detection_errors")],
                ["Unreadable images", counts.get("unreadable")],
                ["Missing images", counts.get("missing_images")],
                ["Total boxes returned", counts.get("total_boxes")],
                ["Boxes >= production threshold", counts.get("boxes_at_production_threshold")],
                ["Cache hits", counts.get("images_loaded_from_cache")],
                ["Detection seconds", counts.get("elapsed_seconds")],
                ["Seconds per image", counts.get("seconds_per_image")],
            ],
        )
    )
    lines.append("")
    diagnostics = summary.get("scenario_diagnostics")
    if diagnostics:
        lines.append("## WIDER FACE scenario diagnostics (production score threshold)")
        lines.append("")
        lines.append(f"- Overall diagnostic recall: {diagnostics.get('recall'):.4f}")
        lines.append(
            f"- Valid GT faces: {diagnostics.get('valid_ground_truth_faces')}, "
            f"matched: {diagnostics.get('matched_ground_truth_faces')}"
        )
        lines.append(
            f"- Predictions at threshold: {diagnostics.get('predictions_at_threshold')}, "
            f"diagnostic precision: {diagnostics.get('precision')}"
        )
        lines.append("")
        flat_rows = []
        for category, buckets in diagnostics.get("scenarios", {}).items():
            for bucket, values in buckets.items():
                flat_rows.append(
                    [
                        category,
                        bucket,
                        values.get("ground_truth_faces"),
                        values.get("matched_faces"),
                        values.get("recall"),
                    ]
                )
        lines.append(
            markdown_table(["Category", "Bucket", "GT faces", "Matched", "Recall"], flat_rows)
        )
        lines.append("")
        lines.append(f"- Note: {diagnostics.get('note', '')}")
        lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name in summary.get("artifacts", []):
        lines.append(f"- `{name}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_name = args.run_name
    run_dir = Path(args.output_dir).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    layout = discover_wider_layout(
        args.wider_root,
        annotations_path=args.annotations,
        ground_truth_dir=args.ground_truth_dir,
    )
    if layout.ground_truth_dir is None:
        raise SystemExit(
            "Official WIDER FACE ground truth .mat files (wider_easy_val.mat, ...) "
            "are required. Pass --ground-truth-dir or place them under "
            "eval_tools/eval_tools/ground_truth/ in the WIDER root."
        )
    print(f"[detect] WIDER layout: {layout.summary()}", flush=True)
    annotations = parse_wider_annotations(layout.annotations_path)
    ground_truth_by_setting = {
        setting: load_wider_mat_ground_truth(layout.ground_truth_dir, setting)
        for setting in ("easy", "medium", "hard")
    }
    all_keys = sorted(set().union(*(set(gt) for gt in ground_truth_by_setting.values())))
    missing_annotation_keys = sorted(key for key in all_keys if key not in annotations)
    if len(all_keys) == 0:
        raise SystemExit("No WIDER ground truth images loaded.")
    if missing_annotation_keys:
        print(
            f"[detect] warning: {len(missing_annotation_keys)} images lack text annotations "
            f"(e.g. {missing_annotation_keys[:3]})",
            flush=True,
        )
    keys = all_keys[: args.limit] if args.limit and args.limit > 0 else all_keys
    print(
        f"[detect] official GT keys={len(all_keys)}, evaluating={len(keys)}"
        + (" (LIMITED SMOKE SUBSET, not official AP)" if len(keys) != len(all_keys) else ""),
        flush=True,
    )

    pipeline = load_production_pipeline(
        storage_root=args.storage_root,
        model_pack=args.model_pack,
        det_size=args.det_size,
        decode_size=args.decode_size,
        force_cpu=args.force_cpu,
    )
    pipeline_metadata = pipeline.metadata()
    pipeline_signature = pipeline.cache_signature()
    annotations_sha = sha256_file(layout.annotations_path)
    mats_sha = canonical_json_sha256(
        {
            setting: sha256_file(layout.ground_truth_dir / f"wider_{setting}_val.mat")
            for setting in ("easy", "medium", "hard")
        }
    )
    cache = None
    if args.cache:
        cache_signature = _detection_cache_signature(
            pipeline_signature, args.score_threshold, annotations_sha, mats_sha
        )
        cache = DetectionCache(args.cache, cache_signature)
        print(f"[detect] detection cache {cache.path}: {cache.status}", flush=True)

    started_wall = time.monotonic()
    predictions: dict[str, list[list[float]]] = {}
    counts: dict[str, Any] = {
        "images_requested": len(keys),
        "images_detected": 0,
        "images_loaded_from_cache": 0,
        "detection_errors": 0,
        "unreadable": 0,
        "missing_images": 0,
        "total_boxes": 0,
        "boxes_at_production_threshold": 0,
        "images_with_detections": 0,
        "max_boxes_in_image": 0,
    }
    elapsed_sum = 0.0
    dirty = 0
    for index, key in enumerate(keys, start=1):
        image_path = layout.images_root / key
        if not image_path.is_file():
            counts["missing_images"] += 1
            predictions[key] = []
            continue
        image_digest = sha256_file(image_path)
        cached = cache.get(image_digest) if cache is not None else None
        if cached is not None:
            entry = cached
            counts["images_loaded_from_cache"] += 1
        else:
            result = pipeline.detect_path(str(image_path), score_threshold=args.score_threshold)
            entry = {
                "status": result["status"],
                "boxes": result["boxes"],
                "image_width": result.get("image_width"),
                "image_height": result.get("image_height"),
                "error": result.get("error"),
            }
            elapsed_sum += float(result.get("elapsed_seconds", 0.0))
            if cache is not None:
                cache.put(image_digest, entry)
                dirty += 1
                if args.cache_flush_every > 0 and dirty >= args.cache_flush_every:
                    cache.flush()
                    dirty = 0
        status = entry.get("status")
        boxes = entry.get("boxes") or []
        if status == "ok":
            counts["images_detected"] += 1
            predictions[key] = boxes
            counts["total_boxes"] += len(boxes)
            counts["boxes_at_production_threshold"] += sum(
                1 for box in boxes if float(box[4]) >= args.production_threshold
            )
            if boxes:
                counts["images_with_detections"] += 1
                counts["max_boxes_in_image"] = max(counts["max_boxes_in_image"], len(boxes))
        elif status == "unreadable":
            counts["unreadable"] += 1
            predictions[key] = []
        else:
            counts["detection_errors"] += 1
            predictions[key] = []
        if index == 1 or index % 100 == 0 or index == len(keys):
            elapsed = time.monotonic() - started_wall
            rate = index / elapsed if elapsed > 0 else 0.0
            remaining = (len(keys) - index) / rate if rate > 0 else 0.0
            print(
                f"[detect] {index}/{len(keys)} images, {counts['total_boxes']} boxes, "
                f"{counts['images_loaded_from_cache']} cached, {rate:.2f} img/s, ETA {remaining:.0f}s",
                flush=True,
            )
    if cache is not None and dirty:
        cache.flush()
    counts["elapsed_seconds"] = round(time.monotonic() - started_wall, 3)
    counts["seconds_per_image"] = (
        counts["elapsed_seconds"] / counts["images_requested"] if counts["images_requested"] else None
    )
    counts["detector_elapsed_seconds"] = round(elapsed_sum, 3)
    counts["embedding_cache_status"] = cache.status if cache is not None else "disabled"

    # Subset ground truth dicts for --limit runs while preserving all official
    # behavior over the selected images.
    key_set = set(keys)
    gt_subset = {
        setting: {key: value for key, value in ground_truth.items() if key in key_set}
        for setting, ground_truth in ground_truth_by_setting.items()
    }
    production_predictions = _filter_predictions(predictions, args.production_threshold)

    settings_summary: dict[str, Any] = {}
    curve_rows: list[dict[str, Any]] = []
    production_curve_rows: list[dict[str, Any]] = []
    for setting in ("easy", "medium", "hard"):
        full_result = evaluate_detection(
            gt_subset[setting],
            predictions,
            include_full_curve=False,
        )
        production_result = evaluate_detection(
            gt_subset[setting],
            production_predictions,
            include_full_curve=False,
        )
        block = {
            "ap": full_result["ap"],
            "ap_production_filtered": production_result["ap"],
            "total_ground_truth_faces": full_result["total_ground_truth_faces"],
            "predictions_total": full_result["predictions_total"],
            "predictions_ignored": full_result["predictions_ignored"],
            "predictions_evaluated": full_result["predictions_evaluated"],
            "images": full_result["images"],
            "images_with_predictions": full_result["images_with_predictions"],
            "images_skipped_no_gt_boxes": full_result["images_skipped_no_gt_boxes"],
            "score_normalisation": full_result["score_normalisation"],
            "precision": full_result["precision"],
            "recall": full_result["recall"],
            "thresholds": full_result["thresholds"],
            "production_filtered": {
                "ap": production_result["ap"],
                "predictions_total": production_result["predictions_total"],
                "predictions_ignored": production_result["predictions_ignored"],
                "predictions_evaluated": production_result["predictions_evaluated"],
                "score_normalisation": production_result["score_normalisation"],
                "precision": production_result["precision"],
                "recall": production_result["recall"],
            },
        }
        settings_summary[setting] = block
        for threshold, precision, recall in zip(
            full_result["thresholds"], full_result["precision"], full_result["recall"]
        ):
            curve_rows.append(
                {
                    "setting": setting,
                    "curve": "full_score_range",
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                }
            )
        for threshold, precision, recall in zip(
            production_result["thresholds"],
            production_result["precision"],
            production_result["recall"],
        ):
            production_curve_rows.append(
                {
                    "setting": setting,
                    "curve": "production_threshold_filtered",
                    "threshold": threshold,
                    "precision": precision,
                    "recall": recall,
                }
            )
        print(
            f"[detect] {setting}: AP={block['ap']:.4f} "
            f"(production-filtered AP={block['ap_production_filtered']:.4f})",
            flush=True,
        )

    scenario_diagnostics = None
    if not args.skip_diagnostics:
        subset_annotations = {key: annotations[key] for key in keys if key in annotations}
        scenario_diagnostics = detection_scenario_diagnostics(
            subset_annotations,
            predictions,
            score_threshold=args.production_threshold,
            iou_threshold=0.5,
        )
        print(
            f"[detect] scenario diagnostic recall: {scenario_diagnostics.get('recall')}",
            flush=True,
        )

    artifacts = ["summary.json", "provenance.json"]
    write_csv(run_dir / "wider_pr_curves.csv", curve_rows)
    write_csv(run_dir / "wider_pr_curves_production_filtered.csv", production_curve_rows)
    artifacts.extend(["wider_pr_curves.csv", "wider_pr_curves_production_filtered.csv"])

    if scenario_diagnostics:
        flat_rows = []
        for category, buckets in scenario_diagnostics["scenarios"].items():
            for bucket, values in buckets.items():
                flat_rows.append(
                    {
                        "category": category,
                        "bucket": bucket,
                        "ground_truth_faces": values["ground_truth_faces"],
                        "matched_faces": values["matched_faces"],
                        "recall": values["recall"],
                    }
                )
        write_csv(run_dir / "scenario_diagnostics.csv", flat_rows)
        artifacts.append("scenario_diagnostics.csv")

    if not args.skip_manifest:
        manifest_started = time.monotonic()
        image_records = []
        for key in keys:
            image_path = layout.images_root / key
            if not image_path.is_file():
                image_records.append({"key": key, "missing": True})
                continue
            image_records.append(
                {
                    "key": key,
                    "size": int(image_path.stat().st_size),
                    "sha256": sha256_file(image_path),
                }
            )
        manifest = {
            "schema_version": 1,
            "dataset": "wider-face-val",
            "images_root": str(layout.images_root.resolve()),
            "annotations": {
                "path": str(layout.annotations_path.resolve()),
                "size": int(layout.annotations_path.stat().st_size),
                "sha256": annotations_sha,
            },
            "ground_truth_mats": {
                setting: {
                    "path": str((layout.ground_truth_dir / f"wider_{setting}_val.mat").resolve()),
                    "sha256": sha256_file(layout.ground_truth_dir / f"wider_{setting}_val.mat"),
                }
                for setting in ("easy", "medium", "hard")
            },
            "limited_subset": len(keys) != len(all_keys),
            "limit": int(args.limit),
            "image_count": len(image_records),
            "content_sha256": canonical_json_sha256(
                [[record.get("key"), record.get("sha256"), record.get("missing", False)] for record in image_records]
            ),
            "images": image_records,
        }
        atomic_write_json(run_dir / "manifest.json", manifest)
        artifacts.append("manifest.json")
        print(
            f"[detect] manifest with {len(image_records)} image checksums written in "
            f"{time.monotonic() - manifest_started:.1f}s",
            flush=True,
        )

    summary: dict[str, Any] = {
        "run_name": run_name,
        "dataset": "WIDER FACE validation",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol": (
            "Official WIDER FACE validation protocol: global min-max score normalisation, "
            "IoU 0.5 with pixel-inclusive box overlap, official easy/medium/hard ignore "
            "indices, 1000-threshold PR grid (1 - t/1000), VOC-style AP."
        ),
        "parameters": {
            "wider_root": str(Path(args.wider_root).expanduser().resolve()),
            "score_threshold": float(args.score_threshold),
            "production_threshold": float(args.production_threshold),
            "iou_threshold": 0.5,
            "threshold_grid_size": 1000,
            "limited_subset": len(keys) != len(all_keys),
            "limit": int(args.limit),
            "score_threshold_note": (
                "The SCRFD candidate score cutoff was temporarily relaxed to score_threshold "
                "for the full PR curve; detector weights, preprocessing, NMS, det_size and "
                "image decoding are the production pipeline. ap_production_filtered removes "
                "predictions below production_threshold."
            ),
        },
        "wider_layout": layout.summary(),
        "detection_counts": counts,
        "settings": {
            setting: {
                key: value
                for key, value in block.items()
                if key not in ("precision", "recall", "thresholds", "production_filtered")
            }
            | {
                "production_filtered": {
                    key: value
                    for key, value in block["production_filtered"].items()
                    if key not in ("precision", "recall")
                }
            }
            for setting, block in settings_summary.items()
        },
        "scenario_diagnostics": {
            key: value
            for key, value in (scenario_diagnostics or {}).items()
            if key != "scenarios"
        }
        | ({"scenarios": scenario_diagnostics["scenarios"]} if scenario_diagnostics else {}),
        "cache": {
            "path": str(Path(args.cache).expanduser().resolve()) if args.cache else None,
            "status": cache.status if cache is not None else "disabled",
            "entries": len(cache.metadata.get("entries", {})) if cache is not None else 0,
        },
        "artifacts": artifacts,
    }
    provenance = collect_provenance(repo_root=_REPO_ROOT, pipeline_info=pipeline_metadata)
    atomic_write_json(run_dir / "provenance.json", provenance)

    if not args.skip_plots:
        try:
            plot_paths = plot_detection(
                settings_summary,
                run_dir / "detection",
                title=f"{run_name} (WIDER FACE val)",
            )
            if scenario_diagnostics:
                scenario_paths = plot_scenario_diagnostics(
                    scenario_diagnostics, run_dir / "detection"
                )
                plot_paths.extend(scenario_paths)
            for path in plot_paths:
                try:
                    artifacts.append(Path(path).resolve().relative_to(run_dir.resolve()).as_posix())
                except ValueError:
                    artifacts.append(Path(path).name)
        except Exception as exc:  # noqa: BLE001
            print(f"[detect] warning: could not write plots: {exc}", flush=True)

    atomic_write_json(run_dir / "summary.json", summary)
    _write_report(run_dir / "REPORT.md", run_name=run_name, summary=summary)
    summary["artifacts"].append("REPORT.md")
    atomic_write_json(run_dir / "summary.json", summary)
    print(f"[detect] results written to {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
