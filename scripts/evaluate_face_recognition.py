#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate face retrieval and verification with the production pipeline.

Examples (run from the repository root with the evaluation virtualenv)::

    # Matched SchBenedikt/face v1.2.0 LFW retrieval + all-pairs verification
    python scripts/evaluate_face_recognition.py \
        --protocol lfw-people --lfw-data-home /path/to/lfw-cache \
        --lfw-image-variant full_frame --max-images 300 --seed 2026 \
        --storage-root /path/to/persistent-storage \
        --output-dir evaluation/results

    # Official CFP-FP ten-fold sample (50 same + 50 different per fold)
    python scripts/evaluate_face_recognition.py \
        --protocol cfp-fp --cfp-root /path/to/cfp-dataset \
        --pairs-per-class 50 --seed 20261123 \
        --storage-root /path/to/persistent-storage \
        --output-dir evaluation/results

The script never downloads images into the repository and never writes
embeddings into the result directory unless an explicit external
``--embeddings-artifact`` path is supplied.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.cache import EmbeddingCache  # noqa: E402
from evaluation.datasets.cfp import load_cfp  # noqa: E402
from evaluation.datasets.labeled import load_labeled_directory  # noqa: E402
from evaluation.datasets.lfw import load_lfw_pairs, load_lfw_people  # noqa: E402
from evaluation.datasets.pairs import load_pair_list  # noqa: E402
from evaluation.metrics.retrieval import (  # noqa: E402
    evaluate_retrieval,
    pair_scores_from_vectors,
)
from evaluation.metrics.verification import (  # noqa: E402
    bootstrap_verification,
    evaluate_verification,
)
from evaluation.pipeline import extract_dataset_items, load_production_pipeline  # noqa: E402
from evaluation.provenance import build_dataset_manifest, collect_provenance  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    markdown_table,
    plot_verification,
    write_csv,
)

PROTOCOLS = ("lfw-people", "cfp-fp", "cfp-ff", "lfw-pairs", "pair-list", "labeled-dir")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", required=True, choices=PROTOCOLS)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default=None)

    # Dataset arguments
    parser.add_argument("--lfw-data-home", default=None, help="LFW sklearn cache root containing lfw_home/")
    parser.add_argument(
        "--lfw-image-variant",
        choices=("crop", "full_frame"),
        default="crop",
        help=(
            "LFW people input representation: 'crop' is the exact SchBenedikt/face v1.2.0 "
            "sklearn center-crop export; 'full_frame' uses the corresponding original "
            "250x250 frames (recommended for the production SCRFD detector)."
        ),
    )
    parser.add_argument("--cfp-root", default=None, help="CFP dataset root containing Protocol/ and Data/")
    parser.add_argument("--dataset-root", default=None, help="Labeled directory or generic pair-list root")
    parser.add_argument("--pairs-file", default=None, help="Pair list file (pair-list protocol)")
    parser.add_argument("--image-root", default=None, help="Optional image root for pair-list protocol")
    parser.add_argument("--dataset-name", default="pair-list")
    parser.add_argument("--dataset-description", default=None)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--min-faces-per-person", type=int, default=20)
    parser.add_argument("--pairs-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--limit-pairs",
        type=int,
        default=0,
        help="Smoke-test aid: keep at most this many pairs (balanced same/different).",
    )

    # Model / pipeline arguments
    parser.add_argument("--storage-root", default=None, help="Persistent storage root containing insightface/models")
    parser.add_argument("--model-pack", default=None)
    parser.add_argument("--det-size", type=int, default=None)
    parser.add_argument("--decode-size", type=int, default=None)
    parser.add_argument("--force-cpu", action="store_true")
    parser.add_argument(
        "--image-pad-pixels",
        type=int,
        default=0,
        help=(
            "Diagnostic-only: add a neutral gray border of N pixels around each decoded "
            "image before the production pipeline (e.g. 64 for tightly cropped CFP images). "
            "Default 0 is production-exact; padding is recorded in provenance/report."
        ),
    )
    parser.add_argument("--cache", default=None, help="External NPZ embedding cache path")
    parser.add_argument("--embeddings-artifact", default=None, help="External NPZ embeddings artifact path")

    # Metric / output options
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    parser.add_argument("--bootstrap-threshold", type=float, default=0.4)
    parser.add_argument("--max-error-examples", type=int, default=50)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-bootstrap", action="store_true")
    return parser.parse_args(argv)


def _resolved_seed(args: argparse.Namespace) -> int:
    if args.seed is not None:
        return int(args.seed)
    if args.protocol in ("lfw-people",):
        return 2026
    if args.protocol in ("cfp-fp", "cfp-ff"):
        return 20261123
    return 42


def _load_bundle(args: argparse.Namespace, seed: int):
    if args.protocol == "lfw-people":
        max_images = 300 if args.max_images is None else args.max_images
        return load_lfw_people(
            data_home=args.lfw_data_home,
            max_images=max_images,
            seed=seed,
            min_faces_per_person=args.min_faces_per_person,
            image_variant=args.lfw_image_variant,
        )
    if args.protocol in ("cfp-fp", "cfp-ff"):
        if not args.cfp_root:
            raise SystemExit("--cfp-root is required for CFP protocols")
        pairs_per_class = 50 if args.pairs_per_class is None else args.pairs_per_class
        return load_cfp(
            args.cfp_root,
            protocol="FP" if args.protocol == "cfp-fp" else "FF",
            pairs_per_class=pairs_per_class,
            seed=seed,
        )
    if args.protocol == "lfw-pairs":
        pairs_per_class = 200 if args.pairs_per_class is None else args.pairs_per_class
        return load_lfw_pairs(
            data_home=args.lfw_data_home,
            pairs_per_class=pairs_per_class,
            seed=seed,
        )
    if args.protocol == "pair-list":
        if not args.dataset_root or not args.pairs_file:
            raise SystemExit("--dataset-root and --pairs-file are required for pair-list protocol")
        return load_pair_list(
            args.dataset_root,
            args.pairs_file,
            image_root=args.image_root,
            name=args.dataset_name,
            description=args.dataset_description or "Generic pair-list verification dataset",
        )
    if args.protocol == "labeled-dir":
        if not args.dataset_root:
            raise SystemExit("--dataset-root is required for labeled-dir protocol")
        max_images = 2000 if args.max_images is None else args.max_images
        return load_labeled_directory(args.dataset_root, max_images=max_images, seed=seed)
    raise AssertionError(args.protocol)


def _limit_bundle_pairs(bundle, limit: int) -> None:
    if not limit or not bundle.pairs or len(bundle.pairs) <= limit:
        return
    same_target = limit // 2
    diff_target = limit - same_target
    selected_positions: list[int] = []
    same_seen = 0
    diff_seen = 0
    for index, pair in enumerate(bundle.pairs):
        if pair.label and same_seen < same_target:
            selected_positions.append(index)
            same_seen += 1
        elif not pair.label and diff_seen < diff_target:
            selected_positions.append(index)
            diff_seen += 1
    bundle.pairs = [bundle.pairs[index] for index in selected_positions]
    used_ids = {pair.left for pair in bundle.pairs} | {pair.right for pair in bundle.pairs}
    original_count = len(bundle.items)
    bundle.items = [item for item in bundle.items if item.id in used_ids]
    bundle.metadata["smoke_limit_pairs"] = int(limit)
    bundle.metadata["smoke_limit_selected_items"] = len(bundle.items)
    bundle.metadata["smoke_limit_original_items"] = original_count
    bundle.metadata["requested_pairs"] = len(bundle.pairs)


def _save_embeddings_artifact(
    path: str,
    vectors: np.ndarray,
    labels: list[str],
    ids: list[str],
    metadata: dict[str, Any],
) -> None:
    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            np.savez(
                handle,
                vectors=np.asarray(vectors, dtype=np.float32),
                labels=np.asarray(labels, dtype=str),
                ids=np.asarray(ids, dtype=str),
                metadata=np.asarray(json.dumps(metadata, sort_keys=True, ensure_ascii=False)),
            )
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _pair_csv_rows_for_pairs(
    bundle,
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    item_by_id = {item.id: item for item in bundle.items}
    rows: list[dict[str, Any]] = []
    for entry in entries:
        pair = entry["pair"]
        left_item = item_by_id[pair.left]
        right_item = item_by_id[pair.right]
        rows.append(
            {
                "pair_index": entry["pair_index"],
                "group": pair.group,
                "left_id": pair.left,
                "right_id": pair.right,
                "left_label": left_item.label,
                "right_label": right_item.label,
                "is_same": bool(pair.label),
                "score": entry["score"],
                "raw_cosine": entry["raw_cosine"],
            }
        )
    return rows


def _fetch_pair_scores(
    bundle,
    records: dict[str, dict[str, Any]],
) -> tuple[list[bool], list[float], list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    labels: list[bool] = []
    scores: list[float] = []
    scored_entries: list[dict[str, Any]] = []
    skipped_rows: list[dict[str, Any]] = []
    skip_reasons: dict[str, int] = {}
    for pair_index, pair in enumerate(bundle.pairs or []):
        left_record = records.get(pair.left)
        right_record = records.get(pair.right)
        reason = None
        if left_record is None or left_record.get("status") != "ok" or left_record.get("vector") is None:
            reason = f"left_{(left_record or {}).get('status', 'missing')}"
        elif right_record is None or right_record.get("status") != "ok" or right_record.get("vector") is None:
            reason = f"right_{(right_record or {}).get('status', 'missing')}"
        if reason is not None:
            skip_reasons[reason] = skip_reasons.get(reason, 0) + 1
            skipped_rows.append(
                {
                    "pair_index": pair_index,
                    "group": pair.group,
                    "left_id": pair.left,
                    "right_id": pair.right,
                    "is_same": bool(pair.label),
                    "reason": reason,
                }
            )
            continue
        raw_cosine = float(
            np.dot(
                np.asarray(left_record["vector"], dtype=np.float32),
                np.asarray(right_record["vector"], dtype=np.float32),
            )
        )
        score = float(np.clip(raw_cosine, 0.0, 1.0))
        labels.append(bool(pair.label))
        scores.append(score)
        scored_entries.append(
            {
                "pair_index": pair_index,
                "pair": pair,
                "is_same": bool(pair.label),
                "score": score,
                "raw_cosine": raw_cosine,
            }
        )
    skipped_summary = {
        "requested_pairs": len(bundle.pairs or []),
        "scored_pairs": len(labels),
        "skipped_pairs": len(skipped_rows),
        "skip_reasons": skip_reasons,
    }
    return labels, scores, scored_entries, skipped_rows, skipped_summary


def _fold_rows(
    bundle,
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Compute per-group verification summaries (CFP folds)."""
    grouped: dict[str, list[tuple[bool, float]]] = {}
    groups: list[str] = []
    for entry in entries:
        group = str(entry["pair"].group or "all")
        if group not in grouped:
            grouped[group] = []
            groups.append(group)
        grouped[group].append((bool(entry["is_same"]), float(entry["score"])))
    rows: list[dict[str, Any]] = []
    for group in groups:
        values = grouped[group]
        labels = [item[0] for item in values]
        scores = [item[1] for item in values]
        metrics = evaluate_verification(labels, scores, include_curves=False)
        row: dict[str, Any] = {
            "group": group,
            "pairs": len(values),
            "same_pairs": int(sum(labels)),
            "different_pairs": int(len(labels) - sum(labels)),
            "auc": metrics.get("auc"),
            "average_precision": metrics.get("average_precision"),
            "eer": metrics.get("eer"),
            "eer_threshold": metrics.get("eer_threshold"),
        }
        for sweep_row in metrics.get("threshold_sweep", []):
            threshold = float(sweep_row["cosine_threshold"])
            if threshold in (0.3, 0.4, 0.5):
                tag = f"{threshold:.1f}"
                row[f"accepted_same_at_{tag}"] = sweep_row["accepted_same"]
                row[f"accepted_different_at_{tag}"] = sweep_row["accepted_different"]
        rows.append(row)
    return rows


def _write_markdown_report(
    *,
    path: Path,
    run_name: str,
    protocol: str,
    summary: dict[str, Any],
) -> None:
    lines: list[str] = [f"# Face recognition evaluation: `{run_name}`", ""]
    lines.append(f"- Protocol: `{protocol}`")
    lines.append(f"- Generated (UTC): {summary['generated_at_utc']}")
    lines.append(
        "- Score transform: "
        + str(summary.get("score_transform", "not applicable (retrieval only)"))
    )
    preprocessing = summary.get("preprocessing") or {}
    if preprocessing.get("diagnostic_only"):
        lines.append(
            f"- Input preprocessing (DIAGNOSTIC ONLY, not production): "
            f"{preprocessing.get('image_padding_pixels')}px neutral gray border before the production pipeline"
        )
    lines.append("")

    dataset = summary.get("dataset", {})
    lines.append("## Dataset and processing")
    lines.append("")
    dataset_rows = [
        ["dataset", dataset.get("dataset", protocol)],
        ["seed", dataset.get("seed")],
        ["items in sample", dataset.get("sampled_images", dataset.get("unique_images"))],
        ["identities in sample", dataset.get("sampled_identities")],
        ["pairs requested", dataset.get("requested_pairs", summary.get("skipped_pairs", {}).get("requested_pairs"))],
        ["images considered", summary["processing"].get("images_considered")],
        ["images embedded", summary["processing"].get("images_embedded")],
        ["identities embedded", summary["processing"].get("identities_embedded")],
        ["no face", summary["processing"].get("no_face")],
        ["unreadable", summary["processing"].get("unreadable")],
        ["embedding errors", summary["processing"].get("embedding_errors")],
        ["images with multiple faces", summary["processing"].get("multiple_faces")],
        ["cache hits", summary["processing"].get("images_loaded_from_cache")],
        ["processing seconds", summary["processing"].get("elapsed_seconds")],
    ]
    lines.append(markdown_table(["Field", "Value"], dataset_rows))
    lines.append("")

    retrieval = summary.get("retrieval")
    if retrieval:
        lines.append("## Retrieval")
        lines.append("")
        lines.append(
            markdown_table(
                ["Queries", "Identities", "Usable images", "Top-1", "Top-5", "MRR", "mAP", "Top-1 errors"],
                [
                    [
                        retrieval.get("queries"),
                        retrieval.get("identities"),
                        retrieval.get("usable_images"),
                        retrieval.get("top1"),
                        retrieval.get("top5"),
                        retrieval.get("mrr"),
                        retrieval.get("map"),
                        retrieval.get("top1_error_count"),
                    ]
                ],
            )
        )
        lines.append("")

    verification = summary.get("verification")
    if verification and verification.get("auc") is not None:
        lines.append("## Verification (all scored pairs)")
        lines.append("")
        lines.append(
            markdown_table(
                ["Pairs", "Same", "Different", "AUC", "Average precision", "EER", "EER threshold"],
                [
                    [
                        verification.get("pairs_scored"),
                        verification.get("same_pairs"),
                        verification.get("different_pairs"),
                        verification.get("auc"),
                        verification.get("average_precision"),
                        verification.get("eer"),
                        verification.get("eer_threshold"),
                    ]
                ],
            )
        )
        lines.append("")
        lines.append("### Threshold sweep (selected rows; full table in threshold_sweep.csv)")
        lines.append("")
        sweep = verification.get("threshold_sweep", [])
        selected = [
            row
            for row in sweep
            if float(row["cosine_threshold"]) in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
        ]
        lines.append(
            markdown_table(
                ["Threshold", "Accepted same", "Same total", "TAR", "Accepted different", "Different total", "FAR", "Balanced acc."],
                [
                    [
                        row["cosine_threshold"],
                        row["accepted_same"],
                        row["same_pairs"],
                        row["true_accept_rate"],
                        row["accepted_different"],
                        row["different_pairs"],
                        row["false_accept_rate"],
                        row["balanced_accuracy"],
                    ]
                    for row in selected
                ],
            )
        )
        lines.append("")
        tar_rows = verification.get("tar_at_far") or []
        if tar_rows:
            lines.append("### TAR at target FAR")
            lines.append("")
            lines.append(
                markdown_table(
                    ["Target FAR", "TAR", "Observed FAR", "Threshold", "Supported", "Negative pairs", "Resolution"],
                    [
                        [
                            row["target_far"],
                            row["tar"],
                            row["observed_far"],
                            row["threshold"],
                            row["supported"],
                            row["n_negative"],
                            row["empirical_far_resolution"],
                        ]
                        for row in tar_rows
                    ],
                )
            )
            unsupported = [row for row in tar_rows if not row.get("supported")]
            for row in unsupported:
                lines.append("")
                lines.append(f"- Caveat for FAR {row['target_far']:g}: {row.get('caveat', '')}")
            lines.append("")

    bootstrap = summary.get("bootstrap")
    if bootstrap:
        lines.append("## Bootstrap confidence intervals")
        lines.append("")
        lines.append(
            markdown_table(
                ["Unit", "Groups", "Resamples", "AUC 95% CI", "EER 95% CI", "TAR@0.4 CI", "FAR@0.4 CI"],
                [
                    [
                        bootstrap.get("unit"),
                        bootstrap.get("group_count"),
                        bootstrap.get("n_bootstrap_valid"),
                        bootstrap.get("auc_ci"),
                        bootstrap.get("eer_ci"),
                        bootstrap.get("tar_at_threshold_ci"),
                        bootstrap.get("far_at_threshold_ci"),
                    ]
                ],
            )
        )
        lines.append("")
        lines.append(f"- {bootstrap.get('note', '')}")
        lines.append("")

    per_fold = summary.get("per_fold")
    if per_fold:
        lines.append("## Per-group / per-fold metrics")
        lines.append("")
        lines.append(
            markdown_table(
                ["Group", "Pairs", "Same", "Different", "AUC", "AP", "EER", "EER thr."],
                [
                    [
                        row["group"],
                        row["pairs"],
                        row["same_pairs"],
                        row["different_pairs"],
                        row["auc"],
                        row["average_precision"],
                        row["eer"],
                        row["eer_threshold"],
                    ]
                    for row in per_fold
                ],
            )
        )
        lines.append("")

    skipped = summary.get("skipped_pairs")
    if skipped and skipped.get("skipped_pairs"):
        lines.append("## Skipped pairs")
        lines.append("")
        lines.append(f"- Scored: {skipped.get('scored_pairs')} / {skipped.get('requested_pairs')}")
        lines.append(f"- Skipped: {skipped.get('skipped_pairs')} ({skipped.get('skip_reasons')})")
        lines.append("")

    lines.append("## Artifacts")
    lines.append("")
    for name in summary.get("artifacts", []):
        lines.append(f"- `{name}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed = _resolved_seed(args)
    run_name = args.run_name or f"{args.protocol}_seed{seed}"
    run_dir = Path(args.output_dir).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    bundle = _load_bundle(args, seed)
    try:
        _limit_bundle_pairs(bundle, args.limit_pairs)
        print(f"[eval] loaded dataset {bundle.name}: {len(bundle.items)} images", flush=True)

        if args.image_pad_pixels < 0:
            raise SystemExit("--image-pad-pixels must be zero or greater")
        pipeline = load_production_pipeline(
            storage_root=args.storage_root,
            model_pack=args.model_pack,
            det_size=args.det_size,
            decode_size=args.decode_size,
            force_cpu=args.force_cpu,
            image_padding=args.image_pad_pixels,
        )
        pipeline_metadata = pipeline.metadata()
        if args.force_cpu:
            pipeline_metadata = dict(pipeline_metadata)
            pipeline_metadata["force_cpu_requested"] = True
        signature = pipeline.cache_signature()
        cache = EmbeddingCache(args.cache, signature) if args.cache else None
        if cache is not None:
            print(f"[eval] embedding cache {cache.path}: {cache.status} ({cache.loaded_entries} entries)", flush=True)
        records, processing = extract_dataset_items(
            pipeline,
            bundle.items,
            cache=cache,
            progress=lambda message: print(f"[eval] {message}", flush=True),
        )
        print(
            f"[eval] embedded {processing['images_embedded']}/{processing['images_considered']} images "
            f"in {processing['elapsed_seconds']}s",
            flush=True,
        )
        manifest = build_dataset_manifest(bundle)
        atomic_write_json(run_dir / "manifest.json", manifest)
        provenance = collect_provenance(repo_root=_REPO_ROOT, pipeline_info=pipeline_metadata)
        atomic_write_json(run_dir / "provenance.json", provenance)

        usable_items = [item for item in bundle.items if records[item.id]["status"] == "ok"]
        vectors = (
            np.stack([records[item.id]["vector"] for item in usable_items]).astype(np.float32)
            if usable_items
            else np.zeros((0, 0), dtype=np.float32)
        )
        labels = [item.label for item in usable_items]
        ids = [item.id for item in usable_items]

        summary: dict[str, Any] = {
            "run_name": run_name,
            "protocol": args.protocol,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": bundle.metadata,
            "processing": processing,
            "preprocessing": {
                "image_padding_pixels": int(args.image_pad_pixels),
                "diagnostic_only": bool(args.image_pad_pixels > 0),
                "description": (
                    f"diagnostic only: neutral gray (128,128,128) {args.image_pad_pixels}px border before production pipeline"
                    if args.image_pad_pixels > 0
                    else "production exact (no evaluation input preprocessing)"
                ),
            },
            "score_transform": None,
            "manifest_summary": {
                key: manifest.get(key)
                for key in (
                    "item_count",
                    "selection_sha256",
                    "content_sha256",
                    "protocol_sha256",
                    "pairs_count",
                    "pairs_sha256",
                )
            },
            "artifacts": [],
        }
        artifacts = summary["artifacts"]

        if args.embeddings_artifact:
            artifact_metadata = {
                "protocol": args.protocol,
                "run_name": run_name,
                "generated_at_utc": summary["generated_at_utc"],
                "dataset": bundle.metadata,
                "manifest_summary": summary["manifest_summary"],
                "pipeline": pipeline_metadata,
                "cache_signature": signature,
                "item_count": len(usable_items),
            }
            _save_embeddings_artifact(
                args.embeddings_artifact,
                vectors,
                labels,
                ids,
                artifact_metadata,
            )
            summary["embeddings_artifact"] = str(Path(args.embeddings_artifact).expanduser().resolve())

        pair_mode = bool(bundle.pairs)
        verification_full: dict[str, Any] | None = None
        verification_for_summary: dict[str, Any] | None = None

        if pair_mode:
            summary["score_transform"] = "clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)"
            pair_labels, pair_scores, scored_entries, skipped_rows, skipped_summary = _fetch_pair_scores(
                bundle, records
            )
            summary["skipped_pairs"] = skipped_summary
            write_csv(run_dir / "verification_pairs.csv", _pair_csv_rows_for_pairs(bundle, scored_entries))
            if skipped_rows:
                write_csv(run_dir / "skipped_pairs.csv", skipped_rows)
            if len(pair_labels) == 0:
                summary["verification"] = {
                    "pairs_scored": 0,
                    "message": "No pairs could be scored (all images missing usable faces).",
                }
                summary["artifacts"] = [
                    "manifest.json",
                    "provenance.json",
                    "summary.json",
                    "verification_pairs.csv",
                ]
                if skipped_rows:
                    summary["artifacts"].append("skipped_pairs.csv")
                atomic_write_json(run_dir / "summary.json", summary)
                _write_markdown_report(
                    path=run_dir / "REPORT.md",
                    run_name=run_name,
                    protocol=args.protocol,
                    summary=summary,
                )
                summary["artifacts"].append("REPORT.md")
                atomic_write_json(run_dir / "summary.json", summary)
                print(f"[eval] results written to {run_dir}", flush=True)
                print(
                    f"[eval] verification pairs=0 requested={skipped_summary.get('requested_pairs')} "
                    f"reasons={skipped_summary.get('skip_reasons')}",
                    flush=True,
                )
                return 0
            verification_full = evaluate_verification(
                pair_labels, pair_scores, include_curves=True
            )
            verification_for_summary = {
                key: value
                for key, value in verification_full.items()
                if key != "curves"
            }
            summary["verification"] = verification_for_summary
            write_csv(run_dir / "threshold_sweep.csv", verification_full.get("threshold_sweep", []))
            if verification_full.get("curves"):
                write_csv(
                    run_dir / "roc.csv",
                    [
                        {"fpr": f, "tpr": t, "threshold": threshold}
                        for f, t, threshold in zip(
                            verification_full["curves"]["roc"]["fpr"],
                            verification_full["curves"]["roc"]["tpr"],
                            verification_full["curves"]["roc"]["thresholds"],
                        )
                    ],
                )
                write_csv(
                    run_dir / "pr.csv",
                    [
                        {"recall": r, "precision": p, "threshold": threshold}
                        for r, p, threshold in zip(
                            verification_full["curves"]["pr"]["recall"],
                            verification_full["curves"]["pr"]["precision"],
                            verification_full["curves"]["pr"]["thresholds"],
                        )
                    ],
                )
            if verification_full.get("tar_at_far"):
                write_csv(run_dir / "tar_at_far.csv", verification_full["tar_at_far"])

            all_folds = {str(entry["pair"].group or "all") for entry in scored_entries}
            per_fold_rows = _fold_rows(bundle, scored_entries) if 1 < len(all_folds) <= 20 else []
            if per_fold_rows:
                summary["per_fold"] = per_fold_rows
                write_csv(run_dir / "per_fold_metrics.csv", per_fold_rows)

            if not args.skip_bootstrap:
                bootstrap_groups: list[str] | None = None
                if args.protocol in ("cfp-fp", "cfp-ff"):
                    bootstrap_groups = [str(entry["pair"].group) for entry in scored_entries]
                bootstrap = bootstrap_verification(
                    pair_labels,
                    pair_scores,
                    n_bootstrap=args.bootstrap,
                    seed=args.bootstrap_seed,
                    threshold=args.bootstrap_threshold,
                    groups=bootstrap_groups,
                )
                if args.protocol == "lfw-pairs":
                    bootstrap["note"] = (
                        "Pair-level bootstrap intervals ignore correlation from shared images "
                        "and repeated identities; no official pairing groups are defined for this diagnostic."
                    )
                summary["bootstrap"] = bootstrap
                atomic_write_json(run_dir / "bootstrap.json", bootstrap)
            artifacts.extend(["roc.csv", "pr.csv", "threshold_sweep.csv", "verification_pairs.csv"])
            if summary.get("per_fold"):
                artifacts.append("per_fold_metrics.csv")
            if verification_full.get("tar_at_far"):
                artifacts.append("tar_at_far.csv")
            if not args.skip_bootstrap and summary.get("bootstrap"):
                artifacts.append("bootstrap.json")
        else:
            if len(vectors):
                retrieval = evaluate_retrieval(
                    vectors,
                    labels,
                    item_ids=ids,
                    item_paths=[item.source_path or item.path for item in usable_items],
                    top_k=5,
                    max_error_examples=args.max_error_examples,
                )
                summary["retrieval"] = retrieval
                write_csv(
                    run_dir / "retrieval_per_identity.csv",
                    [
                        {"identity": identity, **values}
                        for identity, values in sorted(retrieval.get("per_identity", {}).items())
                    ],
                )
                artifacts.append("retrieval_per_identity.csv")
                if retrieval.get("top1_errors"):
                    write_csv(run_dir / "retrieval_errors.csv", retrieval["top1_errors"])
                    artifacts.append("retrieval_errors.csv")
                else:
                    write_csv(run_dir / "retrieval_errors.csv", [])
                # Sanitize per-identity dictionary is JSON-safe already.
                if len(set(labels)) >= 2:
                    summary["score_transform"] = "clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)"
                    pair_data = pair_scores_from_vectors(vectors, labels, clip_negative_to_zero=True)
                    pair_labels = pair_data["labels"]
                    pair_scores = pair_data["scores"]
                    verification_full = evaluate_verification(
                        pair_labels, pair_scores, include_curves=True
                    )
                    verification_for_summary = {
                        key: value
                        for key, value in verification_full.items()
                        if key != "curves"
                    }
                    summary["verification"] = verification_for_summary
                    write_csv(run_dir / "threshold_sweep.csv", verification_full.get("threshold_sweep", []))
                    if verification_full.get("tar_at_far"):
                        write_csv(run_dir / "tar_at_far.csv", verification_full["tar_at_far"])
                    artifacts.extend(["threshold_sweep.csv"])
                    if verification_full.get("tar_at_far"):
                        artifacts.append("tar_at_far.csv")
                    if verification_full.get("curves"):
                        write_csv(
                            run_dir / "roc.csv",
                            [
                                {"fpr": f, "tpr": t, "threshold": threshold}
                                for f, t, threshold in zip(
                                    verification_full["curves"]["roc"]["fpr"],
                                    verification_full["curves"]["roc"]["tpr"],
                                    verification_full["curves"]["roc"]["thresholds"],
                                )
                            ],
                        )
                        write_csv(
                            run_dir / "pr.csv",
                            [
                                {"recall": r, "precision": p, "threshold": threshold}
                                for r, p, threshold in zip(
                                    verification_full["curves"]["pr"]["recall"],
                                    verification_full["curves"]["pr"]["precision"],
                                    verification_full["curves"]["pr"]["thresholds"],
                                )
                            ],
                        )
                        artifacts.extend(["roc.csv", "pr.csv"])
                    if len(vectors) >= 2:
                        label_array = np.asarray(labels)
                        rows_idx, cols_idx = np.triu_indices(len(vectors), k=1)
                        total_pairs = int(len(rows_idx))
                        write_pair_rows = total_pairs <= 200000
                        pair_rows: list[dict[str, Any]] = []
                        pair_group_keys: list[str] = []
                        for index in range(total_pairs):
                            left_index = int(rows_idx[index])
                            right_index = int(cols_idx[index])
                            left_label = labels[left_index]
                            right_label = labels[right_index]
                            if write_pair_rows:
                                pair_rows.append(
                                    {
                                        "pair_index": index,
                                        "left_id": ids[left_index],
                                        "right_id": ids[right_index],
                                        "left_label": left_label,
                                        "right_label": right_label,
                                        "is_same": bool(label_array[left_index] == label_array[right_index]),
                                        "score": pair_scores[index],
                                    }
                                )
                            first, second = sorted((left_label, right_label))
                            pair_group_keys.append(f"{first}__{second}")
                        if write_pair_rows:
                            write_csv(run_dir / "verification_pairs.csv", pair_rows)
                            artifacts.append("verification_pairs.csv")
                        else:
                            summary["verification_pairs_csv_note"] = (
                                f"Skipped writing per-pair CSV for {total_pairs} pairs "
                                "(above 200,000-row limit); full curves and threshold sweep are complete."
                            )
                        if not args.skip_bootstrap:
                            bootstrap = bootstrap_verification(
                                pair_labels,
                                pair_scores,
                                n_bootstrap=args.bootstrap,
                                seed=args.bootstrap_seed,
                                threshold=args.bootstrap_threshold,
                                groups=pair_group_keys,
                            )
                            bootstrap["note"] = (
                                "Identity-pair group bootstrap resamples all pairs between each identity pair "
                                "together, preserving within-identity and cross-identity pair correlation."
                            )
                            summary["bootstrap"] = bootstrap
                            atomic_write_json(run_dir / "bootstrap.json", bootstrap)
                            artifacts.append("bootstrap.json")
            else:
                summary["retrieval"] = {"message": "No usable embeddings were extracted."}

        atomic_write_artifacts = ["manifest.json", "provenance.json", "summary.json"]
        # De-duplicate artifact list while keeping order.
        seen_artifacts: set[str] = set()
        unique_artifacts: list[str] = []
        for name in summary["artifacts"]:
            if name not in seen_artifacts:
                seen_artifacts.add(name)
                unique_artifacts.append(name)
        summary["artifacts"] = unique_artifacts

        if verification_full is not None and not args.skip_plots:
            try:
                plot_paths = plot_verification(
                    verification_full,
                    verification_full.get("score_summary", {}),
                    run_dir / "verification",
                    title=run_name,
                )
                plot_artifacts = []
                for path in plot_paths:
                    try:
                        relative_name = Path(path).resolve().relative_to(run_dir.resolve()).as_posix()
                    except ValueError:
                        relative_name = Path(path).name
                    if relative_name not in seen_artifacts:
                        seen_artifacts.add(relative_name)
                        plot_artifacts.append(relative_name)
                artifacts.extend(plot_artifacts)
                summary["artifacts"] = unique_artifacts + plot_artifacts
            except Exception as exc:  # noqa: BLE001 - plots are optional reporting
                print(f"[eval] warning: could not write plots: {exc}", flush=True)

        summary["artifacts"] = ["manifest.json", "provenance.json", "summary.json"] + [
            name
            for name in summary["artifacts"]
            if name not in {"manifest.json", "provenance.json", "summary.json"}
        ]
        atomic_write_json(run_dir / "summary.json", summary)
        _write_markdown_report(path=run_dir / "REPORT.md", run_name=run_name, protocol=args.protocol, summary=summary)
        summary["artifacts"].append("REPORT.md")
        atomic_write_json(run_dir / "summary.json", summary)
        print(f"[eval] results written to {run_dir}", flush=True)
        if summary.get("retrieval"):
            retrieval = summary["retrieval"]
            print(
                f"[eval] retrieval Top-1={retrieval.get('top1')} Top-5={retrieval.get('top5')} "
                f"queries={retrieval.get('queries')}",
                flush=True,
            )
        if verification_for_summary and verification_for_summary.get("auc") is not None:
            print(
                f"[eval] verification AUC={verification_for_summary.get('auc'):.4f} "
                f"EER={verification_for_summary.get('eer'):.4f} "
                f"pairs={verification_for_summary.get('pairs_scored')}",
                flush=True,
            )
        return 0
    finally:
        bundle.close()


if __name__ == "__main__":
    raise SystemExit(main())
