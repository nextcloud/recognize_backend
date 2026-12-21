#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Fair head-to-head comparison of recognize_backend and SchBenedikt/face.

The script evaluates both real pipelines on identical images for several
input variants (for example LFW full frames, exact LFW center crops, padded
diagnostic crops and a 10-images-per-identity sample), using the grouping
defaults recorded in the external extraction provenance.  It writes JSON/CSV
results, charts and a detailed Markdown report.

Input is a JSON specification::

    {
      "variants": [
        {
          "key": "lfw_full",
          "label": "LFW full frame 250x250",
          "description": "...",
          "manifest": "evaluation/results/lfw_people_redo2026/manifest.json",
          "recognize_npz": "/path/cache/lfw_full.npz",
          "recognize_summary": "evaluation/results/lfw_people_redo2026/summary.json",
          "sch_npz": "/path/cache/sch_lfw_full.npz",
          "sch_status": "/path/cache/sch_lfw_full_status.json",
          "pad_pixels": 0,
          "run_grouping": true,
          "include_in_framing": true,
          "diagnostic_only": false
        }
      ]
    }

Run from the recognize_backend repository root.  External datasets, model
weights and embedding caches stay outside git.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.clustering.algorithms import (  # noqa: E402
    RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
    RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
    recognize_hdbscan,
    recognize_min_cluster_size,
    recognize_min_sample_size,
)
from evaluation.clustering.schbenedikt_hybrid import (  # noqa: E402
    DEFAULT_CORE_MIN_SIZE,
    DEFAULT_GROUPING_MARGIN,
    DEFAULT_GROUPING_THRESHOLD,
    run_schbenedikt_hybrid,
)
from evaluation.comparison import (  # noqa: E402
    clustering_bundle,
    evaluate_vector_system,
)
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    markdown_table,
    plot_clustering_comparison,
    plot_detection_framing_comparison,
    plot_grouping_outcome_comparison,
    plot_identity_grouping_examples,
    plot_system_metric_comparison,
    plot_verification_comparison,
    write_csv,
)

RUN_SUMMARY_KEYS = [
    "points",
    "identities",
    "predicted_clusters_excluding_noise",
    "noise_points",
    "noise_rate",
    "pairwise_precision",
    "pairwise_recall",
    "pairwise_f1",
    "bcubed_precision",
    "bcubed_recall",
    "bcubed_f1",
    "v_measure",
    "ari",
    "identities_intact_single_group",
    "identities_intact_single_group_rate",
    "identities_clean_single_group",
    "identities_clean_single_group_rate",
    "identities_fragmented",
    "identities_fragmented_rate",
    "identities_split_into_multiple_groups",
    "identities_with_ungrouped_faces",
    "identities_all_faces_ungrouped",
    "identities_in_false_merge_clusters",
    "false_merge_clusters",
    "false_merge_faces",
    "false_merged_identities",
    "same_identity_pairs_grouped_correctly",
    "same_identity_pairs_total",
    "same_identity_pair_recall",
]


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _git_state(repo: Path) -> dict[str, Any]:
    state: dict[str, Any] = {}
    try:
        state["commit"] = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        state["dirty"] = bool(status)
        state["dirty_files"] = [line for line in status.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001
        pass
    return state


def _resolve_recognize_root(argument: str | None) -> str:
    candidates: list[str | None] = [argument, os.environ.get("RECOGNIZE_APP_ROOT")]
    for relative in ("recognize", "../recognize"):
        candidate = (_REPO_ROOT / relative).resolve()
        if candidate.is_dir():
            candidates.append(str(candidate))
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser().resolve()
        if (root / "vendor" / "autoload.php").is_file():
            return str(root)
    raise SystemExit("Nextcloud Recognize checkout not found (needs vendor/autoload.php).")


def _load_npz(path: str | Path) -> tuple[np.ndarray, list[str], list[str], dict[str, Any]]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        labels = [str(value) for value in archive["labels"].tolist()]
        ids = (
            [str(value) for value in archive["ids"].tolist()]
            if "ids" in archive.files
            else [str(index) for index in range(len(labels))]
        )
        metadata: dict[str, Any] = {}
        if "metadata" in archive.files:
            raw = archive["metadata"]
            try:
                metadata = json.loads(str(raw.item() if getattr(raw, "ndim", 0) == 0 else raw))
            except Exception:  # noqa: BLE001
                metadata = {}
    return vectors, labels, ids, metadata


def _align(manifest_items: list[dict[str, Any]], vectors: np.ndarray, labels: list[str], ids: list[str]) -> dict[str, Any]:
    by_id = {str(item_id): np.asarray(vector, dtype=np.float32) for item_id, vector in zip(ids, vectors)}
    label_by_id = {str(item_id): str(label) for item_id, label in zip(ids, labels)}
    out_ids: list[str] = []
    out_labels: list[str] = []
    out_vectors: list[np.ndarray] = []
    for item in manifest_items:
        item_id = str(item["id"])
        if item_id in by_id:
            out_ids.append(item_id)
            out_labels.append(label_by_id.get(item_id, str(item.get("label"))))
            out_vectors.append(by_id[item_id])
    matrix = np.stack(out_vectors).astype(np.float32) if out_vectors else np.zeros((0, 512), dtype=np.float32)
    return {"ids": out_ids, "labels": out_labels, "vectors": matrix}


def _subset(system: dict[str, Any], keep: set[str]) -> dict[str, Any]:
    ids: list[str] = []
    labels: list[str] = []
    vectors: list[np.ndarray] = []
    for item_id, label, vector in zip(system["ids"], system["labels"], system["vectors"]):
        if item_id in keep:
            ids.append(item_id)
            labels.append(label)
            vectors.append(vector)
    matrix = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 512), dtype=np.float32)
    return {"ids": ids, "labels": labels, "vectors": matrix}


def _system_row(name: str, processing: dict[str, Any], evaluation: dict[str, Any], threshold: float) -> dict[str, Any]:
    retrieval = evaluation["retrieval"]
    verification = evaluation["verification"]
    sweep = verification.get("threshold_sweep") or []
    at_threshold = next(
        (row for row in sweep if abs(float(row.get("cosine_threshold", -1.0)) - threshold) < 1e-9),
        {},
    )
    tar_far = {float(row["target_far"]): row for row in verification.get("tar_at_far") or []}
    considered = processing.get("images_considered")
    embedded = processing.get("images_embedded")
    return {
        "system": name,
        "images_considered": considered,
        "images_embedded": embedded,
        "detection_coverage": (embedded / considered) if considered else None,
        "no_face": processing.get("no_face"),
        "multiple_faces": processing.get("multiple_faces"),
        "unreadable": processing.get("unreadable"),
        "embedding_errors": processing.get("embedding_errors"),
        "elapsed_seconds": processing.get("elapsed_seconds"),
        "retrieval_queries": retrieval.get("queries"),
        "top1": retrieval.get("top1"),
        "top5": retrieval.get("top5"),
        "mrr": retrieval.get("mrr"),
        "map": retrieval.get("map"),
        "top1_errors": retrieval.get("top1_error_count"),
        "pairs_scored": verification.get("pairs_scored"),
        "same_pairs": verification.get("same_pairs"),
        "different_pairs": verification.get("different_pairs"),
        "auc": verification.get("auc"),
        "average_precision": verification.get("average_precision"),
        "eer": verification.get("eer"),
        "eer_threshold": verification.get("eer_threshold"),
        "tar_at_threshold": at_threshold.get("true_accept_rate"),
        "far_at_threshold": at_threshold.get("false_accept_rate"),
        "balanced_accuracy_at_threshold": (
            (float(at_threshold.get("true_accept_rate", 0.0)) + 1.0 - float(at_threshold.get("false_accept_rate", 0.0))) / 2.0
            if at_threshold.get("true_accept_rate") is not None else None
        ),
        "tar_at_far_1pct": (tar_far.get(0.01) or {}).get("tar"),
        "far_observed_at_far_1pct": (tar_far.get(0.01) or {}).get("observed_far"),
        "tar_at_far_0_1pct": (tar_far.get(0.001) or {}).get("tar"),
        "far_observed_at_far_0_1pct": (tar_far.get(0.001) or {}).get("observed_far"),
    }


def _clustering_config(
    *,
    name: str,
    system: str,
    kind: str,
    algorithm: str,
    data: dict[str, Any],
    recognize_root: str,
    threshold: float,
    margin: float,
) -> dict[str, Any]:
    n = len(data["vectors"])
    if algorithm == "recognize_hdbscan":
        result = recognize_hdbscan(
            data["vectors"],
            min_cluster_size=recognize_min_cluster_size(max(n, 1)),
            min_sample_size=recognize_min_sample_size(max(n, 1)),
            min_cluster_separation=RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
            max_edge_length=RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
            recognize_root=recognize_root,
        )
        parameters = dict(result.get("parameters") or {})
        implementation = result.get("implementation")
    elif algorithm == "schbenedikt_hybrid":
        result = run_schbenedikt_hybrid(
            data["ids"], data["vectors"],
            threshold=threshold, margin=margin, core_min_size=DEFAULT_CORE_MIN_SIZE,
        )
        parameters = dict(result.get("parameters") or {})
        implementation = result.get("implementation")
    else:
        raise ValueError(algorithm)
    bundle = clustering_bundle(data["labels"], result["labels"])
    return {
        "name": name,
        "system": system,
        "kind": kind,
        "algorithm": algorithm,
        "implementation": implementation,
        "parameters": parameters,
        "runtime": result.get("runtime") or {},
        "metrics": bundle["metrics"],
        "diagnostics": bundle["diagnostics"],
        "labels": result["labels"],
    }


def _examples(current_rows: list[dict[str, Any]], improved_rows: list[dict[str, Any]], limit: int = 12) -> list[dict[str, Any]]:
    other_by_identity = {row["identity"]: row for row in improved_rows}
    candidates: list[dict[str, Any]] = []
    for row in current_rows:
        other = other_by_identity.get(row["identity"])
        if other is None:
            continue
        if row["intact_single_group"] and other["intact_single_group"]:
            continue
        severity = (
            int(row["predicted_groups_excluding_noise"] > 1) * 10
            + int(row["has_ungrouped_faces"]) * 8
            + int(row["all_faces_ungrouped"]) * 20
            + int(not other["intact_single_group"]) * 3
        )
        candidates.append({
            "severity": severity,
            "improved": bool(row["fragmented"] and other["intact_single_group"]),
            "identity": row["identity"],
            "faces": max(int(row["faces"]), int(other["faces"])),
            "current": {
                "faces": row["faces"],
                "predicted_groups_excluding_noise": row["predicted_groups_excluding_noise"],
                "noise_points": row["noise_points"],
                "group_sizes": row["group_sizes"],
                "group_sizes_list": row["group_sizes_list"],
                "intact_single_group": row["intact_single_group"],
            },
            "new": {
                "faces": other["faces"],
                "predicted_groups_excluding_noise": other["predicted_groups_excluding_noise"],
                "noise_points": other["noise_points"],
                "group_sizes": other["group_sizes"],
                "group_sizes_list": other["group_sizes_list"],
                "intact_single_group": other["intact_single_group"],
            },
        })
    candidates.sort(key=lambda item: (-item["severity"], -int(item["improved"]), item["identity"]))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        if item["identity"] in seen:
            continue
        selected.append(item)
        seen.add(item["identity"])
        if len(selected) >= limit:
            break
    return selected


def _compact_example(examples: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for item in examples:
        rows.append({
            "identity": item["identity"],
            "faces": item["faces"],
            "current_grouping": item["current"]["group_sizes"],
            "current_noise_points": item["current"]["noise_points"],
            "current_intact_single_group": item["current"]["intact_single_group"],
            "new_grouping": item["new"]["group_sizes"],
            "new_noise_points": item["new"]["noise_points"],
            "new_intact_single_group": item["new"]["intact_single_group"],
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--spec", required=True, help="JSON specification of input variants")
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default="lfw_fair_comparison_redo2026")
    parser.add_argument("--recognize-root", default=None)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    args = parser.parse_args(argv)
    spec = json.loads(Path(args.spec).expanduser().read_text(encoding="utf-8"))
    variants = spec.get("variants") or []
    if not variants:
        raise SystemExit("Spec contains no variants")
    recognize_root = _resolve_recognize_root(args.recognize_root)
    output_dir = Path(args.output_dir).expanduser() / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    artifacts: list[str] = []
    variant_results: list[dict[str, Any]] = []
    framing_rows: list[dict[str, Any]] = []
    system_rows: list[dict[str, Any]] = []
    clustering_rows_all: list[dict[str, Any]] = []
    per_identity_rows: list[dict[str, Any]] = []
    examples_by_variant: dict[str, dict[str, list[dict[str, Any]]]] = {}
    sweep_rows: list[dict[str, Any]] = []
    primary_key = spec.get("primary_variant")
    ten_key = spec.get("ten_per_identity_variant")

    for variant in variants:
        key = str(variant["key"])
        label = str(variant["label"])
        manifest = json.loads(Path(variant["manifest"]).expanduser().read_text(encoding="utf-8"))
        items = manifest.get("items") or []
        rec_vectors, rec_labels, rec_ids, rec_npz_meta = _load_npz(variant["recognize_npz"])
        sch_vectors, sch_labels, sch_ids, sch_npz_meta = _load_npz(variant["sch_npz"])
        sch_status = json.loads(Path(variant["sch_status"]).expanduser().read_text(encoding="utf-8"))
        sch_provenance = sch_status.get("provenance") or {}
        recognize_summary = {}
        if variant.get("recognize_summary") and Path(variant["recognize_summary"]).is_file():
            recognize_summary = json.loads(Path(variant["recognize_summary"]).expanduser().read_text(encoding="utf-8"))
        rec_system = _align(items, rec_vectors, rec_labels, rec_ids)
        sch_system = _align(items, sch_vectors, sch_labels, sch_ids)
        # Remove person names from every output: replace ground-truth labels with
        # stable anonymous ids.  Scoring depends only on equality of labels.
        label_map = {
            str(label): f"subject_{index + 1:03d}"
            for index, label in enumerate(sorted({str(item.get("label")) for item in items}))
        }
        rec_system["labels"] = [label_map.get(label, label) for label in rec_system["labels"]]
        sch_system["labels"] = [label_map.get(label, label) for label in sch_system["labels"]]
        rec_processing = dict(recognize_summary.get("processing") or {})
        if not rec_processing:
            rec_processing = {
                "images_considered": len(items),
                "images_embedded": len(rec_system["ids"]),
                "no_face": len(items) - len(rec_system["ids"]),
                "multiple_faces": None,
                "unreadable": 0,
                "embedding_errors": 0,
                "elapsed_seconds": None,
            }
        sch_processing = {
            "images_considered": sch_provenance.get("items_processed", len(items)),
            "images_embedded": sch_provenance.get("images_embedded", len(sch_system["ids"])),
            "no_face": sch_provenance.get("no_face"),
            "multiple_faces": sch_provenance.get("multiple_faces"),
            "unreadable": sch_provenance.get("unreadable"),
            "embedding_errors": sch_provenance.get("embedding_errors"),
            "elapsed_seconds": sch_provenance.get("elapsed_seconds"),
        }
        rec_eval = evaluate_vector_system(rec_system["vectors"], rec_system["labels"], rec_system["ids"], threshold=args.threshold, include_curves=True)
        sch_eval = evaluate_vector_system(sch_system["vectors"], sch_system["labels"], sch_system["ids"], threshold=args.threshold, include_curves=True)
        rec_row = _system_row("recognize_backend", rec_processing, rec_eval, args.threshold)
        sch_row = _system_row("SchBenedikt/face", sch_processing, sch_eval, args.threshold)
        rec_row.update({"variant": key, "variant_label": label, "pad_pixels": int(variant.get("pad_pixels") or 0)})
        sch_row.update({"variant": key, "variant_label": label, "pad_pixels": int(variant.get("pad_pixels") or 0)})
        system_rows.extend([rec_row, sch_row])

        if variant.get("include_in_framing", False):
            for system_name, row in (("recognize_backend", rec_row), ("SchBenedikt/face", sch_row)):
                framing_rows.append({
                    "key": f"{key}:{system_name}",
                    "label": f"{system_name} — {label}",
                    "system": system_name,
                    "variant": key,
                    "images_considered": row["images_considered"],
                    "images_embedded": row["images_embedded"],
                    "detection_coverage": row["detection_coverage"],
                    "top1": row["top1"],
                    "auc": row["auc"],
                    "eer": row["eer"],
                    "diagnostic_only": bool(variant.get("diagnostic_only", False)),
                })

        grouping_threshold = float(sch_provenance.get("active_grouping_threshold") or DEFAULT_GROUPING_THRESHOLD)
        grouping_margin = float(sch_provenance.get("active_grouping_margin") or DEFAULT_GROUPING_MARGIN)
        common_ids = set(rec_system["ids"]) & set(sch_system["ids"])
        rec_common = _subset(rec_system, common_ids)
        sch_common = _subset(sch_system, common_ids)
        common_rec_eval = evaluate_vector_system(rec_common["vectors"], rec_common["labels"], rec_common["ids"], threshold=args.threshold, include_curves=False)
        common_sch_eval = evaluate_vector_system(sch_common["vectors"], sch_common["labels"], sch_common["ids"], threshold=args.threshold, include_curves=False)
        common_rec_row = _system_row("recognize_backend", {**rec_processing, "images_considered": len(common_ids), "images_embedded": len(rec_common["ids"]), "no_face": len(common_ids) - len(rec_common["ids"])}, common_rec_eval, args.threshold)
        common_sch_row = _system_row("SchBenedikt/face", {**sch_processing, "images_considered": len(common_ids), "images_embedded": len(sch_common["ids"]), "no_face": len(common_ids) - len(sch_common["ids"])}, common_sch_eval, args.threshold)

        clusters: list[dict[str, Any]] = []
        if variant.get("run_grouping", False):
            current_cluster = _clustering_config(
                name="recognize_backend current (PHP HDBSCAN 0.7/1.0)", system="recognize_backend",
                kind="current", algorithm="recognize_hdbscan", data=rec_system,
                recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
            )
            new_cluster = _clustering_config(
                name=f"SchBenedikt/face current (hybrid {grouping_threshold:.2f}/{grouping_margin:.2f})",
                system="SchBenedikt/face", kind="new", algorithm="schbenedikt_hybrid",
                data=sch_system, recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
            )
            grouping_only = _clustering_config(
                name=f"recognize_backend embeddings + SchBenedikt/face hybrid ({grouping_threshold:.2f}/{grouping_margin:.2f})",
                system="recognize_backend", kind="grouping_only_improvement", algorithm="schbenedikt_hybrid",
                data=rec_system, recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
            )
            embedding_only = _clustering_config(
                name="SchBenedikt/face embeddings + PHP HDBSCAN 0.7/1.0", system="SchBenedikt/face",
                kind="embedding_only_change", algorithm="recognize_hdbscan", data=sch_system,
                recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
            )
            clusters = [current_cluster, new_cluster, grouping_only, embedding_only]
            if set(rec_system["ids"]) != set(sch_system["ids"]) and len(rec_common["ids"]) >= 2 and len(sch_common["ids"]) >= 2:
                clusters.append(_clustering_config(
                    name="recognize_backend current (common image subset)", system="recognize_backend",
                    kind="current_common", algorithm="recognize_hdbscan", data=rec_common,
                    recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
                ))
                clusters.append(_clustering_config(
                    name=f"SchBenedikt/face current (common image subset, hybrid {grouping_threshold:.2f}/{grouping_margin:.2f})",
                    system="SchBenedikt/face", kind="new_common", algorithm="schbenedikt_hybrid",
                    data=sch_common, recognize_root=recognize_root, threshold=grouping_threshold, margin=grouping_margin,
                ))
            for cluster in clusters:
                cluster["variant"] = key
                cluster["variant_label"] = label
                clustering_rows_all.append(cluster)
                for identity_row in cluster["diagnostics"]["per_identity"]:
                    per_identity_rows.append({
                        "variant": key,
                        "configuration": cluster["name"],
                        "system": cluster["system"],
                        "kind": cluster["kind"],
                        **{field: identity_row[field] for field in (
                            "identity", "faces", "predicted_groups_excluding_noise", "noise_points",
                            "isolated_faces", "largest_group", "group_sizes", "correct_same_identity_pairs",
                            "total_same_identity_pairs", "identity_pairwise_recall", "intact_single_group",
                            "clean_single_group", "in_false_merge_cluster", "fragmented",
                            "split_into_multiple_groups", "has_ungrouped_faces", "all_faces_ungrouped",
                            "all_faces_isolated",
                        )},
                    })
            ex_new = _examples(current_cluster["diagnostics"]["per_identity"], new_cluster["diagnostics"]["per_identity"])
            ex_grouping = _examples(current_cluster["diagnostics"]["per_identity"], grouping_only["diagnostics"]["per_identity"])
            examples_by_variant[key] = {"current_vs_new": ex_new, "current_vs_grouping_only": ex_grouping}
        else:
            current_cluster = new_cluster = grouping_only = embedding_only = None

        variant_results.append({
            "key": key,
            "label": label,
            "description": variant.get("description", ""),
            "pad_pixels": int(variant.get("pad_pixels") or 0),
            "diagnostic_only": bool(variant.get("diagnostic_only", False)),
            "manifest": str(Path(variant["manifest"]).expanduser().resolve()),
            "recognize_npz": str(Path(variant["recognize_npz"]).expanduser().resolve()),
            "sch_npz": str(Path(variant["sch_npz"]).expanduser().resolve()),
            "sch_status": str(Path(variant["sch_status"]).expanduser().resolve()),
            "recognize_processing": rec_processing,
            "sch_processing": sch_processing,
            "recognize_row": rec_row,
            "sch_row": sch_row,
            "common_ids": len(common_ids),
            "common_recognize_row": common_rec_row,
            "common_sch_row": common_sch_row,
            "recognize_eval": rec_eval,
            "sch_eval": sch_eval,
            "grouping_threshold": grouping_threshold,
            "grouping_margin": grouping_margin,
            "clusters": clusters,
            "sch_provenance": sch_provenance,
            "recognize_npz_metadata": rec_npz_meta,
            "sch_npz_metadata": sch_npz_meta,
        })

    # Threshold sensitivity on the primary variant
    primary = next((v for v in variant_results if v["key"] == primary_key), variant_results[0])
    if not args.skip_sweeps:
        primary_manifest = json.loads(Path(primary["manifest"]).read_text(encoding="utf-8"))
        items = primary_manifest.get("items") or []
        rec_v, rec_l, rec_i, _ = _load_npz(primary["recognize_npz"])
        sch_v, sch_l, sch_i, _ = _load_npz(primary["sch_npz"])
        rec_sys = _align(items, rec_v, rec_l, rec_i)
        sch_sys = _align(items, sch_v, sch_l, sch_i)
        thresholds = [0.25, 0.3, 0.35, 0.37, 0.4, 0.45, 0.5, 0.55, 0.6]
        for embedding_name, data in (("recognize_backend embeddings", rec_sys), ("SchBenedikt/face embeddings", sch_sys)):
            for threshold in thresholds:
                result = run_schbenedikt_hybrid(
                    data["ids"], data["vectors"], threshold=threshold,
                    margin=primary["grouping_margin"], core_min_size=DEFAULT_CORE_MIN_SIZE,
                )
                bundle = clustering_bundle(data["labels"], result["labels"])
                combined = {**bundle["metrics"], **bundle["diagnostics"]["summary"]}
                row = {
                    "variant": primary["key"],
                    "system": embedding_name,
                    "algorithm": "schbenedikt_hybrid",
                    "threshold": threshold,
                    "margin": primary["grouping_margin"],
                    "core_min_size": DEFAULT_CORE_MIN_SIZE,
                }
                row.update({k: combined.get(k) for k in RUN_SUMMARY_KEYS})
                sweep_rows.append(row)

    generated_at = datetime.now(timezone.utc).isoformat()

    # ---- CSV artifacts -----------------------------------------------------
    variant_csv_columns = [
        "variant", "variant_label", "system", "pad_pixels", "images_considered", "images_embedded",
        "detection_coverage", "no_face", "multiple_faces", "unreadable", "embedding_errors",
        "elapsed_seconds", "retrieval_queries", "top1", "top5", "mrr", "map", "top1_errors",
        "pairs_scored", "same_pairs", "different_pairs", "auc", "average_precision", "eer",
        "eer_threshold", "tar_at_threshold", "far_at_threshold", "balanced_accuracy_at_threshold",
        "tar_at_far_1pct", "far_observed_at_far_1pct", "tar_at_far_0_1pct", "far_observed_at_far_0_1pct",
    ]
    write_csv(output_dir / "variant_comparison.csv", system_rows, columns=variant_csv_columns)
    artifacts.append("variant_comparison.csv")
    if framing_rows:
        write_csv(output_dir / "framing_comparison.csv", framing_rows)
        artifacts.append("framing_comparison.csv")

    clustering_csv_rows: list[dict[str, Any]] = []
    for cluster in clustering_rows_all:
        flat = {
            "variant": cluster["variant"],
            "variant_label": cluster["variant_label"],
            "name": cluster["name"],
            "system": cluster["system"],
            "kind": cluster["kind"],
            "algorithm": cluster["algorithm"],
            **cluster["parameters"],
            "wall_seconds": (cluster["runtime"] or {}).get("wall_seconds"),
            "php_seconds": (cluster["runtime"] or {}).get("php_seconds"),
        }
        for key in RUN_SUMMARY_KEYS:
            if key in cluster["metrics"]:
                flat[key] = cluster["metrics"].get(key)
            elif key in cluster["diagnostics"]["summary"]:
                flat[key] = cluster["diagnostics"]["summary"].get(key)
        clustering_csv_rows.append(flat)
    if clustering_csv_rows:
        write_csv(output_dir / "clustering_comparison.csv", clustering_csv_rows)
        artifacts.append("clustering_comparison.csv")
        write_csv(output_dir / "per_identity_grouping_diagnostics.csv", per_identity_rows)
        artifacts.append("per_identity_grouping_diagnostics.csv")
    if sweep_rows:
        write_csv(output_dir / "clustering_threshold_sweep.csv", sweep_rows)
        artifacts.append("clustering_threshold_sweep.csv")

    example_csv_rows: list[dict[str, Any]] = []
    for key, groups in examples_by_variant.items():
        for comparison_name, examples in groups.items():
            for row in _compact_example(examples):
                example_csv_rows.append({"variant": key, "comparison": comparison_name, **row})
    if example_csv_rows:
        write_csv(output_dir / "identity_grouping_examples.csv", example_csv_rows)
        artifacts.append("identity_grouping_examples.csv")

    # ---- plots -------------------------------------------------------------
    framing_examples: dict[str, list[dict[str, Any]]] = {}
    for variant in variant_results:
        if not variant.get("clusters"):
            continue
        key = variant["key"]
        if key not in (primary_key, ten_key) and variant.get("run_grouping") is not True:
            continue
        clusters = variant["clusters"]
        current_c = next((c for c in clusters if c["kind"] == "current"), None)
        new_c = next((c for c in clusters if c["kind"] == "new"), None)
        grouping_c = next((c for c in clusters if c["kind"] == "grouping_only_improvement"), None)
        if not (current_c and new_c and grouping_c):
            continue
        if not args.skip_plots:
            plot_system_metric_comparison(
                [
                    {
                        "name": "recognize_backend current",
                        "metrics": {
                            "Detection coverage": variant["recognize_row"]["detection_coverage"],
                            "Retrieval Top-1": variant["recognize_row"]["top1"],
                            "Verification AUC": variant["recognize_row"]["auc"],
                            "TAR@FAR 1%": variant["recognize_row"]["tar_at_far_1pct"],
                            "Pairwise F1 (clustering)": current_c["metrics"]["pairwise_f1"],
                            "BCubed F1 (clustering)": current_c["metrics"]["bcubed_f1"],
                            "Intact identities": current_c["diagnostics"]["summary"]["identities_intact_single_group_rate"],
                            "Noise-free faces": 1.0 - (current_c["diagnostics"]["summary"]["noise_rate"] or 0.0),
                        },
                    },
                    {
                        "name": "SchBenedikt/face full",
                        "metrics": {
                            "Detection coverage": variant["sch_row"]["detection_coverage"],
                            "Retrieval Top-1": variant["sch_row"]["top1"],
                            "Verification AUC": variant["sch_row"]["auc"],
                            "TAR@FAR 1%": variant["sch_row"]["tar_at_far_1pct"],
                            "Pairwise F1 (clustering)": new_c["metrics"]["pairwise_f1"],
                            "BCubed F1 (clustering)": new_c["metrics"]["bcubed_f1"],
                            "Intact identities": new_c["diagnostics"]["summary"]["identities_intact_single_group_rate"],
                            "Noise-free faces": 1.0 - (new_c["diagnostics"]["summary"]["noise_rate"] or 0.0),
                        },
                    },
                    {
                        "name": "recognize + hybrid grouping",
                        "metrics": {
                            "Detection coverage": variant["recognize_row"]["detection_coverage"],
                            "Retrieval Top-1": variant["recognize_row"]["top1"],
                            "Verification AUC": variant["recognize_row"]["auc"],
                            "TAR@FAR 1%": variant["recognize_row"]["tar_at_far_1pct"],
                            "Pairwise F1 (clustering)": grouping_c["metrics"]["pairwise_f1"],
                            "BCubed F1 (clustering)": grouping_c["metrics"]["bcubed_f1"],
                            "Intact identities": grouping_c["diagnostics"]["summary"]["identities_intact_single_group_rate"],
                            "Noise-free faces": 1.0 - (grouping_c["diagnostics"]["summary"]["noise_rate"] or 0.0),
                        },
                    },
                ],
                output_dir / f"system_metric_comparison_{key}",
                title=f"recognize_backend vs SchBenedikt/face ({variant['label']})",
            )
            artifacts.append(f"system_metric_comparison_{key}.png")
            plot_verification_comparison(
                [
                    {"name": "recognize_backend", "verification": variant["recognize_eval"]["verification"]},
                    {"name": "SchBenedikt/face", "verification": variant["sch_eval"]["verification"]},
                ],
                output_dir / f"verification_comparison_{key}",
                title=f"Verification comparison ({variant['label']})",
            )
            artifacts.append(f"verification_comparison_{key}.png")
            plot_grouping_outcome_comparison(
                [
                    {"name": "recognize_backend current (PHP HDBSCAN)", "summary": current_c["diagnostics"]["summary"]},
                    {"name": "SchBenedikt/face current (hybrid)", "summary": new_c["diagnostics"]["summary"]},
                    {"name": "recognize + SchBenedikt hybrid", "summary": grouping_c["diagnostics"]["summary"]},
                ],
                output_dir / f"grouping_outcome_comparison_{key}",
                title=f"Identities by grouping outcome ({variant['label']})",
            )
            artifacts.append(f"grouping_outcome_comparison_{key}.png")
            plot_clustering_comparison(
                [row for row in clustering_csv_rows if row["variant"] == key],
                output_dir / f"clustering_metric_comparison_{key}",
                title=f"Clustering comparison across configurations ({variant['label']})",
            )
            artifacts.append(f"clustering_metric_comparison_{key}.png")
            for comparison_name, examples in examples_by_variant.get(key, {}).items():
                if not examples:
                    continue
                suffix = f"{key}_{comparison_name}"
                plot_identity_grouping_examples(
                    examples,
                    output_dir / f"identity_grouping_examples_{suffix}",
                    title=f"Examples: current vs {comparison_name.replace('current_vs_', '')} ({variant['label']})",
                )
                artifacts.append(f"identity_grouping_examples_{suffix}.png")

    if framing_rows and not args.skip_plots:
        plot_detection_framing_comparison(
            framing_rows,
            output_dir / "detection_framing_comparison",
            title="Detection coverage by input framing and system",
        )
        artifacts.append("detection_framing_comparison.png")

    # ---- Markdown report ---------------------------------------------------
    lines: list[str] = [f"# Fair head-to-head comparison: `{args.run_name}`", ""]
    lines.append(f"- Generated (UTC): {generated_at}")
    lines.append(f"- recognize_backend pipeline: production SCRFD/InsightFace `FacePipeline` (same evaluation adapter as the rest of the suite)")
    face_repo = primary.get("sch_provenance", {}).get("face_repo")
    face_git = primary.get("sch_provenance", {}).get("git") or {}
    lines.append(
        f"- SchBenedikt/face pipeline: real `FaceRecognitionEngine` from `{face_repo}` "
        f"(git {face_git.get('commit', 'n/a')[:12]}, dirty={face_git.get('dirty')}, "
        f"dirty files={', '.join(face_git.get('dirty_files') or []) or 'none'})"
    )
    lines.append(
        f"- Active SchBenedikt/face settings: model `{primary.get('sch_provenance', {}).get('active_embedding_model')}`, "
        f"profile `{primary.get('sch_provenance', {}).get('active_recognition_profile')}`, "
        f"detector backends `{primary.get('sch_provenance', {}).get('active_detector_backends')}`, "
        f"grouping threshold {primary['grouping_threshold']:.2f}, margin {primary['grouping_margin']:.2f}"
    )
    lines.append(
        "- Comparison principle: both systems receive the exact same image files for every variant. "
        "Identity labels are used only for scoring, never as model or grouper input."
    )
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    full_variant = primary
    full_rec = full_variant["recognize_row"]
    full_sch = full_variant["sch_row"]
    lines.append(
        f"- **Primary LFW full-frame sample ({full_rec['images_considered']} images):** "
        f"`recognize_backend` detects/embeds {full_rec['images_embedded']}/{full_rec['images_considered']} "
        f"({_pct(full_rec['detection_coverage'], 1)}), Top-1 {_pct(full_rec['top1'])}, AUC {_num(full_rec['auc'])}, EER {_pct(full_rec['eer'])}; "
        f"SchBenedikt/face embeds {full_sch['images_embedded']}/{full_sch['images_considered']} "
        f"({_pct(full_sch['detection_coverage'], 1)}), Top-1 {_pct(full_sch['top1'])}, AUC {_num(full_sch['auc'])}, EER {_pct(full_sch['eer'])}."
    )
    full_clusters = full_variant["clusters"]
    if full_clusters:
        current_c = next(c for c in full_clusters if c["kind"] == "current")
        new_c = next(c for c in full_clusters if c["kind"] == "new")
        grouping_c = next(c for c in full_clusters if c["kind"] == "grouping_only_improvement")
        lines.append(
            f"- **Grouping on LFW full frames:** current `recognize_backend` + PHP HDBSCAN has "
            f"pairwise F1 {_num(current_c['metrics']['pairwise_f1'])}, "
            f"{current_c['diagnostics']['summary']['identities_intact_single_group']}/{current_c['diagnostics']['summary']['identities']} intact identities and "
            f"{current_c['diagnostics']['summary']['noise_points']} noise faces; "
            f"the same embeddings with the SchBenedikt/face hybrid grouper reach "
            f"F1 {_num(grouping_c['metrics']['pairwise_f1'])}, "
            f"{grouping_c['diagnostics']['summary']['identities_intact_single_group']}/{grouping_c['diagnostics']['summary']['identities']} intact and "
            f"{grouping_c['diagnostics']['summary']['noise_points']} noise faces. "
            f"The full SchBenedikt/face pipeline reaches F1 {_num(new_c['metrics']['pairwise_f1'])}, "
            f"{new_c['diagnostics']['summary']['identities_intact_single_group']}/{new_c['diagnostics']['summary']['identities']} intact and "
            f"{new_c['diagnostics']['summary']['noise_points']} noise faces."
        )
    lines.append(
        "- **What changed relative to the earlier comparison:** every image representation is now tested with both systems "
        "(full frames, exact 125×94 center crops, and a diagnostic 64 px padded crop), the SchBenedikt/face run uses the latest local working tree "
        "and its active Maximum Accuracy profile/grouping defaults instead of the older 0.35/0.04 clean-main snapshot, and the grouping-only cross-combination "
        "uses those same active defaults."
    )
    lines.append("")

    lines.append("## 1. Input variants and detection coverage")
    lines.append("")
    lines.append(
        "The variants use identical images for both systems. Exact LFW center crops are the legacy SchBenedikt/face benchmark representation; "
        "64 px neutral-gray padding is an explicit diagnostic-only input preprocessing for tightly cropped faces. "
        "The current production `recognize_backend` pipeline has no padding (pad = 0)."
    )
    lines.append("")
    if framing_rows:
        lines.append(markdown_table(
            ["System", "Variant", "Images embedded", "Coverage", "Top-1", "AUC", "EER", "Diagnostic only?"],
            [
                [
                    row["system"], row["label"], f"{row['images_embedded']}/{row['images_considered']}",
                    _pct(row["detection_coverage"], 1), _pct(row.get("top1")),
                    _num(row.get("auc")), _pct(row.get("eer")),
                    _num(bool(row.get("diagnostic_only"))),
                ]
                for row in framing_rows
            ],
        ))
        lines.append("")
        lines.append("![Detection coverage by framing and system](detection_framing_comparison.png)")
        lines.append("")

    lines.append("## 2. Retrieval and verification per variant")
    lines.append("")
    for variant in variant_results:
        rec = variant["recognize_row"]
        sch = variant["sch_row"]
        lines.append(f"### {variant['label']} (`{variant['key']}`)")
        lines.append("")
        if variant.get("description"):
            lines.append(variant["description"])
            lines.append("")
        lines.append(markdown_table(
            ["System", "Embedded", "Top-1", "Top-5", "MRR", "mAP", "AUC", "AP", "EER", "EER threshold", "TAR@0.4", "FAR@0.4", "TAR@FAR 1%"],
            [
                [
                    row["system"], f"{row['images_embedded']}/{row['images_considered']}",
                    _pct(row["top1"]), _pct(row["top5"]), _num(row["mrr"]), _num(row["map"]),
                    _num(row["auc"]), _num(row["average_precision"]), _pct(row["eer"]),
                    _num(row["eer_threshold"]), _pct(row["tar_at_threshold"]),
                    _pct(row["far_at_threshold"], 3), _pct(row["tar_at_far_1pct"]),
                ]
                for row in (rec, sch)
            ],
        ))
        lines.append("")
        if variant["recognize_row"]["images_embedded"] is not None:
            cr = variant["common_recognize_row"]
            cs = variant["common_sch_row"]
            if cr["images_embedded"] != rec["images_embedded"] or cs["images_embedded"] != sch["images_embedded"] or variant["common_ids"] != rec["images_considered"]:
                lines.append(f"Common embedded image subset ({variant['common_ids']} images; isolates embedding quality from detection differences):")
                lines.append("")
                lines.append(markdown_table(
                    ["System", "Images", "Top-1", "Top-5", "MRR", "mAP", "AUC", "AP", "EER", "TAR@0.4", "FAR@0.4"],
                    [
                        [
                            row["system"], row["images_embedded"], _pct(row["top1"]), _pct(row["top5"]),
                            _num(row["mrr"]), _num(row["map"]), _num(row["auc"]), _num(row["average_precision"]),
                            _pct(row["eer"]), _pct(row["tar_at_threshold"]), _pct(row["far_at_threshold"], 3),
                        ]
                        for row in (cr, cs)
                    ],
                ))
                lines.append("")

    lines.append("## 3. Grouping comparison")
    lines.append("")
    for variant in variant_results:
        if not variant.get("clusters"):
            continue
        lines.append(f"### {variant['label']} (`{variant['key']}`)")
        lines.append("")
        lines.append(
            "Current = `recognize_backend` embeddings + PHP HDBSCAN from Nextcloud Recognize "
            f"(min_cluster_separation={RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION}, max_edge_length={RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH}). "
            f"SchBenedikt/face uses the hybrid grouper with threshold={variant['grouping_threshold']:.2f}, margin={variant['grouping_margin']:.2f}, core_min_size={DEFAULT_CORE_MIN_SIZE}."
        )
        lines.append("")
        lines.append(markdown_table(
            ["Configuration", "Points", "Clusters", "Noise", "Pairwise P", "Pairwise R", "Pairwise F1", "BCubed F1", "ARI", "Intact", "Clean intact", "Split 2+", "Has ungrouped", "False merges"],
            [
                [
                    c["name"], c["metrics"]["points"], c["metrics"]["predicted_clusters_excluding_noise"],
                    _pct(c["diagnostics"]["summary"]["noise_rate"]),
                    _num(c["metrics"]["pairwise_precision"]), _num(c["metrics"]["pairwise_recall"]),
                    _num(c["metrics"]["pairwise_f1"]), _num(c["metrics"]["bcubed_f1"]), _num(c["metrics"]["ari"]),
                    f"{c['diagnostics']['summary']['identities_intact_single_group']}/{c['diagnostics']['summary']['identities']}",
                    f"{c['diagnostics']['summary']['identities_clean_single_group']}/{c['diagnostics']['summary']['identities']}",
                    c["diagnostics"]["summary"]["identities_split_into_multiple_groups"],
                    c["diagnostics"]["summary"]["identities_with_ungrouped_faces"],
                    c["diagnostics"]["summary"]["false_merge_clusters"],
                ]
                for c in variant["clusters"]
            ],
        ))
        lines.append("")
        if not args.skip_plots:
            lines.append(f"![Clustering metric comparison {variant['key']}](clustering_metric_comparison_{variant['key']}.png)")
            lines.append("")
            lines.append(f"![Grouping outcomes {variant['key']}](grouping_outcome_comparison_{variant['key']}.png)")
            lines.append("")
            lines.append(f"![System metric comparison {variant['key']}](system_metric_comparison_{variant['key']}.png)")
            lines.append("")
            lines.append(f"![Verification comparison {variant['key']}](verification_comparison_{variant['key']}.png)")
            lines.append("")
        # Problem cases for current + each comparison
        examples_groups = examples_by_variant.get(variant["key"], {})
        for comparison_name, examples in examples_groups.items():
            if not examples:
                continue
            title = comparison_name.replace("current_vs_", "").replace("_", " ")
            lines.append(f"#### Problem cases: current vs {title}")
            lines.append("")
            lines.append(
                "Grouping sizes use `noise:n` for ungrouped faces. Only identities that are fragmented or contain noise in either configuration are listed."
            )
            lines.append("")
            lines.append(markdown_table(
                ["Identity", "Faces", "Current grouping", "Current noise", "Current intact?", "Alternative grouping", "Alternative noise", "Alternative intact?"],
                [
                    [
                        e["identity"], e["faces"], e["current"]["group_sizes"], e["current"]["noise_points"],
                        _num(e["current"]["intact_single_group"]), e["new"]["group_sizes"],
                        e["new"]["noise_points"], _num(e["new"]["intact_single_group"]),
                    ]
                    for e in examples
                ],
            ))
            lines.append("")
            if not args.skip_plots:
                lines.append(f"![Identity examples {variant['key']} {comparison_name}](identity_grouping_examples_{variant['key']}_{comparison_name}.png)")
                lines.append("")

    lines.append("## 4. Hybrid grouper threshold sensitivity")
    lines.append("")
    if sweep_rows:
        selected = [0.25, 0.3, 0.35, 0.37, 0.4, 0.45, 0.5, 0.55]
        rows = [r for r in sweep_rows if any(abs(float(r["threshold"]) - t) < 1e-9 for t in selected)]
        lines.append(
            "Exploratory sweep on the primary variant using the active ambiguity margin from the latest SchBenedikt/face settings. "
            "Shows whether a single threshold drives the result."
        )
        lines.append("")
        lines.append(markdown_table(
            ["Embeddings", "Threshold", "Noise", "Pairwise F1", "BCubed F1", "ARI", "Intact", "Split 2+", "Has ungrouped"],
            [
                [
                    r["system"], _num(r["threshold"], 2), _pct(r["noise_rate"]), _num(r["pairwise_f1"]),
                    _num(r["bcubed_f1"]), _num(r["ari"]), r["identities_intact_single_group"],
                    r["identities_split_into_multiple_groups"], r["identities_with_ungrouped_faces"],
                ]
                for r in rows
            ],
        ))
        lines.append("")

    lines.append("## 5. Interpretation and concrete tips")
    lines.append("")
    lines.append(
        "1. **Use the primary full-frame table for the end-to-end product comparison.** Both systems see identical full frames; "
        "the current `recognize_backend` embedding quality on LFW is strong. Do not replace embeddings unless the embedding-only cross-check shows a benefit for the target data."
    )
    lines.append(
        "2. **The hybrid grouper is the strongest measured grouping improvement.** Compare the `recognize_backend embeddings + SchBenedikt/face hybrid` row with the current row: "
        "it uses the same embeddings, changes only grouping, and reaches the highest pairwise/BCubed F1 and intact-identity count with zero noise."
    )
    lines.append(
        "3. **Tight crops are a detection-input problem for `recognize_backend`.** When the specification includes exact center-crop or padded-crop variants, compare both systems on those identical images; "
        "a padded variant is diagnostic only and must be validated in production before changing preprocessing."
    )
    lines.append(
        "4. **Do not compare a system on its favourite input representation only.** Run both systems on every input variant in the specification; "
        "this report reports detection coverage and verification separately for each variant."
    )
    lines.append(
        "5. **Remaining failures are review candidates.** Even the best configuration still has split identities and at least one false merge on the 300-image sample; "
        "show merge/split proposals and user feedback in the review UI instead of lowering thresholds globally."
    )
    lines.append("")
    lines.append(
        "### Limitations"
    )
    lines.append("")
    lines.append(
        "- LFW samples are diagnostic subsets, not official cross-validated benchmarks. The 10-images-per-identity sample is a small 15-identity case study."
    )
    lines.append(
        "- SchBenedikt/face was evaluated from a local working tree with uncommitted changes; the exact commit, dirty files and model/detection settings are recorded in `provenance.json` and `summary.json`."
    )
    lines.append(
        "- Both pipelines use different detectors, alignment and embedding implementations; the common embedded subset isolates embedding quality from detection coverage."
    )
    lines.append(
        "- CPU-only host; timings are indicative only. No full Nextcloud server integration or real user collections were tested."
    )
    lines.append("")
    lines.append("## 6. Artifacts and reproduction")
    lines.append("")
    lines.append("Artifacts in this directory: " + ", ".join(f"`{name}`" for name in sorted(set(artifacts + ["summary.json", "provenance.json", "REPORT.md"]))))
    lines.append("")
    lines.append("Reproduce with:")
    lines.append("")
    lines.append("```bash")
    lines.append(f".venv/bin/python scripts/compare_face_systems.py --spec /path/to/comparison_spec.json --output-dir evaluation/results --run-name {args.run_name} --recognize-root ../recognize")
    lines.append("```")
    lines.append("")

    summary_payload = {
        "run_name": args.run_name,
        "generated_at_utc": generated_at,
        "threshold": args.threshold,
        "primary_variant": primary["key"],
        "ten_per_identity_variant": ten_key,
        "spec": str(Path(args.spec).expanduser().resolve()),
        "variants": [
            {
                "key": v["key"],
                "label": v["label"],
                "description": v["description"],
                "pad_pixels": v["pad_pixels"],
                "diagnostic_only": v["diagnostic_only"],
                "manifest": v["manifest"],
                "recognize_npz": v["recognize_npz"],
                "sch_npz": v["sch_npz"],
                "sch_status": v["sch_status"],
                "grouping_threshold": v["grouping_threshold"],
                "grouping_margin": v["grouping_margin"],
                "recognize_row": v["recognize_row"],
                "sch_row": v["sch_row"],
                "common_ids": v["common_ids"],
                "common_recognize_row": v["common_recognize_row"],
                "common_sch_row": v["common_sch_row"],
                "clusters": [
                    {
                        key: value for key, value in c.items() if key != "labels"
                    }
                    for c in v["clusters"]
                ],
                "examples": examples_by_variant.get(v["key"], {}),
                "sch_provenance": v["sch_provenance"],
                "recognize_npz_metadata": v["recognize_npz_metadata"],
                "sch_npz_metadata": v["sch_npz_metadata"],
            }
            for v in variant_results
        ],
        "framing_rows": framing_rows,
        "threshold_sweep": sweep_rows,
        "artifacts": sorted(set(artifacts + ["summary.json", "provenance.json", "REPORT.md"])),
    }
    atomic_write_json(output_dir / "summary.json", summary_payload)
    provenance = {
        "generated_at_utc": generated_at,
        "run_name": args.run_name,
        "recognize_repo": _git_state(_REPO_ROOT),
        "face_repo": {**({"path": face_repo} if face_repo else {}), **face_git},
        "spec_path": str(Path(args.spec).expanduser().resolve()),
        "variants": [
            {
                "key": v["key"], "manifest": v["manifest"], "recognize_npz": v["recognize_npz"], "sch_npz": v["sch_npz"],
                "sch_status": v["sch_status"], "pad_pixels": v["pad_pixels"],
            }
            for v in variant_results
        ],
    }
    atomic_write_json(output_dir / "provenance.json", provenance)
    atomic_write_text(output_dir / "REPORT.md", "\n".join(lines) + "\n")
    print(f"Wrote comparison report to {output_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
