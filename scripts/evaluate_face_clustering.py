#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate face clustering with the actual Nextcloud Recognize PHP HDBSCAN core.

Input is an embeddings artifact produced by
``scripts/evaluate_face_recognition.py --embeddings-artifact <external.npz>``.
The artifact contains unit-normalized embeddings, identity labels and item ids
and is kept outside the repository.

What is compared
----------------
* **Actual production clustering core** (Nextcloud Recognize app): the PHP
  ``OCA\\Recognize\\Clustering\\HDBSCAN`` class is invoked via
  ``evaluation/clustering/recognize_harness.php`` with both the taskprocessing
  parameters (0.7 / 1.0) and legacy parameters (0.35 / 0.5).
* **Batch/incremental workflow**: emulation of
  ``FaceClusterAnalyzer::calculateClusters()`` reference sampling and overlap
  voting around the real PHP HDBSCAN engine.
* **Experimental alternatives** (not used in production): a port of the
  SchBenedikt/face v1.2.0 centroid grouper, cosine connected components and
  average-linkage agglomerative clustering.

``recognize_backend`` itself only runs detection/embedding tasks; face
clustering lives in the main Nextcloud Recognize app.  This distinction is
recorded in the output metadata.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.cache import sha256_file  # noqa: E402
from evaluation.clustering.algorithms import (  # noqa: E402
    RECOGNIZE_LEGACY_MAX_CLUSTER_EDGE_LENGTH,
    RECOGNIZE_LEGACY_MIN_CLUSTER_SEPARATION,
    RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
    RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
    recognize_hdbscan,
    recognize_min_cluster_size,
    recognize_min_sample_size,
    run_agglomerative_average,
    run_connected_components,
    run_reference_grouper,
)
from evaluation.clustering.workflow import run_recognize_incremental  # noqa: E402
from evaluation.metrics.clustering import clustering_metrics  # noqa: E402
from evaluation.provenance import collect_provenance  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    markdown_table,
    plot_clustering_comparison,
    plot_incremental_batches,
    write_csv,
)

MAIN_CSV_COLUMNS = [
    "name",
    "category",
    "kind",
    "implementation",
    "min_cluster_separation",
    "max_edge_length",
    "threshold",
    "margin",
    "points",
    "true_clusters",
    "predicted_clusters_excluding_noise",
    "noise_points",
    "noise_rate",
    "singleton_clusters_including_noise",
    "largest_predicted_cluster",
    "non_noise_purity",
    "pairwise_precision",
    "pairwise_recall",
    "pairwise_f1",
    "bcubed_precision",
    "bcubed_recall",
    "bcubed_f1",
    "homogeneity",
    "completeness",
    "v_measure",
    "nmi",
    "ari",
    "different_identity_false_accept_rate",
    "wall_seconds",
    "php_seconds",
    "peak_memory_bytes",
]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--embeddings-npz", required=True)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default="lfw_people_clustering")
    parser.add_argument("--recognize-root", default=None, help="Nextcloud Recognize app checkout with vendor/autoload.php")
    parser.add_argument("--php-binary", default="php")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--incremental-batch-size", type=int, default=120)
    parser.add_argument("--taskprocessing-separation", type=float, default=RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION)
    parser.add_argument("--taskprocessing-max-edge", type=float, default=RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH)
    parser.add_argument("--legacy-separation", type=float, default=RECOGNIZE_LEGACY_MIN_CLUSTER_SEPARATION)
    parser.add_argument("--legacy-max-edge", type=float, default=RECOGNIZE_LEGACY_MAX_CLUSTER_EDGE_LENGTH)
    parser.add_argument("--min-cluster-size", type=int, default=None)
    parser.add_argument("--min-sample-size", type=int, default=None)
    parser.add_argument("--skip-legacy", action="store_true")
    parser.add_argument("--skip-incremental", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def _resolve_recognize_root(argument: str | None) -> str | None:
    candidates = [argument, os.environ.get("RECOGNIZE_APP_ROOT")]
    sibling = _REPO_ROOT.parent / "recognize"
    if sibling.is_dir():
        candidates.append(str(sibling))
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser().resolve()
        if (root / "vendor" / "autoload.php").is_file():
            return str(root)
    return argument


def _load_artifact(path: Path) -> tuple[np.ndarray, list[str], list[str], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        if "vectors" not in archive.files or "labels" not in archive.files:
            raise SystemExit(f"{path} is not a face evaluation embeddings artifact (missing vectors/labels)")
        vectors = np.asarray(archive["vectors"], dtype=np.float64)
        labels = [str(value) for value in archive["labels"].tolist()]
        ids = (
            [str(value) for value in archive["ids"].tolist()]
            if "ids" in archive.files
            else [str(index) for index in range(len(labels))]
        )
        metadata: dict[str, Any] = {}
        if "metadata" in archive.files:
            try:
                metadata = json.loads(str(archive["metadata"].item()))
            except Exception:  # noqa: BLE001
                metadata = {}
    if vectors.ndim != 2:
        raise SystemExit("Embeddings artifact vectors must be a 2-D array")
    if len(labels) != len(vectors) or len(ids) != len(vectors):
        raise SystemExit("Embeddings artifact vectors/labels/ids lengths differ")
    return vectors, labels, ids, metadata


def _flatten_result(
    *,
    name: str,
    category: str,
    result: dict[str, Any],
    metrics: dict[str, Any],
    extra_params: dict[str, Any] | None = None,
) -> dict[str, Any]:
    runtime = result.get("runtime", {}) or {}
    row: dict[str, Any] = {
        "name": name,
        "category": category,
        "kind": result.get("kind"),
        "implementation": result.get("implementation"),
        "wall_seconds": runtime.get("wall_seconds"),
        "php_seconds": runtime.get("php_seconds"),
        "peak_memory_bytes": runtime.get("peak_memory_bytes"),
    }
    parameters = result.get("parameters", {}) or {}
    for key in ("min_cluster_separation", "max_edge_length", "threshold", "margin", "cosine_threshold", "min_cluster_size", "min_sample_size"):
        if key in parameters:
            row[key] = parameters[key]
    if extra_params:
        row.update(extra_params)
    for key, value in metrics.items():
        if key == "clustered_pairwise":
            continue
        if isinstance(value, (dict, list)):
            continue
        row[key] = value
    return row


def _sweep_rows(
    *,
    name: str,
    true_labels: list[str],
    results: list[tuple[float, dict[str, Any]]],
    parameter_name: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold, result in results:
        metrics = clustering_metrics(true_labels, result["labels"])
        runtime = result.get("runtime", {}) or {}
        rows.append(
            {
                "algorithm": name,
                "parameter": parameter_name,
                "threshold": float(threshold),
                "margin": (result.get("parameters", {}) or {}).get("margin"),
                "pairwise_precision": metrics.get("pairwise_precision"),
                "pairwise_recall": metrics.get("pairwise_recall"),
                "pairwise_f1": metrics.get("pairwise_f1"),
                "bcubed_f1": metrics.get("bcubed_f1"),
                "v_measure": metrics.get("v_measure"),
                "ari": metrics.get("ari"),
                "noise_rate": metrics.get("noise_rate"),
                "predicted_clusters_excluding_noise": metrics.get("predicted_clusters_excluding_noise"),
                "wall_seconds": runtime.get("wall_seconds"),
            }
        )
    return rows


def _write_report(path: Path, *, run_name: str, summary: dict[str, Any]) -> None:
    lines = [f"# Face clustering evaluation: `{run_name}`", ""]
    lines.append(f"- Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"- Points: {summary['input']['points']} ({summary['input']['identities']} true identities)")
    lines.append(
        "- Ownership note: `recognize_backend` performs face detection and embedding only; "
        "the clustering algorithm evaluated here is the Nextcloud Recognize app's PHP "
        "`OCA\\Recognize\\Clustering\\HDBSCAN` core."
    )
    lines.append("")
    lines.append("## Algorithm comparison")
    lines.append("")
    main_rows = summary["main_comparison"]
    lines.append(
        markdown_table(
            [
                "Algorithm",
                "Category",
                "Clusters",
                "Noise rate",
                "Pairwise precision",
                "Pairwise recall",
                "Pairwise F1",
                "BCubed F1",
                "V-measure",
                "ARI",
                "Wall s",
            ],
            [
                [
                    row.get("name"),
                    row.get("category"),
                    row.get("predicted_clusters_excluding_noise"),
                    row.get("noise_rate"),
                    row.get("pairwise_precision"),
                    row.get("pairwise_recall"),
                    row.get("pairwise_f1"),
                    row.get("bcubed_f1"),
                    row.get("v_measure"),
                    row.get("ari"),
                    row.get("wall_seconds"),
                ]
                for row in main_rows
            ],
        )
    )
    lines.append("")
    lines.append(
        "Production integration parameters: "
        f"taskprocessing minClusterSeparation={summary['recognize_integration']['taskprocessing_parameters']['min_cluster_separation']}, "
        f"maxEdgeLength={summary['recognize_integration']['taskprocessing_parameters']['max_edge_length']}; "
        f"PHP auto min_cluster_size={summary['recognize_integration']['auto_parameters']['min_cluster_size']}, "
        f"min_sample_size={summary['recognize_integration']['auto_parameters']['min_sample_size']}."
    )
    lines.append("")
    if summary.get("recognize_integration", {}).get("php_metadata"):
        meta = summary["recognize_integration"]["php_metadata"]
        lines.append(
            f"- Recognize checkout: `{meta.get('recognize_root')}` "
            f"(git `{meta.get('recognize_git_commit')}`, dirty={meta.get('recognize_git_dirty')}), "
            f"PHP {meta.get('php_version')}"
        )
        lines.append("")

    incremental = summary.get("incremental")
    if incremental:
        lines.append("## Batch / incremental workflow (emulated orchestration around PHP HDBSCAN)")
        lines.append("")
        lines.append(f"- Status: `{incremental.get('status')}`")
        lines.append(f"- Batch size: {incremental.get('parameters', {}).get('batch_size')}, seed: {incremental.get('parameters', {}).get('seed')}")
        if incremental.get("batches"):
            lines.append("")
            lines.append(
                markdown_table(
                    [
                        "Batch",
                        "Fresh",
                        "PHP input",
                        "PHP clusters",
                        "Assigned fresh",
                        "Unclustered",
                        "New",
                        "Linked existing",
                        "Overlap skipped",
                        "Cum. pair P",
                        "Cum. pair R",
                        "Cum. pair F1",
                        "Cum. noise",
                    ],
                    [
                        [
                            record.get("batch"),
                            record.get("fresh"),
                            record.get("php_input_detections"),
                            record.get("php_clusters"),
                            record.get("assigned_fresh"),
                            record.get("unclustered_fresh"),
                            record.get("new_clusters"),
                            record.get("clusters_linked_to_existing"),
                            record.get("overlap_skipped_clusters"),
                            record.get("cumulative_pairwise_precision"),
                            record.get("cumulative_pairwise_recall"),
                            record.get("cumulative_pairwise_f1"),
                            record.get("cumulative_noise_rate"),
                        ]
                        for record in incremental.get("batches", [])
                    ],
                )
            )
        final_metrics = incremental.get("final_metrics", {})
        lines.append("")
        lines.append(
            f"- Final incremental pairwise precision={final_metrics.get('pairwise_precision')}, "
            f"recall={final_metrics.get('pairwise_recall')}, F1={final_metrics.get('pairwise_f1')}, "
            f"noise rate={final_metrics.get('noise_rate')}, clusters={final_metrics.get('predicted_clusters_excluding_noise')}."
        )
        lines.append(
            f"- Linked-to-existing fresh faces matching the existing cluster's majority identity: "
            f"{incremental.get('linked_fresh_correct_identity')}/{incremental.get('linked_fresh_total')} "
            f"({incremental.get('linked_fresh_correct_identity_rate')})."
        )
        for caveat in incremental.get("caveats", []):
            lines.append(f"- Caveat: {caveat}")
        lines.append("")

    if summary.get("threshold_sweep"):
        lines.append("## Threshold sweeps (experimental alternatives; full CSV in `threshold_sweep.csv`)")
        lines.append("")
        sweep = summary["threshold_sweep"]
        lines.append(
            markdown_table(
                ["Algorithm", "Threshold", "Pairwise precision", "Pairwise recall", "Pairwise F1", "V-measure", "ARI", "Noise rate", "Clusters"],
                [
                    [
                        row.get("algorithm"),
                        row.get("threshold"),
                        row.get("pairwise_precision"),
                        row.get("pairwise_recall"),
                        row.get("pairwise_f1"),
                        row.get("v_measure"),
                        row.get("ari"),
                        row.get("noise_rate"),
                        row.get("predicted_clusters_excluding_noise"),
                    ]
                    for row in sweep
                ],
            )
        )
        lines.append("")

    lines.append("## Metrics definitions and caveats")
    lines.append("")
    lines.append(
        "- Noise/unclustered points (`-1`) are treated as singleton clusters for the standard partition metrics."
    )
    lines.append(
        "- Pairwise precision/recall count unordered pairs grouped together; different-identity pairs are the negative class."
    )
    lines.append(
        "- BCubed precision/recall, V-measure and ARI are computed on the partition with noise as singletons."
    )
    lines.append(
        "- The actual PHP HDBSCAN core is invoked as a subprocess with embeddings passed as JSON; "
        "wall time includes serialisation/process overhead, `php_seconds` is measured inside PHP."
    )
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name in summary.get("artifacts", []):
        lines.append(f"- `{name}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    artifact_path = Path(args.embeddings_npz).expanduser().resolve()
    if not artifact_path.is_file():
        raise SystemExit(f"Embeddings artifact not found: {artifact_path}")
    recognize_root = _resolve_recognize_root(args.recognize_root)
    if not recognize_root or not (Path(recognize_root) / "vendor" / "autoload.php").is_file():
        raise SystemExit(
            "Nextcloud Recognize app checkout with vendor/autoload.php was not found. "
            "Pass --recognize-root or set RECOGNIZE_APP_ROOT."
        )
    if shutil.which(args.php_binary) is None:
        raise SystemExit(f"PHP binary not found: {args.php_binary}")

    vectors, labels, ids, artifact_metadata = _load_artifact(artifact_path)
    n = len(vectors)
    if n == 0:
        raise SystemExit("Embeddings artifact is empty")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    non_unit = int(np.count_nonzero(np.abs(norms[:, 0] - 1.0) > 1e-4))
    safe_norms = np.where(norms > 1e-10, norms, 1.0)
    vectors = (vectors / safe_norms).astype(np.float64)

    run_dir = Path(args.output_dir).expanduser() / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    input_summary = {
        "points": int(n),
        "dimensions": int(vectors.shape[1]),
        "identities": len(set(labels)),
        "non_unit_input_rows_normalized": non_unit,
        "embeddings_artifact_sha256": sha256_file(artifact_path),
        "embeddings_artifact_size": int(artifact_path.stat().st_size),
        "source_protocol": artifact_metadata.get("protocol"),
        "source_run_name": artifact_metadata.get("run_name"),
        "source_manifest_summary": artifact_metadata.get("manifest_summary"),
        "source_pipeline": artifact_metadata.get("pipeline"),
    }
    atomic_write_json(run_dir / "input.json", {"input": input_summary, "artifact_metadata": artifact_metadata})

    print(f"[cluster] loaded {n} embeddings ({vectors.shape[1]}d, {len(set(labels))} identities)", flush=True)
    main_rows: list[dict[str, Any]] = []
    full_results: dict[str, Any] = {}
    sweep_rows: list[dict[str, Any]] = []

    auto_mcs = recognize_min_cluster_size(n)
    auto_mss = recognize_min_sample_size(n)

    # Actual Nextcloud Recognize PHP clustering core (taskprocessing mode).
    php_task = recognize_hdbscan(
        vectors,
        min_cluster_size=args.min_cluster_size,
        min_sample_size=args.min_sample_size,
        min_cluster_separation=args.taskprocessing_separation,
        max_edge_length=args.taskprocessing_max_edge,
        php_binary=args.php_binary,
        recognize_root=recognize_root,
    )
    php_task_metrics = clustering_metrics(labels, php_task["labels"])
    main_rows.append(
        _flatten_result(
            name="recognize_hdbscan_taskprocessing",
            category="production_recognize_php_integration",
            result=php_task,
            metrics=php_task_metrics,
            extra_params={
                "min_cluster_separation": args.taskprocessing_separation,
                "max_edge_length": args.taskprocessing_max_edge,
                "min_cluster_size": php_task["parameters"]["min_cluster_size"],
                "min_sample_size": php_task["parameters"]["min_sample_size"],
            },
        )
    )
    full_results["recognize_hdbscan_taskprocessing"] = {
        "metrics": php_task_metrics,
        "parameters": php_task["parameters"],
        "runtime": php_task["runtime"],
        "implementation": php_task["implementation"],
        "noise_count": php_task["noise_count"],
        "cluster_sizes": sorted((len(cluster) for cluster in php_task["clusters"]), reverse=True),
    }
    php_metadata = php_task.get("implementation")
    print(
        f"[cluster] Recognize PHP taskprocessing: clusters={php_task_metrics['predicted_clusters_excluding_noise']} "
        f"pairwise_f1={php_task_metrics['pairwise_f1']} noise={php_task_metrics['noise_rate']} "
        f"php={php_task['runtime'].get('php_seconds', 0):.2f}s",
        flush=True,
    )

    if not args.skip_legacy:
        php_legacy = recognize_hdbscan(
            vectors,
            min_cluster_size=args.min_cluster_size,
            min_sample_size=args.min_sample_size,
            min_cluster_separation=args.legacy_separation,
            max_edge_length=args.legacy_max_edge,
            php_binary=args.php_binary,
            recognize_root=recognize_root,
        )
        php_legacy_metrics = clustering_metrics(labels, php_legacy["labels"])
        main_rows.append(
            _flatten_result(
                name="recognize_hdbscan_legacy",
                category="production_recognize_php_integration",
                result=php_legacy,
                metrics=php_legacy_metrics,
                extra_params={
                    "min_cluster_separation": args.legacy_separation,
                    "max_edge_length": args.legacy_max_edge,
                    "min_cluster_size": php_legacy["parameters"]["min_cluster_size"],
                    "min_sample_size": php_legacy["parameters"]["min_sample_size"],
                },
            )
        )
        full_results["recognize_hdbscan_legacy"] = {
            "metrics": php_legacy_metrics,
            "parameters": php_legacy["parameters"],
            "runtime": php_legacy["runtime"],
            "implementation": php_legacy["implementation"],
            "noise_count": php_legacy["noise_count"],
            "cluster_sizes": sorted((len(cluster) for cluster in php_legacy["clusters"]), reverse=True),
        }
        print(
            f"[cluster] Recognize PHP legacy: clusters={php_legacy_metrics['predicted_clusters_excluding_noise']} "
            f"pairwise_f1={php_legacy_metrics['pairwise_f1']} noise={php_legacy_metrics['noise_rate']}",
            flush=True,
        )

    # Experimental reference centroid grouper (port of SchBenedikt/face v1.2.0).
    reference_default = run_reference_grouper(ids, vectors, threshold=0.35, margin=0.04)
    reference_metrics = clustering_metrics(labels, reference_default["labels"])
    reference_public = {key: value for key, value in reference_default.items() if key != "groups"}
    main_rows.append(
        _flatten_result(
            name="experimental_reference_centroid_grouper",
            category="experimental_alternative",
            result=reference_public,
            metrics=reference_metrics,
            extra_params={"threshold": 0.35, "margin": 0.04},
        )
    )
    full_results["experimental_reference_centroid_grouper"] = {
        "metrics": reference_metrics,
        "parameters": reference_default["parameters"],
        "runtime": reference_default["runtime"],
        "implementation": reference_default["implementation"],
    }

    connected_default = run_connected_components(vectors, threshold=0.5)
    connected_metrics = clustering_metrics(labels, connected_default["labels"])
    main_rows.append(
        _flatten_result(
            name="experimental_connected_components",
            category="experimental_alternative",
            result=connected_default,
            metrics=connected_metrics,
            extra_params={"threshold": 0.5},
        )
    )
    full_results["experimental_connected_components"] = {
        "metrics": connected_metrics,
        "parameters": connected_default["parameters"],
        "runtime": connected_default["runtime"],
        "implementation": connected_default["implementation"],
    }

    agglomerative_default = run_agglomerative_average(vectors, threshold=0.5)
    agglomerative_metrics = clustering_metrics(labels, agglomerative_default["labels"])
    main_rows.append(
        _flatten_result(
            name="experimental_agglomerative_average",
            category="experimental_alternative",
            result=agglomerative_default,
            metrics=agglomerative_metrics,
            extra_params={"threshold": 0.5},
        )
    )
    full_results["experimental_agglomerative_average"] = {
        "metrics": agglomerative_metrics,
        "parameters": agglomerative_default["parameters"],
        "runtime": agglomerative_default["runtime"],
        "implementation": agglomerative_default["implementation"],
    }

    if not args.skip_sweeps:
        reference_sweep = [
            (
                threshold,
                {
                    **{
                        key: value
                        for key, value in run_reference_grouper(
                            ids, vectors, threshold=threshold, margin=0.04
                        ).items()
                        if key != "groups"
                    }
                },
            )
            for threshold in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60)
        ]
        sweep_rows.extend(
            _sweep_rows(
                name="experimental_reference_centroid_grouper",
                true_labels=labels,
                results=reference_sweep,
                parameter_name="threshold",
            )
        )
        connected_sweep = [
            (threshold, run_connected_components(vectors, threshold=threshold))
            for threshold in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
        ]
        sweep_rows.extend(
            _sweep_rows(
                name="experimental_connected_components",
                true_labels=labels,
                results=connected_sweep,
                parameter_name="threshold",
            )
        )
        agglomerative_sweep = [
            (threshold, run_agglomerative_average(vectors, threshold=threshold))
            for threshold in (0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65)
        ]
        sweep_rows.extend(
            _sweep_rows(
                name="experimental_agglomerative_average",
                true_labels=labels,
                results=agglomerative_sweep,
                parameter_name="threshold",
            )
        )

    incremental_summary = None
    if not args.skip_incremental:
        incremental = run_recognize_incremental(
            vectors,
            labels,
            batch_size=args.incremental_batch_size,
            seed=args.seed,
            recognize_root=recognize_root,
            php_binary=args.php_binary,
            min_cluster_separation=args.taskprocessing_separation,
            max_edge_length=args.taskprocessing_max_edge,
            mode_name="taskprocessing",
        )
        incremental_public = {
            key: value for key, value in incremental.items() if key != "final_assignments"
        }
        atomic_write_json(
            run_dir / "incremental.json",
            {"summary": incremental_public, "final_assignments": incremental.get("final_assignments")},
        )
        if incremental.get("batches"):
            write_csv(run_dir / "incremental_batches.csv", incremental["batches"])
        incremental_summary = incremental_public
        incremental_summary["batches"] = incremental.get("batches", [])
        print(
            f"[cluster] incremental: batches={len(incremental.get('batches', []))} "
            f"status={incremental.get('status')} "
            f"pairwise_f1={incremental.get('final_metrics', {}).get('pairwise_f1')}",
            flush=True,
        )

    main_rows_public = []
    for row in main_rows:
        main_rows_public.append(
            {
                column: row.get(column)
                for column in MAIN_CSV_COLUMNS
            }
        )
    write_csv(run_dir / "algorithm_comparison.csv", main_rows_public, columns=MAIN_CSV_COLUMNS)
    if sweep_rows:
        write_csv(run_dir / "threshold_sweep.csv", sweep_rows)

    summary: dict[str, Any] = {
        "run_name": args.run_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input": input_summary,
        "clustering_ownership": {
            "recognize_backend": "Face detection and embedding only; no clustering algorithm in this repository.",
            "nextcloud_recognize": "Face clustering lives in the Nextcloud Recognize app (PHP HDBSCAN + FaceClusterAnalyzer orchestration).",
            "production_integration": "Actual OCA\\Recognize\\Clustering\\HDBSCAN class executed via PHP harness; DB/queue layers not exercised.",
            "experimental_alternatives": [
                "SchBenedikt/face v1.2.0 centroid grouper port (experimental)",
                "Cosine connected components (experimental)",
                "Average-linkage cosine agglomerative clustering (experimental)",
            ],
        },
        "recognize_integration": {
            "recognize_root": str(Path(recognize_root).resolve()),
            "php_metadata": php_metadata,
            "auto_parameters": {
                "min_cluster_size": auto_mcs,
                "min_sample_size": auto_mss,
            },
            "taskprocessing_parameters": {
                "min_cluster_separation": float(args.taskprocessing_separation),
                "max_edge_length": float(args.taskprocessing_max_edge),
            },
            "legacy_parameters": {
                "min_cluster_separation": float(args.legacy_separation),
                "max_edge_length": float(args.legacy_max_edge),
            },
        },
        "main_comparison": main_rows_public,
        "full_results": full_results,
        "threshold_sweep": sweep_rows,
        "incremental": incremental_summary,
        "artifacts": ["summary.json", "provenance.json", "input.json", "algorithm_comparison.csv"],
    }
    artifacts = summary["artifacts"]
    if sweep_rows:
        artifacts.append("threshold_sweep.csv")
    if incremental_summary is not None:
        artifacts.extend(["incremental.json"])
        if incremental_summary.get("batches"):
            artifacts.append("incremental_batches.csv")

    provenance = collect_provenance(repo_root=_REPO_ROOT, pipeline_info=None)
    # Include source pipeline info separately from the current environment.
    provenance["source_embedding_pipeline"] = artifact_metadata.get("pipeline")
    atomic_write_json(run_dir / "provenance.json", provenance)

    if not args.skip_plots:
        try:
            plot_paths = plot_clustering_comparison(
                main_rows_public,
                run_dir / "clustering",
                title=f"{args.run_name}: algorithm comparison",
            )
            if incremental_summary and incremental_summary.get("batches"):
                batch_paths = plot_incremental_batches(
                    incremental_summary["batches"],
                    run_dir / "clustering",
                    title=f"{args.run_name}: incremental batches",
                )
                plot_paths.extend(batch_paths)
            for path in plot_paths:
                try:
                    artifacts.append(Path(path).resolve().relative_to(run_dir.resolve()).as_posix())
                except ValueError:
                    artifacts.append(Path(path).name)
        except Exception as exc:  # noqa: BLE001
            print(f"[cluster] warning: could not write plots: {exc}", flush=True)

    atomic_write_json(run_dir / "summary.json", summary)
    _write_report(run_dir / "REPORT.md", run_name=args.run_name, summary=summary)
    artifacts.append("REPORT.md")
    atomic_write_json(run_dir / "summary.json", summary)
    print(f"[cluster] results written to {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
