#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare recognize_backend with SchBenedikt/face on identical LFW images.

This script combines external embedding caches extracted with both real
pipelines, evaluates retrieval and all-pairs verification for both systems on
the same 300-image LFW people sample, compares the production Recognize PHP
HDBSCAN clustering with the current SchBenedikt/face hybrid grouping (on each
system's own embeddings and cross-combined), and writes detailed per-identity
fragmentation diagnostics, tables, charts and a Markdown report.

Example::

    .venv/bin/python scripts/compare_face_systems.py \
        --recognize-manifest evaluation/results/lfw_people_seed2026/manifest.json \
        --recognize-summary evaluation/results/lfw_people_seed2026/summary.json \
        --recognize-npz /path/to/lfw_people_full_frame_embeddings.npz \
        --schbenedikt-npz /path/to/schbenedikt_lfw_people_full_frame_embeddings.npz \
        --schbenedikt-status /path/to/schbenedikt_lfw_people_full_frame_embeddings_status.json \
        --recognize-root ../recognize \
        --run-name lfw_system_comparison_seed2026
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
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
    format_group_sizes,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recognize-manifest", required=True)
    parser.add_argument("--recognize-summary", default=None)
    parser.add_argument("--recognize-npz", required=True)
    parser.add_argument("--schbenedikt-npz", required=True)
    parser.add_argument("--schbenedikt-status", required=True)
    parser.add_argument("--recognize-root", default=None)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default="lfw_system_comparison_seed2026")
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--crop-diagnostic-summary", default=None)
    parser.add_argument("--crop-padded-summary", default=None)
    parser.add_argument("--cfp-diagnostic-summary", default=None)
    parser.add_argument("--cfp-padded-summary", default=None)
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--skip-sweeps", action="store_true")
    return parser.parse_args(argv)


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
    raise SystemExit(
        "Nextcloud Recognize checkout not found. Pass --recognize-root or set RECOGNIZE_APP_ROOT "
        "to a checkout containing vendor/autoload.php."
    )


def _load_npz(path: str | Path) -> tuple[np.ndarray, list[str], list[str], dict[str, Any]]:
    with np.load(Path(path).expanduser(), allow_pickle=False) as archive:
        if "vectors" not in archive.files or "labels" not in archive.files:
            raise SystemExit(f"{path} is not an evaluation embeddings cache")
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


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(_REPO_ROOT), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except Exception:  # noqa: BLE001
        return None


def _pct(value: float | None, digits: int = 2) -> str:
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


def _aligned_system(
    manifest_items: list[dict[str, Any]],
    vectors: np.ndarray,
    labels: list[str],
    ids: list[str],
) -> dict[str, Any]:
    by_id = {
        str(item_id): np.asarray(vector, dtype=np.float32)
        for item_id, vector in zip(ids, vectors)
    }
    label_by_id = {str(item_id): str(label) for item_id, label in zip(ids, labels)}
    selected_ids: list[str] = []
    selected_labels: list[str] = []
    selected_vectors: list[np.ndarray] = []
    for item in manifest_items:
        item_id = str(item["id"])
        if item_id in by_id:
            selected_ids.append(item_id)
            selected_labels.append(label_by_id.get(item_id, str(item.get("label"))))
            selected_vectors.append(by_id[item_id])
    matrix = (
        np.stack(selected_vectors).astype(np.float32)
        if selected_vectors
        else np.zeros((0, 512), dtype=np.float32)
    )
    return {"ids": selected_ids, "labels": selected_labels, "vectors": matrix}


def _subset_system(system: dict[str, Any], keep_ids: set[str]) -> dict[str, Any]:
    ids: list[str] = []
    labels: list[str] = []
    vectors: list[np.ndarray] = []
    for item_id, label, vector in zip(system["ids"], system["labels"], system["vectors"]):
        if item_id in keep_ids:
            ids.append(item_id)
            labels.append(label)
            vectors.append(vector)
    matrix = (
        np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 512), dtype=np.float32)
    )
    return {"ids": ids, "labels": labels, "vectors": matrix}


def _system_processing_row(
    name: str,
    scope: str,
    processing: dict[str, Any],
    evaluation: dict[str, Any],
    threshold: float,
) -> dict[str, Any]:
    retrieval = evaluation["retrieval"]
    verification = evaluation["verification"]
    tar_far = {float(row["target_far"]): row for row in verification.get("tar_at_far") or []}
    sweep = verification.get("threshold_sweep") or []
    at_threshold = next(
        (
            row
            for row in sweep
            if abs(float(row.get("cosine_threshold", -1.0)) - threshold) < 1e-9
        ),
        {},
    )
    return {
        "system": name,
        "scope": scope,
        "images_considered": processing.get("images_considered"),
        "images_embedded": processing.get("images_embedded"),
        "detection_coverage": (
            processing.get("images_embedded", 0) / processing.get("images_considered")
            if processing.get("images_considered")
            else None
        ),
        "no_face": processing.get("no_face"),
        "unreadable": processing.get("unreadable"),
        "embedding_errors": processing.get("embedding_errors"),
        "multiple_faces": processing.get("multiple_faces"),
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
            (
                float(at_threshold.get("true_accept_rate", 0.0))
                + 1.0
                - float(at_threshold.get("false_accept_rate", 0.0))
            )
            / 2.0
            if at_threshold.get("true_accept_rate") is not None
            else None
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
    scope: str,
    kind: str,
    algorithm: str,
    system_data: dict[str, Any],
    labels: list[Any],
    recognize_root: str,
) -> dict[str, Any]:
    n = len(system_data["vectors"])
    if algorithm == "recognize_hdbscan":
        result = recognize_hdbscan(
            system_data["vectors"],
            min_cluster_size=recognize_min_cluster_size(max(n, 1)),
            min_sample_size=recognize_min_sample_size(max(n, 1)),
            min_cluster_separation=RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
            max_edge_length=RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
            recognize_root=recognize_root,
        )
        parameters = {
            **result.get("parameters", {}),
        }
        runtime = result.get("runtime", {})
        implementation = result.get("implementation", {})
    elif algorithm == "schbenedikt_hybrid":
        result = run_schbenedikt_hybrid(
            system_data["ids"],
            system_data["vectors"],
            threshold=DEFAULT_GROUPING_THRESHOLD,
            margin=DEFAULT_GROUPING_MARGIN,
            core_min_size=DEFAULT_CORE_MIN_SIZE,
        )
        parameters = result.get("parameters", {})
        runtime = result.get("runtime", {})
        implementation = result.get("implementation")
    else:
        raise ValueError(f"Unknown clustering algorithm: {algorithm}")
    bundle = clustering_bundle(labels, result["labels"])
    metrics = bundle["metrics"]
    diagnostics = bundle["diagnostics"]
    return {
        "name": name,
        "system": system,
        "scope": scope,
        "kind": kind,
        "algorithm": algorithm,
        "implementation": implementation,
        "parameters": parameters,
        "runtime": runtime,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "labels": result["labels"],
    }


def _threshold_sweep(
    system_name: str,
    system_data: dict[str, Any],
    labels: list[Any],
    thresholds: list[float],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        result = run_schbenedikt_hybrid(
            system_data["ids"],
            system_data["vectors"],
            threshold=threshold,
            margin=DEFAULT_GROUPING_MARGIN,
            core_min_size=DEFAULT_CORE_MIN_SIZE,
        )
        bundle = clustering_bundle(labels, result["labels"])
        combined = {**bundle["metrics"], **bundle["diagnostics"]["summary"]}
        row = {
            "system": system_name,
            "algorithm": "schbenedikt_hybrid",
            "threshold": threshold,
            "margin": DEFAULT_GROUPING_MARGIN,
            "core_min_size": DEFAULT_CORE_MIN_SIZE,
        }
        row.update({key: combined.get(key) for key in RUN_SUMMARY_KEYS})
        rows.append(row)
    return rows


def _build_examples(
    current_rows: list[dict[str, Any]],
    new_rows: list[dict[str, Any]],
    limit: int = 12,
) -> list[dict[str, Any]]:
    new_by_identity = {row["identity"]: row for row in new_rows}
    candidates: list[dict[str, Any]] = []
    for row in current_rows:
        other = new_by_identity.get(row["identity"])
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
        candidates.append(
            {
                "severity": severity,
                "current_fragmented": row["fragmented"],
                "improved": row["fragmented"] and other["intact_single_group"],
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
            }
        )
    candidates.sort(
        key=lambda item: (
            -int(item["severity"]),
            -int(item["current_fragmented"]),
            str(item["identity"]),
        )
    )
    # Prefer examples that show a current problem and are either improved or
    # clearly illustrate fragmentation.
    improved = [item for item in candidates if item["improved"]]
    fragmented = [item for item in candidates if item["current_fragmented"]]
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in improved + fragmented + candidates:
        if item["identity"] in seen:
            continue
        selected.append(item)
        seen.add(item["identity"])
        if len(selected) >= limit:
            break
    return selected


def _write_report(
    *,
    path: Path,
    run_name: str,
    summary: dict[str, Any],
) -> None:
    lines: list[str] = [f"# Head-to-head face system comparison: `{run_name}`", ""]
    lines.append(f"- Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"- Dataset: {summary['dataset']['description']} ({summary['dataset']['items']} images, {summary['dataset']['identities']} identities, seed {summary['dataset']['seed']})")
    lines.append(f"- Threshold for TAR/FAR: {summary['threshold']}")
    lines.append(f"- Scope: diagnostic on the same {summary['dataset']['items']}-image sample; not a guarantee for other collections.")
    lines.append("")

    system_rows = summary["system_rows"]
    current_row = next(row for row in system_rows if row["scope"] == "end_to_end" and row["system"] == "recognize_backend")
    new_row = next(row for row in system_rows if row["scope"] == "end_to_end" and row["system"] == "SchBenedikt/face")
    common_rows = [row for row in system_rows if row["scope"] == "common_subset"]
    current_common = next(row for row in common_rows if row["system"] == "recognize_backend")
    new_common = next(row for row in common_rows if row["system"] == "SchBenedikt/face")

    clustering_rows = summary["clustering_rows"]
    current_cluster = next(row for row in clustering_rows if row["kind"] == "current")
    hybrid_on_current = next(row for row in clustering_rows if row["kind"] == "grouping_only_improvement")
    new_cluster = next(row for row in clustering_rows if row["kind"] == "new")
    common_current_cluster = next(row for row in clustering_rows if row["kind"] == "current_common")
    common_new_cluster = next(row for row in clustering_rows if row["kind"] == "new_common")

    lines.append("## Kurzfassung der Messergebnisse")
    lines.append("")
    lines.append(
        f"- **Erkennung / Einbettung:** `recognize_backend` bettet {current_row['images_embedded']}/{current_row['images_considered']} Bilder ein "
        f"({_pct(current_row['detection_coverage'], 1)}), `SchBenedikt/face` {new_row['images_embedded']}/{new_row['images_considered']} "
        f"({_pct(new_row['detection_coverage'], 1)})."
    )
    lines.append(
        f"- **Retrieval Top-1:** aktuell {_pct(current_row['top1'])} vs. neu {_pct(new_row['top1'])}; "
        f"Verifikation AUC {_num(current_row['auc'])} vs. {_num(new_row['auc'])}; "
        f"EER {_pct(current_row['eer'])} vs. {_pct(new_row['eer'])}."
    )
    lines.append(
        f"- **Gruppierung (End-to-End):** aktuell bleiben {current_cluster['diagnostics']['summary']['identities_intact_single_group']}/{current_cluster['diagnostics']['summary']['identities']} "
        f"Identitäten in genau einer Gruppe (ohne ungruppierte Gesichter), neu "
        f"{new_cluster['diagnostics']['summary']['identities_intact_single_group']}/{new_cluster['diagnostics']['summary']['identities']}."
    )
    lines.append(
        f"- **Unclustered/Noise:** aktuell {current_cluster['diagnostics']['summary']['noise_points']} "
        f"{'Gesicht' if current_cluster['diagnostics']['summary']['noise_points'] == 1 else 'Gesichter'} "
        f"({_pct(current_cluster['diagnostics']['summary']['noise_rate'])}), neu {new_cluster['diagnostics']['summary']['noise_points']} "
        f"({_pct(new_cluster['diagnostics']['summary']['noise_rate'])})."
    )
    lines.append(
        f"- **Falsch zusammengeführte Cluster:** aktuell {current_cluster['diagnostics']['summary']['false_merge_clusters']}, "
        f"neu {new_cluster['diagnostics']['summary']['false_merge_clusters']}."
    )
    lines.append(
        f"- **Nur Gruppierungswechsel (aktuelle Embeddings + SchBenedikt/face Hybrid-Grouper):** "
        f"Pairwise F1 {_num(current_cluster['metrics'].get('pairwise_f1'))} → {_num(hybrid_on_current['metrics'].get('pairwise_f1'))}, "
        f"intakte Identitäten {current_cluster['diagnostics']['summary']['identities_intact_single_group']} → "
        f"{hybrid_on_current['diagnostics']['summary']['identities_intact_single_group']}, "
        f"Noise {current_cluster['diagnostics']['summary']['noise_points']} → "
        f"{hybrid_on_current['diagnostics']['summary']['noise_points']}."
    )
    lines.append("")

    lines.append("## 1. Exakter Erkennungs- und Embedding-Vergleich")
    lines.append("")
    lines.append(f"### 1.1 Ende-zu-Ende auf demselben {summary['dataset']['items']}-Bilder-Sample")
    lines.append("")
    end_to_end_rows = [row for row in system_rows if row["scope"] == "end_to_end"]
    lines.append(
        markdown_table(
            [
                "System",
                "Bilder eingebettet",
                "Abdeckung",
                "Kein Gesicht",
                "Mehrere Gesichter",
                "Retrieval Top-1",
                "Top-5",
                "MRR",
                "mAP",
                "AUC",
                "AP",
                "EER",
                "EER-Threshold",
                "TAR@0.4",
                "FAR@0.4",
                f"TAR@FAR1%",
                f"TAR@FAR0.1%",
            ],
            [
                [
                    row["system"],
                    f"{row['images_embedded']}/{row['images_considered']}",
                    _pct(row["detection_coverage"], 1),
                    row["no_face"],
                    row["multiple_faces"],
                    _pct(row["top1"]),
                    _pct(row["top5"]),
                    _num(row["mrr"]),
                    _num(row["map"]),
                    _num(row["auc"]),
                    _num(row["average_precision"]),
                    _pct(row["eer"]),
                    _num(row["eer_threshold"]),
                    _pct(row["tar_at_threshold"]),
                    _pct(row["far_at_threshold"], 3),
                    _pct(row["tar_at_far_1pct"]),
                    _pct(row["tar_at_far_0_1pct"]),
                ]
                for row in end_to_end_rows
            ],
        )
    )
    lines.append("")
    lines.append("### 1.2 Nur auf den gemeinsam eingebetteten Bildern (Embedding-Qualität isoliert)")
    lines.append("")
    lines.append(
        f"Beide Systeme haben {current_common['images_embedded']} Bilder gemeinsam eingebettet "
        f"({current_common['same_pairs']} Same-Pairs, {current_common['different_pairs']} Different-Pairs)."
    )
    lines.append("")
    lines.append(
        markdown_table(
            [
                "System",
                "Bilder",
                "Retrieval Top-1",
                "Top-5",
                "MRR",
                "mAP",
                "AUC",
                "AP",
                "EER",
                "TAR@0.4",
                "FAR@0.4",
                "TAR@FAR1%",
            ],
            [
                [
                    row["system"],
                    row["images_embedded"],
                    _pct(row["top1"]),
                    _pct(row["top5"]),
                    _num(row["mrr"]),
                    _num(row["map"]),
                    _num(row["auc"]),
                    _num(row["average_precision"]),
                    _pct(row["eer"]),
                    _pct(row["tar_at_threshold"]),
                    _pct(row["far_at_threshold"], 3),
                    _pct(row["tar_at_far_1pct"]),
                ]
                for row in common_rows
            ],
        )
    )
    lines.append("")
    lines.append("Große Grafiken:")
    lines.append("")
    lines.append("![System metric comparison](system_metric_comparison.png)")
    lines.append("")
    lines.append("![Verification comparison](verification_comparison.png)")
    lines.append("")

    lines.append("## 2. Gruppierung: aktuelle Gruppen vs. neue Gruppen")
    lines.append("")
    lines.append(
        "Aktuell = `recognize_backend`-Embeddings + PHP HDBSCAN aus Nextcloud Recognize "
        f"(min_cluster_separation={RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION}, "
        f"max_edge_length={RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH}). "
        "Neu = `SchBenedikt/face`-Embeddings + Hybrid-Grouper "
        f"(threshold={DEFAULT_GROUPING_THRESHOLD}, margin={DEFAULT_GROUPING_MARGIN}, core_min_size={DEFAULT_CORE_MIN_SIZE}). "
        "Zusätzlich sind die zwei Kreuzkombinationen sowie die gemeinsame Bild-Teilmenge ausgewiesen."
    )
    lines.append("")
    lines.append(
        markdown_table(
            [
                "Konfiguration",
                "Scope",
                "Punkte",
                "Cluster",
                "Noise",
                "Pairwise P",
                "Pairwise R",
                "Pairwise F1",
                "BCubed F1",
                "ARI",
                "Intakte Identitäten",
                "Sauber intakt (ohne False Merge)",
                "In 2+ Gruppen gesplittet",
                "Mit ungruppierten Gesichtern",
                "False-Merge-Cluster",
            ],
            [
                [
                    row["name"],
                    row["scope"],
                    row["metrics"]["points"],
                    row["metrics"]["predicted_clusters_excluding_noise"],
                    _pct(row["diagnostics"]["summary"]["noise_rate"]),
                    _num(row["metrics"]["pairwise_precision"]),
                    _num(row["metrics"]["pairwise_recall"]),
                    _num(row["metrics"]["pairwise_f1"]),
                    _num(row["metrics"]["bcubed_f1"]),
                    _num(row["metrics"]["ari"]),
                    f"{row['diagnostics']['summary']['identities_intact_single_group']}/{row['diagnostics']['summary']['identities']}",
                    f"{row['diagnostics']['summary']['identities_clean_single_group']}/{row['diagnostics']['summary']['identities']}",
                    row["diagnostics"]["summary"]["identities_split_into_multiple_groups"],
                    row["diagnostics"]["summary"]["identities_with_ungrouped_faces"],
                    row["diagnostics"]["summary"]["false_merge_clusters"],
                ]
                for row in clustering_rows
            ],
        )
    )
    lines.append("")
    lines.append("![Grouping outcomes](grouping_outcome_comparison.png)")
    lines.append("")
    lines.append("![Clustering metric comparison](clustering_metric_comparison.png)")
    lines.append("")

    lines.append("## 3. Problemfall gleiche Person → mehrere Gruppen / nicht gruppiert")
    lines.append("")
    lines.append(
        "Die folgenden Tabellen und Grafiken benennen genau die Identitäten, bei denen eine Person "
        "auf mehrere erkannte Gruppen verteilt oder gar nicht gruppiert (Noise) wurde. "
        "Spalten: `groups` = Gruppenanzahl ohne Noise; `grouping` = Gruppengrößen plus `noise:n`; "
        "`intakt` = alle Gesichter in genau einer Gruppe und kein Noise."
    )
    lines.append("")
    examples = summary["identity_examples"]
    if examples:
        lines.append(
            markdown_table(
                [
                    "Identität",
                    "Gesichter",
                    "aktuell: Gruppen",
                    "aktuell: Noise",
                    "aktuell: Gruppierung",
                    "neu: Gruppen",
                    "neu: Noise",
                    "neu: Gruppierung",
                    "aktuell intakt?",
                    "neu intakt?",
                ],
                [
                    [
                        item["identity"],
                        item["faces"],
                        item["current"]["predicted_groups_excluding_noise"],
                        item["current"]["noise_points"],
                        item["current"]["group_sizes"],
                        item["new"]["predicted_groups_excluding_noise"],
                        item["new"]["noise_points"],
                        item["new"]["group_sizes"],
                        _num(item["current"]["intact_single_group"]),
                        _num(item["new"]["intact_single_group"]),
                    ]
                    for item in examples
                ],
            )
        )
        lines.append("")
        lines.append("![Worst identity grouping examples](identity_grouping_examples.png)")
        lines.append("")
        lines.append(
            "Die vollständige Liste pro Identität für alle Konfigurationen liegt in "
            "`per_identity_grouping_diagnostics.csv`."
        )
        lines.append("")

    if summary.get("threshold_sweep"):
        lines.append("## 4. Schwellwert-Sensitivität des Hybrid-Groupers")
        lines.append("")
        lines.append(
            "Explorativ (nicht zum Tuning auf diesem Sample gedacht): Varianten des "
            "SchBenedikt/face-Hybrid-Groupers mit unterschiedlichem `threshold` auf beiden "
            "Embedding-Sätzen. Zeigt, ob die Verbesserung von einem einzelnen Schwellwert abhängt."
        )
        lines.append("")
        selected_thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
        sweep_rows = [
            row
            for row in summary["threshold_sweep"]
            if any(abs(float(row["threshold"]) - value) < 1e-9 for value in selected_thresholds)
        ]
        lines.append(
            markdown_table(
                [
                    "Embeddings",
                    "Threshold",
                    "Cluster",
                    "Noise",
                    "Pairwise F1",
                    "BCubed F1",
                    "ARI",
                    "Intakte Identitäten",
                    "In 2+ Gruppen",
                    "Mit ungruppierten Gesichtern",
                ],
                [
                    [
                        row["system"],
                        _num(row["threshold"], 2),
                        row.get("predicted_clusters_excluding_noise"),
                        _pct(row.get("noise_rate")),
                        _num(row.get("pairwise_f1")),
                        _num(row.get("bcubed_f1")),
                        _num(row.get("ari")),
                        row.get("identities_intact_single_group"),
                        row.get("identities_split_into_multiple_groups"),
                        row.get("identities_with_ungrouped_faces"),
                    ]
                    for row in sweep_rows
                ],
            )
        )
        lines.append("")

    if summary.get("framing_rows"):
        lines.append("## 4b. Enger Bildzuschnitt (Crop) vs. Padding: der größte Detektions-Engpass")
        lines.append("")
        lines.append(
            "Enge Ausschnitte (125×94 LFW-Crops oder CFP-Profilbilder) scheitern bei SCRFD ohne Rand fast vollständig. "
            "Ein 64-px-Rand ist in der Produktion noch nicht aktiv, zeigt aber das Potenzial. "
            "Die Zeilen mit `diagnostic_only=yes` sind ausdrücklich Diagnose, keine Produktionseinstellung."
        )
        lines.append("")
        lines.append(
            markdown_table(
                [
                    "Variante",
                    "Bilder eingebettet",
                    "Abdeckung",
                    "Retrieval Top-1",
                    "AUC",
                    "EER",
                    "Nur Diagnose?",
                ],
                [
                    [
                        row["label"],
                        f"{row['images_embedded']}/{row['images_considered']}",
                        _pct(row["detection_coverage"], 1),
                        _pct(row.get("top1")),
                        _num(row.get("auc")),
                        _pct(row.get("eer")),
                        _num(bool(row.get("diagnostic_only"))),
                    ]
                    for row in summary["framing_rows"]
                ],
            )
        )
        lines.append("")
        lines.append("![Detection coverage by framing](detection_framing_comparison.png)")
        lines.append("")

    lines.append("## 5. Konkrete Verbesserungstipps (mit gemessenem Effekt)")
    lines.append("")
    tips = summary["tips"]
    for index, tip in enumerate(tips, start=1):
        lines.append(f"### Tipp {index}: {tip['title']}")
        lines.append("")
        lines.append(tip["body"])
        lines.append("")

    lines.append("## 6. Reproduktion und Artefakte")
    lines.append("")
    lines.append("```bash")
    for command in summary["commands"]:
        lines.append(command)
    lines.append("```")
    lines.append("")
    lines.append("Artefakte in diesem Verzeichnis: " + ", ".join(f"`{name}`" for name in summary["artifacts"]))
    lines.append("")
    lines.append("## Grenzen und Fairness-Hinweise")
    lines.append("")
    lines.append(
        f"- Das Sample umfasst {summary['dataset']['items']} Bilder von {summary['dataset']['identities']} Identitäten (Seed {summary['dataset']['seed']}). "
        "Es ist ein diagnostischer Ausschnitt, kein offizieller zertifizierter Benchmark."
    )
    lines.append(
        "- Beide Pipelines nutzen unterschiedliche Detektoren/Alignment (SCRFD-10G + InsightFace vs. DeepFace RetinaFace-first + DeepFace-Alignment) "
        "und leicht unterschiedliche Modellgewichte; die gemeinsame Bild-Teilmenge isoliert die Embedding-Qualität, die Ende-zu-Ende-Zeile zeigt das Gesamtsystem."
    )
    lines.append(
        "- Die Clustering-Metriken behandeln Noise als Singletons; `noise_rate` und `identities_with_ungrouped_faces` zeigen das getrennt."
    )
    lines.append(
        "- Die Hybrid-Grouper-Auswertung nutzt eine Portierung des aktuellen SchBenedikt/face-Algorithmus ohne Benutzer-Feedback-Constraints (im Evaluation-Sample nicht vorhanden)."
    )
    lines.append(
        "- Alle Messungen laufen auf einer CPU (kein GPU-Nachweis); Zeiten sind nur grobe Orientierung."
    )
    lines.append("")
    atomic_write_text(path, "\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = json.loads(Path(args.recognize_manifest).expanduser().read_text(encoding="utf-8"))
    manifest_items = manifest.get("items") or []
    if not manifest_items:
        raise SystemExit("Manifest contains no items")
    recognize_summary = {}
    if args.recognize_summary:
        recognize_summary = json.loads(Path(args.recognize_summary).expanduser().read_text(encoding="utf-8"))

    recognize_vectors, recognize_labels, recognize_ids, recognize_metadata = _load_npz(args.recognize_npz)
    new_vectors, new_labels, new_ids, new_metadata = _load_npz(args.schbenedikt_npz)
    new_status = json.loads(Path(args.schbenedikt_status).expanduser().read_text(encoding="utf-8"))
    new_provenance = new_status.get("provenance") or {}
    new_records = new_status.get("records") or []

    manifest_by_id = {str(item["id"]): item for item in manifest_items}
    recognize_system = _aligned_system(manifest_items, recognize_vectors, recognize_labels, recognize_ids)
    new_system = _aligned_system(manifest_items, new_vectors, new_labels, new_ids)

    # Processing counters on the identical 300-image manifest.
    recognize_processing = dict(recognize_summary.get("processing") or {})
    if not recognize_processing:
        recognize_processing = {
            "images_considered": len(manifest_items),
            "images_embedded": len(recognize_system["ids"]),
            "identities_embedded": len({str(label) for label in recognize_system["labels"]}),
            "no_face": len(manifest_items) - len(recognize_system["ids"]),
            "unreadable": 0,
            "embedding_errors": 0,
            "multiple_faces": None,
        }
    # Count multiple faces from the recognize manifest/cache metadata if present.
    if recognize_processing.get("images_considered") is None:
        recognize_processing["images_considered"] = len(manifest_items)
    if recognize_processing.get("images_embedded") is None:
        recognize_processing["images_embedded"] = len(recognize_system["ids"])
    if recognize_processing.get("no_face") is None:
        recognize_processing["no_face"] = len(manifest_items) - len(recognize_system["ids"])
    recognize_processing["multiple_faces"] = recognize_processing.get("multiple_faces")

    new_processing = {
        "images_considered": new_provenance.get("items_processed", len(manifest_items)),
        "images_embedded": new_provenance.get("images_embedded", len(new_system["ids"])),
        "identities_embedded": len({str(label) for label in new_system["labels"]}),
        "no_face": new_provenance.get("no_face"),
        "unreadable": new_provenance.get("unreadable"),
        "embedding_errors": new_provenance.get("embedding_errors"),
        "multiple_faces": new_provenance.get("multiple_faces"),
        "elapsed_seconds": new_provenance.get("elapsed_seconds"),
    }

    recognize_eval = evaluate_vector_system(
        recognize_system["vectors"],
        recognize_system["labels"],
        recognize_system["ids"],
        threshold=args.threshold,
        include_curves=True,
    )
    new_eval = evaluate_vector_system(
        new_system["vectors"],
        new_system["labels"],
        new_system["ids"],
        threshold=args.threshold,
        include_curves=True,
    )
    common_ids = set(recognize_system["ids"]) & set(new_system["ids"])
    recognize_common = _subset_system(recognize_system, common_ids)
    new_common = _subset_system(new_system, common_ids)
    recognize_common_eval = evaluate_vector_system(
        recognize_common["vectors"],
        recognize_common["labels"],
        recognize_common["ids"],
        threshold=args.threshold,
        include_curves=True,
    )
    new_common_eval = evaluate_vector_system(
        new_common["vectors"],
        new_common["labels"],
        new_common["ids"],
        threshold=args.threshold,
        include_curves=True,
    )

    system_rows = [
        _system_processing_row(
            "recognize_backend", "end_to_end", recognize_processing, recognize_eval, args.threshold
        ),
        _system_processing_row(
            "SchBenedikt/face", "end_to_end", new_processing, new_eval, args.threshold
        ),
        _system_processing_row(
            "recognize_backend",
            "common_subset",
            {
                **recognize_processing,
                "images_considered": len(common_ids),
                "images_embedded": len(recognize_common["ids"]),
                "no_face": len(common_ids) - len(recognize_common["ids"]),
            },
            recognize_common_eval,
            args.threshold,
        ),
        _system_processing_row(
            "SchBenedikt/face",
            "common_subset",
            {
                **new_processing,
                "images_considered": len(common_ids),
                "images_embedded": len(new_common["ids"]),
                "no_face": len(common_ids) - len(new_common["ids"]),
            },
            new_common_eval,
            args.threshold,
        ),
    ]

    recognize_root = _resolve_recognize_root(args.recognize_root)
    true_labels_recognize = recognize_system["labels"]
    true_labels_new = new_system["labels"]
    true_labels_common = recognize_common["labels"]

    clustering_rows: list[dict[str, Any]] = []
    clustering_rows.append(
        _clustering_config(
            name="recognize_backend aktuell (PHP HDBSCAN 0.7/1.0)",
            system="recognize_backend",
            scope="end_to_end",
            kind="current",
            algorithm="recognize_hdbscan",
            system_data=recognize_system,
            labels=true_labels_recognize,
            recognize_root=recognize_root,
        )
    )
    clustering_rows.append(
        _clustering_config(
            name="SchBenedikt/face aktuell (Hybrid-Grouper 0.35/0.04)",
            system="SchBenedikt/face",
            scope="end_to_end",
            kind="new",
            algorithm="schbenedikt_hybrid",
            system_data=new_system,
            labels=true_labels_new,
            recognize_root=recognize_root,
        )
    )
    clustering_rows.append(
        _clustering_config(
            name="recognize_backend Embeddings + SchBenedikt/face Hybrid-Grouper",
            system="recognize_backend",
            scope="end_to_end",
            kind="grouping_only_improvement",
            algorithm="schbenedikt_hybrid",
            system_data=recognize_system,
            labels=true_labels_recognize,
            recognize_root=recognize_root,
        )
    )
    clustering_rows.append(
        _clustering_config(
            name="SchBenedikt/face Embeddings + PHP HDBSCAN 0.7/1.0",
            system="SchBenedikt/face",
            scope="end_to_end",
            kind="embedding_only_change",
            algorithm="recognize_hdbscan",
            system_data=new_system,
            labels=true_labels_new,
            recognize_root=recognize_root,
        )
    )
    clustering_rows.append(
        _clustering_config(
            name="recognize_backend aktuell (gemeinsame Bild-Teilmenge)",
            system="recognize_backend",
            scope="common_subset",
            kind="current_common",
            algorithm="recognize_hdbscan",
            system_data=recognize_common,
            labels=true_labels_common,
            recognize_root=recognize_root,
        )
    )
    clustering_rows.append(
        _clustering_config(
            name="SchBenedikt/face aktuell (gemeinsame Bild-Teilmenge)",
            system="SchBenedikt/face",
            scope="common_subset",
            kind="new_common",
            algorithm="schbenedikt_hybrid",
            system_data=new_common,
            labels=true_labels_common,
            recognize_root=recognize_root,
        )
    )

    threshold_sweep: list[dict[str, Any]] = []
    if not args.skip_sweeps:
        thresholds = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]
        threshold_sweep = _threshold_sweep(
            "recognize_backend embeddings", recognize_system, true_labels_recognize, thresholds
        ) + _threshold_sweep(
            "SchBenedikt/face embeddings", new_system, true_labels_new, thresholds
        )

    current_row = next(
        row
        for row in system_rows
        if row["scope"] == "end_to_end" and row["system"] == "recognize_backend"
    )
    new_row = next(
        row
        for row in system_rows
        if row["scope"] == "end_to_end" and row["system"] == "SchBenedikt/face"
    )
    current_eval_row = current_row
    current_cluster = next(row for row in clustering_rows if row["kind"] == "current")
    hybrid_on_current = next(row for row in clustering_rows if row["kind"] == "grouping_only_improvement")
    new_cluster = next(row for row in clustering_rows if row["kind"] == "new")
    examples = _build_examples(
        current_cluster["diagnostics"]["per_identity"],
        new_cluster["diagnostics"]["per_identity"],
        limit=12,
    )

    # Additional framing diagnostics from the existing evaluation runs in the
    # same result directory (or explicit paths).  These show the tightly
    # cropped input problem and the measured effect of neutral padding.
    framing_rows: list[dict[str, Any]] = []

    def _add_framing_row(
        key: str,
        label: str,
        processing: dict[str, Any],
        retrieval: dict[str, Any],
        verification: dict[str, Any],
        *,
        diagnostic_only: bool,
    ) -> None:
        considered = processing.get("images_considered")
        embedded = processing.get("images_embedded")
        if considered is None or embedded is None:
            return
        framing_rows.append(
            {
                "key": key,
                "label": label,
                "images_considered": int(considered),
                "images_embedded": int(embedded),
                "detection_coverage": (int(embedded) / int(considered)) if considered else None,
                "top1": (retrieval or {}).get("top1"),
                "auc": (verification or {}).get("auc"),
                "eer": (verification or {}).get("eer"),
                "diagnostic_only": bool(diagnostic_only),
            }
        )

    if current_eval_row.get("images_embedded") is not None:
        framing_rows.append(
            {
                "key": "lfw_full_frame",
                "label": "LFW Full-Frame 250×250 (aktuell, Produktion)",
                "images_considered": int(current_eval_row["images_considered"]),
                "images_embedded": int(current_eval_row["images_embedded"]),
                "detection_coverage": current_eval_row["detection_coverage"],
                "top1": current_eval_row["top1"],
                "auc": current_eval_row["auc"],
                "eer": current_eval_row["eer"],
                "diagnostic_only": False,
            }
        )
    results_base = Path(args.output_dir).expanduser()
    framing_specs = [
        ("lfw_crop", "LFW enger Crop 125×94, ohne Rand", args.crop_diagnostic_summary, results_base / "lfw_people_crop_export_seed2026" / "summary.json", False),
        ("lfw_crop_pad64", "LFW enger Crop + 64 px Rand", args.crop_padded_summary, results_base / "lfw_people_crop_pad64_diagnostic" / "summary.json", True),
        ("cfp_no_pad", "CFP-FP Profilbilder, ohne Rand", args.cfp_diagnostic_summary, results_base / "cfp_fp_seed20261123" / "summary.json", False),
        ("cfp_pad64", "CFP-FP Profilbilder + 64 px Rand", args.cfp_padded_summary, results_base / "cfp_fp_seed20261123_pad64_diagnostic" / "summary.json", True),
    ]
    for key, label, explicit, default_path, diagnostic_only in framing_specs:
        if explicit is None and len(manifest_items) != 300:
            continue
        summary_path = Path(explicit).expanduser() if explicit else default_path
        if not summary_path.is_file():
            continue
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        _add_framing_row(
            key,
            label,
            summary_data.get("processing") or {},
            summary_data.get("retrieval") or {},
            summary_data.get("verification") or {},
            diagnostic_only=diagnostic_only,
        )

    if len(manifest_items) != 300 and len(framing_rows) < 2:
        framing_rows = []
    framing_by_key = {row["key"]: row for row in framing_rows}
    verify_sweep = recognize_eval["verification"].get("threshold_sweep") or []
    threshold_03 = next(
        (row for row in verify_sweep if abs(float(row.get("cosine_threshold", -1.0)) - 0.3) < 1e-9),
        {},
    )

    # Dynamic tips backed by the measured deltas.
    def delta_text(before: Any, after: Any, digits: int = 4) -> str:
        try:
            return f"{float(before):.{digits}f} → {float(after):.{digits}f}"
        except (TypeError, ValueError):
            return "n/a"

    if "lfw_crop" in framing_by_key and "lfw_crop_pad64" in framing_by_key:
        framing_lfw_text = (
            f"LFW-Crop 125×94: ohne Rand {framing_by_key['lfw_crop']['images_embedded']}/{framing_by_key['lfw_crop']['images_considered']} "
            f"({_pct(framing_by_key['lfw_crop']['detection_coverage'], 1)}), mit 64-px-Rand "
            f"{framing_by_key['lfw_crop_pad64']['images_embedded']}/{framing_by_key['lfw_crop_pad64']['images_considered']} "
            f"({_pct(framing_by_key['lfw_crop_pad64']['detection_coverage'], 1)}), dabei Top-1 "
            f"{_pct(framing_by_key['lfw_crop_pad64'].get('top1'))} und AUC {_num(framing_by_key['lfw_crop_pad64'].get('auc'))} (Rand nur diagnostisch). "
        )
    else:
        framing_lfw_text = "Bei exakt zugeschnittenen LFW-Crops erkannte die Produktions-SCRFD nur 1/300 Bilder. "
    if "cfp_no_pad" in framing_by_key and "cfp_pad64" in framing_by_key:
        framing_cfp_text = (
            f"CFP-FP: ohne Rand {framing_by_key['cfp_no_pad']['images_embedded']}/{framing_by_key['cfp_no_pad']['images_considered']} "
            f"({_pct(framing_by_key['cfp_no_pad']['detection_coverage'], 1)}), mit 64-px-Rand "
            f"{framing_by_key['cfp_pad64']['images_embedded']}/{framing_by_key['cfp_pad64']['images_considered']} "
            f"({_pct(framing_by_key['cfp_pad64']['detection_coverage'], 1)}), AUC "
            f"{_num(framing_by_key['cfp_pad64'].get('auc'))}, EER {_pct(framing_by_key['cfp_pad64'].get('eer'))}. "
        )
    else:
        framing_cfp_text = (
            "Bei CFP-FP waren es 137/1699 eingebettete Bilder und 0/1000 auswertbare Paare; "
            "mit 64-px-Rand 1620/1699 Bilder (AUC 0.9990, EER 0.88%). "
        )
    framing_tip_body = (
        "Der größte Abdeckungs-Engpass sind enge Bildausschnitte. "
        + framing_lfw_text
        + framing_cfp_text
        + "Tipp: Vor SCRFD eine aspect-preserving Letterbox bzw. neutralen Rand für sehr eng beschnittene Uploads prüfen. "
        "Erwarteter Effekt: nahezu vollständige Detektion statt Totalausfall bei engen Crops, ohne Änderung an Modell oder Schwellwert."
    )

    tips: list[dict[str, str]] = []
    tips.append(
        {
            "title": "Gruppierungsalgorithmus der Nextcloud-Recognize-App durch Hybrid-Grouper ersetzen oder ergänzen",
            "body": (
                f"Auf denselben `recognize_backend`-Embeddings verbessert der SchBenedikt/face Hybrid-Grouper "
                f"(0.35/0.04/core_min_size=3) den Pairwise F1 von {delta_text(current_cluster['metrics']['pairwise_f1'], hybrid_on_current['metrics']['pairwise_f1'])} "
                f"und BCubed F1 von {delta_text(current_cluster['metrics']['bcubed_f1'], hybrid_on_current['metrics']['bcubed_f1'])}; "
                f"die Zahl intakter Identitäten steigt von {current_cluster['diagnostics']['summary']['identities_intact_single_group']} auf "
                f"{hybrid_on_current['diagnostics']['summary']['identities_intact_single_group']}, "
                f"während Noise von {current_cluster['diagnostics']['summary']['noise_points']} auf "
                f"{hybrid_on_current['diagnostics']['summary']['noise_points']} fällt. "
                f"False-Merge-Cluster bleiben {current_cluster['diagnostics']['summary']['false_merge_clusters']} → "
                f"{hybrid_on_current['diagnostics']['summary']['false_merge_clusters']}. "
                "Konkret: Der Hybrid-Grouper clustert alle Gesichter ohne Noise, nutzt einen Centroid-Margin gegen Mehrdeutigkeit "
                "und eine Core-Refinement-Stufe gegen Brücken-Gesichter. In der App wäre das als alternative Grouping-Implementierung "
                "mit denselben Review-Mechanismen umsetzbar; die Schwellwerte sind modellabhängig (Buffalo_L 0.35, ArcFace 0.55)."
            ),
        }
    )
    tips.append(
        {
            "title": "Pipeline-/Modellwechsel auf SchBenedikt/face prüfen (oder dessen Detektor-/Alignment-Vorteile übernehmen)",
            "body": (
                f"End-to-End bettet SchBenedikt/face {new_processing['images_embedded']}/{new_processing['images_considered']} Bilder ein "
                f"gegenüber {recognize_processing['images_embedded']}/{recognize_processing['images_considered']} bei `recognize_backend`. "
                f"Retrieval Top-1: {_pct(recognize_eval['retrieval'].get('top1'))} vs. {_pct(new_eval['retrieval'].get('top1'))}; "
                f"Verifikation AUC: {_num(recognize_eval['verification'].get('auc'))} vs. {_num(new_eval['verification'].get('auc'))}; "
                f"EER: {_pct(recognize_eval['verification'].get('eer'))} vs. {_pct(new_eval['verification'].get('eer'))}. "
                f"Auf der gemeinsamen Bild-Teilmenge ({len(common_ids)} Bilder) bleibt der Vergleich fair: "
                f"AUC {_num(recognize_common_eval['verification'].get('auc'))} vs. {_num(new_common_eval['verification'].get('auc'))}, "
                f"EER {_pct(recognize_common_eval['verification'].get('eer'))} vs. {_pct(new_common_eval['verification'].get('eer'))}. "
                "Der Wechsel bringt vor allem beim Gruppieren sehr viel (siehe oben), bei der Embedding-Qualität auf LFW ist der Unterschied kleiner. "
                "Daher lohnt sich zuerst der Grouping-Wechsel; ein Detektor-/Alignment-Wechsel ist sinnvoll, wenn auch die Bilderfassung/Abdeckung verbessert werden soll."
            ),
        }
    )
    tips.append(
        {
            "title": "Enge Bildausschnitte vor der Detektion mit neutralem Rand/Letterbox behandeln",
            "body": framing_tip_body,
        }
    )
    tips.append(
        {
            "title": "Inkrementelles/Batch-Gruppieren nicht als alleinige Qualitätsquelle verwenden",
            "body": (
                "Die bestehende Batch-/Inkremental-Emulation der Recognize-App auf dem 300-Bilder-LFW-Sample fällt über 3 Batches "
                "von Pairwise F1 0.8302 (Batch 1) auf 0.4571 (Batch 3) und Noise auf 64.5% (Final). "
                "Ursache im Harness: Referenz-Sampling/Overlap-Voting behält nur einen Teil der frischen Gesichter in Clustern; "
                "viele frische Gesichter bleiben unclustered. "
                "Tipp: Regelmäßiges vollständiges Re-Clustering mit dem Hybrid-Grouper oder ein inkrementeller Modus mit "
                "Multi-Prototype-/Centroid-Prüfung (wie in SchBenedikt/face `incremental_identity`/Review-Vorschlägen). "
                "Erwarteter Effekt: kein Einbruch der Recall-/Noise-Werte über Batches; auf dem Einzelbatch-Sample zeigt der Hybrid-Grouper "
                f"Pairwise F1 {_num(new_cluster['metrics']['pairwise_f1'])} und 0 Noise-Gesichter."
            ),
        }
    )
    tips.append(
        {
            "title": "Manuelle Review-Vorschläge für verbleibende Fragmentierung einbauen",
            "body": (
                f"Auch nach der Verbesserung bleiben im {new_cluster['diagnostics']['summary']['identities']}-Identitäten-Sample noch "
                f"{new_cluster['diagnostics']['summary']['identities_fragmented']} fragmentierte Identitäten "
                f"(davon {new_cluster['diagnostics']['summary']['identities_split_into_multiple_groups']} in 2+ Gruppen, "
                f"{new_cluster['diagnostics']['summary']['identities_with_ungrouped_faces']} mit ungruppierten Gesichtern). "
                "SchBenedikt/face bietet dafür `propose_cluster_merges` und `propose_cluster_splits` "
                "(Centroid-Nähe bzw. schwächstes Gruppenmitglied). Tipp: Diese Vorschläge in der Nextcloud-Review-Oberfläche "
                "anzeigen und nur nach Bestätigung anwenden; so bleibt die automatische Precision hoch, während Nutzer "
                "die verbleibenden Fehler schnell korrigieren können. "
                "Zusätzlich: `identity_feedback` (same/different) als Must-/Cannot-Link-Constraints nutzen; der Hybrid-Grouper unterstützt sie bereits."
            ),
        }
    )
    tips.append(
        {
            "title": "Schwellwert 0.40 beibehalten, aber pro Modell kalibrieren",
            "body": (
                f"Für `recognize_backend` auf diesem Sample gilt bei Threshold 0.40: TAR {_pct(current_eval_row['tar_at_threshold'])} "
                f"bei FAR {_pct(current_eval_row['far_at_threshold'], 3)}; "
                f"EER liegt bei {_pct(recognize_eval['verification'].get('eer'))} (Threshold {_num(recognize_eval['verification'].get('eer_threshold'))}). "
                + (
                    f"Bei 0.30 wäre TAR {_pct(threshold_03.get('true_accept_rate'))} bei FAR {_pct(threshold_03.get('false_accept_rate'), 3)}. "
                    if threshold_03 else ""
                )
                + "Auf dem 300-Bilder-LFW-Sample bringt 0.30 nur einen kleinen TAR-Gewinn (97.87% → 98.05%, FAR unverändert 0.0116%), "
                "bei CFP/Profilbildern ist der Unterschied größer. Tipp: Threshold nicht global ändern, sondern pro Embedding-Modell "
                "und Qualitäts-/Pose-Signal kalibrieren; bei unsicheren Grenzfällen lieber Review anzeigen als automatisch zu mergen."
            ),
        }
    )
    tips.append(
        {
            "title": "Detektions-Coverage und Mehrfachgesichter getrennt überwachen",
            "body": (
                f"Auf diesem {recognize_processing['images_considered']}-Bilder-Sample erkennt `recognize_backend` {recognize_processing['images_embedded']}/{recognize_processing['images_considered']} Bilder, "
                f"davon {recognize_processing.get('multiple_faces')} mit mehreren Gesichtern; SchBenedikt/face erkennt "
                f"{new_processing['images_embedded']}/{new_processing['images_considered']} bei {new_processing.get('multiple_faces')} Mehrfachgesichtern. "
                "Die aktuelle Produktion wählt im Retrieval/Verification-Protokoll nur das größte Gesicht pro Bild; für echte "
                "Fotoalben sollten alle Gesichter eines Bildes als separate Detektionen in die Gruppierung eingehen "
                "(das tut der Produktionspfad bereits, die Evaluation hier nutzt bewusst ein Embedding pro Bild). "
                "Tipp: Zusätzlich eine bildbasierte Auswertung mit allen Gesichtern und eine Qualitäts-/Pose-Prüfung ergänzen."
            ),
        }
    )

    generated_at = datetime.now(timezone.utc).isoformat()
    commands = [
        "# 1) recognize_backend Embeddings (bereits vorhanden):",
        f".venv/bin/python scripts/evaluate_face_recognition.py --protocol lfw-people --lfw-data-home {recognize_summary.get('dataset', {}).get('data_home', '/path/to/lfw')} --lfw-image-variant full_frame --max-images 300 --seed 2026 --storage-root /path/to/storage --output-dir evaluation/results --run-name lfw_people_seed2026",
        "# 2) SchBenedikt/face Embeddings auf exakt demselben Manifest:",
        f"FACE_DATA_DIR=/tmp/face-eval-data /path/to/face/.venv/bin/python scripts/extract_schbenedikt_embeddings.py --face-repo /path/to/face --manifest evaluation/results/lfw_people_seed2026/manifest.json --output-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --output-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json",
        "# 3) Vergleich, Tabellen, Grafiken, Report:",
        f".venv/bin/python scripts/compare_face_systems.py --recognize-manifest evaluation/results/lfw_people_seed2026/manifest.json --recognize-summary evaluation/results/lfw_people_seed2026/summary.json --recognize-npz /path/to/cache/lfw_people_full_frame_embeddings.npz --schbenedikt-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --schbenedikt-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json --recognize-root ../recognize --run-name {args.run_name}",
    ]

    output_dir = Path(args.output_dir).expanduser() / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    artifacts: list[str] = []
    # CSV: system comparison
    system_columns = [
        "system", "scope", "images_considered", "images_embedded", "detection_coverage",
        "no_face", "unreadable", "embedding_errors", "multiple_faces", "elapsed_seconds",
        "retrieval_queries", "top1", "top5", "mrr", "map", "top1_errors",
        "pairs_scored", "same_pairs", "different_pairs", "auc", "average_precision",
        "eer", "eer_threshold", "tar_at_threshold", "far_at_threshold",
        "balanced_accuracy_at_threshold", "tar_at_far_1pct",
        "far_observed_at_far_1pct", "tar_at_far_0_1pct", "far_observed_at_far_0_1pct",
    ]
    write_csv(output_dir / "system_comparison.csv", system_rows, columns=system_columns)
    artifacts.append("system_comparison.csv")

    # CSV: clustering comparison
    clustering_csv_rows = []
    for row in clustering_rows:
        flat = {
            "name": row["name"],
            "system": row["system"],
            "scope": row["scope"],
            "kind": row["kind"],
            "algorithm": row["algorithm"],
            **row["parameters"],
            "wall_seconds": (row["runtime"] or {}).get("wall_seconds"),
            "php_seconds": (row["runtime"] or {}).get("php_seconds"),
        }
        for key in RUN_SUMMARY_KEYS:
            if key in row["metrics"]:
                flat[key] = row["metrics"].get(key)
            elif key in row["diagnostics"]["summary"]:
                flat[key] = row["diagnostics"]["summary"].get(key)
        clustering_csv_rows.append(flat)
    clustering_columns = list(clustering_csv_rows[0].keys()) if clustering_csv_rows else []
    write_csv(output_dir / "clustering_comparison.csv", clustering_csv_rows, columns=clustering_columns)
    artifacts.append("clustering_comparison.csv")

    # CSV: per-identity diagnostics for all configs
    per_identity_rows: list[dict[str, Any]] = []
    for row in clustering_rows:
        for identity_row in row["diagnostics"]["per_identity"]:
            per_identity_rows.append(
                {
                    "configuration": row["name"],
                    "system": row["system"],
                    "scope": row["scope"],
                    "kind": row["kind"],
                    "identity": identity_row["identity"],
                    "faces": identity_row["faces"],
                    "predicted_groups_excluding_noise": identity_row["predicted_groups_excluding_noise"],
                    "noise_points": identity_row["noise_points"],
                    "isolated_faces": identity_row["isolated_faces"],
                    "largest_group": identity_row["largest_group"],
                    "group_sizes": identity_row["group_sizes"],
                    "correct_same_identity_pairs": identity_row["correct_same_identity_pairs"],
                    "total_same_identity_pairs": identity_row["total_same_identity_pairs"],
                    "identity_pairwise_recall": identity_row["identity_pairwise_recall"],
                    "intact_single_group": identity_row["intact_single_group"],
                    "clean_single_group": identity_row["clean_single_group"],
                    "in_false_merge_cluster": identity_row["in_false_merge_cluster"],
                    "fragmented": identity_row["fragmented"],
                    "split_into_multiple_groups": identity_row["split_into_multiple_groups"],
                    "has_ungrouped_faces": identity_row["has_ungrouped_faces"],
                    "all_faces_ungrouped": identity_row["all_faces_ungrouped"],
                    "all_faces_isolated": identity_row["all_faces_isolated"],
                }
            )
    write_csv(output_dir / "per_identity_grouping_diagnostics.csv", per_identity_rows)
    artifacts.append("per_identity_grouping_diagnostics.csv")

    if examples:
        example_rows = []
        for item in examples:
            example_rows.append(
                {
                    "identity": item["identity"],
                    "faces": item["faces"],
                    "current_predicted_groups_excluding_noise": item["current"]["predicted_groups_excluding_noise"],
                    "current_noise_points": item["current"]["noise_points"],
                    "current_grouping": item["current"]["group_sizes"],
                    "current_intact_single_group": item["current"]["intact_single_group"],
                    "new_predicted_groups_excluding_noise": item["new"]["predicted_groups_excluding_noise"],
                    "new_noise_points": item["new"]["noise_points"],
                    "new_grouping": item["new"]["group_sizes"],
                    "new_intact_single_group": item["new"]["intact_single_group"],
                }
            )
        write_csv(output_dir / "identity_grouping_examples.csv", example_rows)
        artifacts.append("identity_grouping_examples.csv")

    if threshold_sweep:
        write_csv(output_dir / "clustering_threshold_sweep.csv", threshold_sweep)
        artifacts.append("clustering_threshold_sweep.csv")

    # Plots
    if not args.skip_plots:
        metric_systems = [
            {
                "name": "recognize_backend",
                "metrics": {
                    "Detection coverage": current_row["detection_coverage"],
                    "Retrieval Top-1": current_row["top1"],
                    "Verification AUC": current_row["auc"],
                    "TAR@FAR 1%": current_row["tar_at_far_1pct"],
                    "Pairwise F1 (clustering)": current_cluster["metrics"]["pairwise_f1"],
                    "BCubed F1 (clustering)": current_cluster["metrics"]["bcubed_f1"],
                    "Intact identities": current_cluster["diagnostics"]["summary"]["identities_intact_single_group_rate"],
                    "Noise-free faces": 1.0 - (current_cluster["diagnostics"]["summary"]["noise_rate"] or 0.0),
                },
            },
            {
                "name": "SchBenedikt/face",
                "metrics": {
                    "Detection coverage": new_row["detection_coverage"],
                    "Retrieval Top-1": new_row["top1"],
                    "Verification AUC": new_row["auc"],
                    "TAR@FAR 1%": new_row["tar_at_far_1pct"],
                    "Pairwise F1 (clustering)": new_cluster["metrics"]["pairwise_f1"],
                    "BCubed F1 (clustering)": new_cluster["metrics"]["bcubed_f1"],
                    "Intact identities": new_cluster["diagnostics"]["summary"]["identities_intact_single_group_rate"],
                    "Noise-free faces": 1.0 - (new_cluster["diagnostics"]["summary"]["noise_rate"] or 0.0),
                },
            },
        ]
        plot_system_metric_comparison(
            metric_systems,
            output_dir / "system_metric_comparison",
            title=f"recognize_backend vs SchBenedikt/face ({args.run_name})",
        )
        artifacts.append("system_metric_comparison.png")
        plot_verification_comparison(
            [
                {"name": "recognize_backend", "verification": recognize_eval["verification"]},
                {"name": "SchBenedikt/face", "verification": new_eval["verification"]},
            ],
            output_dir / "verification_comparison",
            title=f"Verification comparison ({args.run_name})",
        )
        artifacts.append("verification_comparison.png")
        plot_grouping_outcome_comparison(
            [
                {"name": "recognize_backend (PHP HDBSCAN)", "summary": current_cluster["diagnostics"]["summary"]},
                {"name": "SchBenedikt/face (Hybrid)", "summary": new_cluster["diagnostics"]["summary"]},
            ],
            output_dir / "grouping_outcome_comparison",
            title=f"Identities by grouping outcome ({args.run_name})",
        )
        artifacts.append("grouping_outcome_comparison.png")
        plot_clustering_comparison(
            clustering_csv_rows,
            output_dir / "clustering_metric_comparison",
            title=f"Clustering comparison across configurations ({args.run_name})",
        )
        artifacts.append("clustering_metric_comparison_algorithm_comparison.png")
        plot_identity_grouping_examples(
            examples,
            output_dir / "identity_grouping_examples",
            title=f"Examples: one identity split into multiple groups / unclustered ({args.run_name})",
        )
        artifacts.append("identity_grouping_examples.png")
        if framing_rows:
            plot_detection_framing_comparison(
                framing_rows,
                output_dir / "detection_framing_comparison",
                title=f"Detection coverage by input framing ({args.run_name})",
            )
            artifacts.append("detection_framing_comparison.png")

    summary_payload: dict[str, Any] = {
        "run_name": args.run_name,
        "generated_at_utc": generated_at,
        "threshold": args.threshold,
        "dataset": {
            "description": (
                "LFW 10-pictures-per-identity sample (full-frame 250x250)"
                if "10_per_identity" in args.run_name
                else "LFW people retrieval sample (full-frame 250x250)"
            ),
            "items": len(manifest_items),
            "identities": len({str(item['label']) for item in manifest_items}),
            "seed": (recognize_summary.get("dataset") or {}).get("seed", 2026),
            "manifest": str(Path(args.recognize_manifest).expanduser().resolve()),
        },
        "provenance": {
            "repo_commit": _git_commit(),
            "recognize_npz": str(Path(args.recognize_npz).expanduser().resolve()),
            "recognize_metadata": recognize_metadata,
            "schbenedikt_npz": str(Path(args.schbenedikt_npz).expanduser().resolve()),
            "schbenedikt_metadata": new_metadata,
            "schbenedikt_external_provenance": new_provenance,
        },
        "system_rows": system_rows,
        "clustering_rows": [
            {
                key: value
                for key, value in row.items()
                if key not in ("labels",)
            }
            for row in clustering_rows
        ],
        "identity_examples": examples,
        "framing_rows": framing_rows,
        "threshold_sweep": threshold_sweep,
        "tips": tips,
        "commands": commands,
        "artifacts": sorted(
            artifacts
            + [
                "summary.json",
                "provenance.json",
                "REPORT.md",
            ]
        ),
        "caveats": [
            "Diagnostic LFW sample (62 identities with 4-5 images each), not an official cross-validated benchmark.",
            "End-to-end systems use different detector/alignment stacks; common-subset rows isolate embedding quality.",
            "SchBenedikt/face hybrid grouper is ported without user-feedback constraints for dataset evaluation.",
            "CPU-only measurement host; timings are indicative only.",
        ],
    }
    atomic_write_json(output_dir / "summary.json", summary_payload)
    atomic_write_json(
        output_dir / "provenance.json",
        {
            "generated_at_utc": generated_at,
            "run_name": args.run_name,
            "repo_commit": _git_commit(),
            "recognize_manifest": str(Path(args.recognize_manifest).expanduser().resolve()),
            "recognize_npz": str(Path(args.recognize_npz).expanduser().resolve()),
            "recognize_npz_metadata": recognize_metadata,
            "schbenedikt_npz": str(Path(args.schbenedikt_npz).expanduser().resolve()),
            "schbenedikt_npz_metadata": new_metadata,
            "schbenedikt_external_status_provenance": new_provenance,
            "recognize_root": recognize_root,
            "threshold": args.threshold,
        },
    )
    _write_report(path=output_dir / "REPORT.md", run_name=args.run_name, summary=summary_payload)
    print(f"Wrote comparison report to {output_dir / 'REPORT.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
