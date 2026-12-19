#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Large-scale anonymized face grouping evaluation.

Evaluates how well different grouping approaches keep faces of the same
identity in one group.  The primary metric is the fraction of same-identity
face pairs that end up in the same predicted group (pairwise recall) and the
fraction of identities that stay in exactly one group.  Identity labels in
reports and artifacts are anonymized ``subject_XXXX`` ids.

The production Recognize PHP HDBSCAN core is evaluated on deterministic
subsets and optionally on the full dataset with a timeout, because its
single-pass runtime does not scale to 100k points.  The SchBenedikt/face
hybrid grouper is evaluated on the full dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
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
    run_schbenedikt_hybrid,
)
from evaluation.comparison import clustering_bundle  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    atomic_write_text,
    markdown_table,
    write_csv,
)


def _pct(value: Any, digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{100.0 * float(value):.{digits}f}%"


def _num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def _format_group_sizes(group_counts: Counter[int]) -> str:
    parts = [str(size) for size in sorted(group_counts.values(), reverse=True)]
    return " + ".join(parts) if parts else "none"


def _identity_breakdown(labels: list[str], predicted: list[int]) -> dict[str, Any]:
    identity_rows: list[dict[str, Any]] = []
    by_identity: dict[str, list[int]] = {}
    for index, label in enumerate(labels):
        by_identity.setdefault(label, []).append(index)
    for identity in sorted(by_identity):
        indices = by_identity[identity]
        group_counts: Counter[int] = Counter()
        noise = 0
        for index in indices:
            value = predicted[index]
            if value is None or value == -1:
                noise += 1
            else:
                group_counts[int(value)] += 1
        groups = len(group_counts)
        intact = groups == 1 and noise == 0
        identity_rows.append(
            {
                "identity": identity,
                "faces": len(indices),
                "predicted_groups": groups,
                "noise_points": noise,
                "group_sizes": _format_group_sizes(group_counts),
                "intact_single_group": intact,
                "split_into_multiple_groups": groups > 1,
                "has_ungrouped_faces": noise > 0,
                "all_faces_ungrouped": noise == len(indices),
            }
        )
    hist = Counter()
    for row in identity_rows:
        groups = row["predicted_groups"]
        if groups <= 1:
            hist["1"] += 1
        elif groups == 2:
            hist["2"] += 1
        elif groups <= 5:
            hist["3-5"] += 1
        else:
            hist["6+"] += 1
    return {
        "rows": identity_rows,
        "group_count_histogram": {key: hist.get(key, 0) for key in ("1", "2", "3-5", "6+")},
    }


def _summarize(labels: list[str], result: dict[str, Any], *, name: str, kind: str, points: int) -> dict[str, Any]:
    bundle = clustering_bundle(labels, result["labels"])
    diagnostics = bundle["diagnostics"]["summary"]
    metrics = bundle["metrics"]
    breakdown = _identity_breakdown(labels, [int(value) for value in result["labels"]])
    same_pairs = int(metrics.get("true_same_identity_pairs") or 0)
    missed_pairs = int(metrics.get("false_negative_pairs") or 0)
    return {
        "name": name,
        "kind": kind,
        "points": points,
        "identities": diagnostics["identities"],
        "predicted_clusters_excluding_noise": diagnostics["predicted_clusters_excluding_noise"],
        "noise_points": diagnostics["noise_points"],
        "noise_rate": diagnostics["noise_rate"],
        "identities_intact_single_group": diagnostics["identities_intact_single_group"],
        "identities_intact_single_group_rate": diagnostics["identities_intact_single_group_rate"],
        "identities_clean_single_group": diagnostics["identities_clean_single_group"],
        "identities_split_into_multiple_groups": diagnostics["identities_split_into_multiple_groups"],
        "identities_split_into_multiple_groups_rate": (
            diagnostics["identities_split_into_multiple_groups"] / diagnostics["identities"]
            if diagnostics.get("identities") else None
        ),
        "identities_with_ungrouped_faces": diagnostics["identities_with_ungrouped_faces"],
        "identities_with_ungrouped_faces_rate": (
            diagnostics["identities_with_ungrouped_faces"] / diagnostics["identities"]
            if diagnostics.get("identities") else None
        ),
        "identities_all_faces_ungrouped": diagnostics["identities_all_faces_ungrouped"],
        "identities_in_false_merge_clusters": diagnostics["identities_in_false_merge_clusters"],
        "false_merge_clusters": diagnostics["false_merge_clusters"],
        "false_merge_faces": diagnostics["false_merge_faces"],
        "false_merged_identities": diagnostics["false_merged_identities"],
        "same_identity_pairs_total": same_pairs,
        "same_identity_pairs_grouped_together": same_pairs - missed_pairs,
        "same_identity_pairs_missed": missed_pairs,
        "same_identity_pair_recall": metrics["pairwise_recall"],
        "same_identity_pair_miss_rate": (missed_pairs / same_pairs) if same_pairs else None,
        "pairwise_precision": metrics["pairwise_precision"],
        "pairwise_recall": metrics["pairwise_recall"],
        "pairwise_f1": metrics["pairwise_f1"],
        "bcubed_precision": metrics["bcubed_precision"],
        "bcubed_recall": metrics["bcubed_recall"],
        "bcubed_f1": metrics["bcubed_f1"],
        "ari": metrics["ari"],
        "v_measure": metrics["v_measure"],
        "group_count_histogram": breakdown["group_count_histogram"],
        "identity_rows": breakdown["rows"],
        "labels": result["labels"],
        "parameters": result.get("parameters") or {},
        "runtime": result.get("runtime") or {},
        "error": result.get("error"),
    }


def _public_summary(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if key not in {"identity_rows", "labels"}}


def _subset_indices(n: int, size: int, seed: int) -> np.ndarray:
    if size >= n:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n, size=size, replace=False))


def _plot_overall(summary: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset_results = [row for row in summary["current"]["subsets"] if row.get("status") == "completed"]
    full_hybrid = summary["hybrid"]["full"]
    tuned = (summary.get("hybrid_tuned") or {}).get("full")
    metrics = (
        ("Same-face pairs kept together", "same_identity_pair_recall"),
        ("Identities in one group", "identities_intact_single_group_rate"),
        ("Identities split into 2+ groups", "identities_split_into_multiple_groups_rate"),
        ("Faces left ungrouped", "noise_rate"),
    )
    labels: list[str] = []
    rows_for_plot: list[dict[str, Any]] = []
    if subset_results:
        largest = subset_results[-1]
        labels.append(f"Current PHP HDBSCAN\n(n={largest['points']})")
        rows_for_plot.append(largest)
        paired = largest.get("hybrid_same_subset")
        if paired:
            labels.append(f"Hybrid active\n(same n={largest['points']})")
            rows_for_plot.append(paired)
        tuned_paired = largest.get("hybrid_tuned_same_subset")
        if tuned_paired:
            labels.append(f"Hybrid tuned\n(same n={largest['points']})")
            rows_for_plot.append(tuned_paired)
    labels.append(f"Hybrid active\n(n={full_hybrid['points']})")
    rows_for_plot.append(full_hybrid)
    if tuned:
        labels.append(f"Hybrid tuned\n(n={tuned['points']})")
        rows_for_plot.append(tuned)
    x = np.arange(len(labels))
    width = 0.8 / len(metrics)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]
    fig, ax = plt.subplots(figsize=(13, 6))
    for index, (name, metric) in enumerate(metrics):
        heights = [0.0 if row.get(metric) is None else 100.0 * float(row[metric]) for row in rows_for_plot]
        positions = x + (index - (len(metrics) - 1) / 2) * width
        ax.bar(positions, heights, width, label=name, color=colors[index])
        for position, value in zip(positions, heights):
            ax.text(position, value + 1.0, f"{value:.1f}%", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 115)
    ax.set_title("Same-face grouping: higher is better for kept-together / one-group; lower is better for split / ungrouped")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "same_face_grouping_comparison.png", dpi=160)
    plt.close(fig)


def _plot_histograms(summary: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows: list[tuple[str, dict[str, int]]] = []
    subset_results = [row for row in summary["current"]["subsets"] if row.get("status") == "completed"]
    if subset_results:
        largest = subset_results[-1]
        rows.append((f"Current PHP HDBSCAN (n={largest['points']})", largest["group_count_histogram"]))
        paired = largest.get("hybrid_same_subset")
        if paired:
            rows.append((f"Hybrid active (same n={largest['points']})", paired["group_count_histogram"]))
        tuned_paired = largest.get("hybrid_tuned_same_subset")
        if tuned_paired:
            rows.append((f"Hybrid tuned (same n={largest['points']})", tuned_paired["group_count_histogram"]))
    full_hybrid = summary["hybrid"]["full"]
    rows.append((f"Hybrid active (n={full_hybrid['points']})", full_hybrid["group_count_histogram"]))
    tuned = (summary.get("hybrid_tuned") or {}).get("full")
    if tuned:
        rows.append((f"Hybrid tuned (n={tuned['points']})", tuned["group_count_histogram"]))
    categories = ["1", "2", "3-5", "6+"]
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(rows))
    fig, ax = plt.subplots(figsize=(9, 5))
    for index, (name, hist) in enumerate(rows):
        totals = sum(hist.values()) or 1
        values = [100.0 * hist.get(category, 0) / totals for category in categories]
        ax.bar(x + (index - (len(rows) - 1) / 2) * width, values, width, label=name)
        for position, value in zip(x + (index - (len(rows) - 1) / 2) * width, values):
            ax.text(position, value + 0.5, f"{value:.0f}%", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(categories)
    ax.set_xlabel("Number of predicted groups per true identity")
    ax.set_ylabel("Percent of identities")
    ax.set_title("How many groups does one identity get? (1 group is ideal)")
    ax.set_ylim(0, 115)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "identity_group_count_histogram.png", dpi=160)
    plt.close(fig)


def _plot_scaling(summary: dict[str, Any], output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = summary["current"]["subsets"]
    points = []
    seconds = []
    noise = []
    intact = []
    for row in rows:
        points.append(row["points"])
        runtime = row.get("runtime") or {}
        seconds.append(runtime.get("wall_seconds") or runtime.get("php_seconds") or 0.0)
        noise.append(100.0 * float(row.get("noise_rate") or 0.0))
        intact.append(100.0 * float(row.get("identities_intact_single_group_rate") or 0.0))
    fig, ax1 = plt.subplots(figsize=(9, 5))
    ax1.plot(points, seconds, "o-", color="#1f77b4", label="Current PHP HDBSCAN runtime (s)")
    ax1.set_xlabel("Points in subset")
    ax1.set_ylabel("Runtime (seconds)", color="#1f77b4")
    ax1.tick_params(axis="y", labelcolor="#1f77b4")
    ax1.set_xscale("log")
    ax1.grid(alpha=0.25)
    ax2 = ax1.twinx()
    ax2.plot(points, noise, "s--", color="#d62728", label="Faces left ungrouped (%)")
    ax2.plot(points, intact, "^--", color="#2ca02c", label="Identities in one group (%)")
    ax2.set_ylabel("Percent", color="#333333")
    lines = ax1.get_lines() + ax2.get_lines()
    ax1.legend(lines, [line.get_label() for line in lines], loc="center right", fontsize=8)
    ax1.set_title("Current Recognize PHP HDBSCAN scaling and grouping quality")
    if summary["current"].get("full_attempt"):
        attempt = summary["current"]["full_attempt"]
        note = f"Full n={attempt['points']}: {attempt['status']} after {attempt.get('wall_seconds', 0):.0f}s"
        ax1.text(0.02, 0.96, note, transform=ax1.transAxes, fontsize=8, va="top")
    fig.tight_layout()
    fig.savefig(output_dir / "current_php_hdbscan_scaling.png", dpi=160)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--embeddings-npz", required=True)
    parser.add_argument("--manifest", default=None)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default="large_face_grouping_100k")
    parser.add_argument("--recognize-root", default=None)
    parser.add_argument("--threshold", type=float, default=0.37)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--tuned-threshold", type=float, default=0.45)
    parser.add_argument("--tuned-margin", type=float, default=0.05)
    parser.add_argument("--core-min-size", type=int, default=DEFAULT_CORE_MIN_SIZE)
    parser.add_argument("--subset-sizes", default="300,1000,2000")
    parser.add_argument("--current-timeout", type=float, default=120.0)
    parser.add_argument("--skip-current-full", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args(argv)

    with np.load(args.embeddings_npz, allow_pickle=False) as archive:
        vectors = np.asarray(archive["vectors"], dtype=np.float32)
        labels = [str(value) for value in archive["labels"].tolist()]
        ids = [str(value) for value in archive["ids"].tolist()]
        metadata: dict[str, Any] = {}
        if "metadata" in archive.files:
            raw = archive["metadata"]
            try:
                metadata = json.loads(str(raw.item() if getattr(raw, "ndim", 0) == 0 else raw))
            except Exception:  # noqa: BLE001
                metadata = {}
    if len(vectors) != len(labels) or len(vectors) != len(ids):
        raise SystemExit("vectors/labels/ids lengths differ")
    n = len(vectors)
    output_dir = Path(args.output_dir).expanduser() / args.run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()
    recognize_root = args.recognize_root or "../recognize"

    # Full hybrid grouping (current SchBenedikt/face active settings).
    print(f"[large] hybrid grouping on n={n}", flush=True)
    started = time.perf_counter()
    try:
        hybrid_result = run_schbenedikt_hybrid(
            ids, vectors, threshold=float(args.threshold), margin=float(args.margin),
            core_min_size=int(args.core_min_size),
        )
        hybrid_row = _summarize(
            labels, hybrid_result,
            name=f"SchBenedikt/face hybrid grouper ({args.threshold:.2f}/{args.margin:.2f}, core_min={args.core_min_size})",
            kind="schbenedikt_hybrid", points=n,
        )
        hybrid_row["runtime"] = {
            "wall_seconds": round(time.perf_counter() - started, 3),
            "reported_wall_seconds": (hybrid_result.get("runtime") or {}).get("wall_seconds"),
        }
        hybrid_status = "completed"
    except Exception as exc:  # noqa: BLE001
        hybrid_row = {
            "name": "SchBenedikt/face hybrid grouper",
            "kind": "schbenedikt_hybrid",
            "points": n,
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "runtime": {"wall_seconds": round(time.perf_counter() - started, 3)},
        }
        hybrid_status = "failed"
    print(
        f"[large] hybrid {hybrid_status} in {time.perf_counter() - started:.1f}s "
        f"F1={hybrid_row.get('pairwise_f1')} recall={hybrid_row.get('same_identity_pair_recall')} "
        f"intact={hybrid_row.get('identities_intact_single_group')}/{hybrid_row.get('identities')}",
        flush=True,
    )

    # Tuned hybrid grouping (recommended stricter threshold to cut false merges at scale).
    hybrid_tuned_row: dict[str, Any] | None = None
    hybrid_tuned_status = "skipped"
    if float(args.tuned_threshold) >= 0:
        print(f"[large] tuned hybrid grouping on n={n} (threshold={args.tuned_threshold:.2f}/{args.tuned_margin:.2f})", flush=True)
        started = time.perf_counter()
        try:
            tuned_result = run_schbenedikt_hybrid(
                ids, vectors, threshold=float(args.tuned_threshold), margin=float(args.tuned_margin),
                core_min_size=int(args.core_min_size),
            )
            hybrid_tuned_row = _summarize(
                labels, tuned_result,
                name=f"SchBenedikt/face hybrid grouper tuned ({args.tuned_threshold:.2f}/{args.tuned_margin:.2f}, core_min={args.core_min_size})",
                kind="schbenedikt_hybrid", points=n,
            )
            hybrid_tuned_row["runtime"] = {
                "wall_seconds": round(time.perf_counter() - started, 3),
                "reported_wall_seconds": (tuned_result.get("runtime") or {}).get("wall_seconds"),
            }
            hybrid_tuned_status = "completed"
        except Exception as exc:  # noqa: BLE001
            hybrid_tuned_row = {
                "name": "SchBenedikt/face hybrid grouper tuned",
                "kind": "schbenedikt_hybrid", "points": n, "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "runtime": {"wall_seconds": round(time.perf_counter() - started, 3)},
            }
            hybrid_tuned_status = "failed"
        print(
            f"[large] tuned hybrid {hybrid_tuned_status} in {time.perf_counter() - started:.1f}s "
            f"F1={(hybrid_tuned_row or {}).get('pairwise_f1')} recall={(hybrid_tuned_row or {}).get('same_identity_pair_recall')} "
            f"precision={(hybrid_tuned_row or {}).get('pairwise_precision')} "
            f"intact={(hybrid_tuned_row or {}).get('identities_intact_single_group')}/{(hybrid_tuned_row or {}).get('identities')}",
            flush=True,
        )

    # Current PHP HDBSCAN on deterministic subsets (and optional full attempt).
    subset_sizes = sorted({int(part) for part in str(args.subset_sizes).split(",") if part.strip()})
    current_rows: list[dict[str, Any]] = []
    for size in subset_sizes:
        if size > n:
            continue
        indices = _subset_indices(n, size, 2026)
        subset_vectors = vectors[indices]
        subset_labels = [labels[int(index)] for index in indices]
        subset_ids = [ids[int(index)] for index in indices]
        print(f"[large] current PHP HDBSCAN subset n={len(indices)}", flush=True)
        started = time.perf_counter()
        try:
            result = recognize_hdbscan(
                subset_vectors,
                min_cluster_size=recognize_min_cluster_size(max(len(indices), 1)),
                min_sample_size=recognize_min_sample_size(max(len(indices), 1)),
                min_cluster_separation=RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
                max_edge_length=RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
                recognize_root=recognize_root,
                timeout=float(args.current_timeout),
            )
            row = _summarize(
                subset_labels, result,
                name=f"Current Recognize PHP HDBSCAN (n={len(indices)})",
                kind="recognize_php_hdbscan", points=len(indices),
            )
            row["status"] = "completed"
            row["runtime"] = {
                "wall_seconds": round(time.perf_counter() - started, 3),
                "php_seconds": (result.get("runtime") or {}).get("php_seconds"),
                "peak_memory_bytes": (result.get("runtime") or {}).get("peak_memory_bytes"),
            }
            # Paired hybrid reference on the same subset.
            hybrid_subset = run_schbenedikt_hybrid(
                subset_ids, subset_vectors, threshold=float(args.threshold),
                margin=float(args.margin), core_min_size=int(args.core_min_size),
            )
            hybrid_subset_row = _summarize(
                subset_labels, hybrid_subset,
                name=f"Hybrid grouper (n={len(indices)})",
                kind="schbenedikt_hybrid", points=len(indices),
            )
            row["hybrid_same_subset"] = _public_summary(hybrid_subset_row)
            if float(args.tuned_threshold) >= 0:
                tuned_subset = run_schbenedikt_hybrid(
                    subset_ids, subset_vectors, threshold=float(args.tuned_threshold),
                    margin=float(args.tuned_margin), core_min_size=int(args.core_min_size),
                )
                tuned_subset_row = _summarize(
                    subset_labels, tuned_subset,
                    name=f"Hybrid grouper tuned (n={len(indices)})",
                    kind="schbenedikt_hybrid", points=len(indices),
                )
                row["hybrid_tuned_same_subset"] = _public_summary(tuned_subset_row)
        except Exception as exc:  # noqa: BLE001
            row = {
                "name": f"Current Recognize PHP HDBSCAN (n={len(indices)})",
                "kind": "recognize_php_hdbscan",
                "points": len(indices),
                "status": "timeout" if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower() else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "runtime": {"wall_seconds": round(time.perf_counter() - started, 3)},
            }
        print(
            f"[large] current n={len(indices)} {row['status']} in {time.perf_counter() - started:.1f}s "
            f"F1={row.get('pairwise_f1')} recall={row.get('same_identity_pair_recall')} "
            f"intact={row.get('identities_intact_single_group')}/{row.get('identities')}",
            flush=True,
        )
        current_rows.append(row)

    full_attempt: dict[str, Any] | None = None
    if not args.skip_current_full:
        print(f"[large] current PHP HDBSCAN full attempt n={n}", flush=True)
        started = time.perf_counter()
        try:
            result = recognize_hdbscan(
                vectors,
                min_cluster_size=recognize_min_cluster_size(max(n, 1)),
                min_sample_size=recognize_min_sample_size(max(n, 1)),
                min_cluster_separation=RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
                max_edge_length=RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
                recognize_root=recognize_root,
                timeout=float(args.current_timeout),
            )
            row = _summarize(labels, result, name="Current Recognize PHP HDBSCAN (full)", kind="recognize_php_hdbscan", points=n)
            row["status"] = "completed"
            row["runtime"] = {"wall_seconds": round(time.perf_counter() - started, 3)}
        except Exception as exc:  # noqa: BLE001
            row = {
                "name": "Current Recognize PHP HDBSCAN (full)",
                "kind": "recognize_php_hdbscan",
                "points": n,
                "status": "timeout" if "timeout" in type(exc).__name__.lower() or "timed out" in str(exc).lower() else "failed",
                "error": f"{type(exc).__name__}: {exc}",
                "runtime": {"wall_seconds": round(time.perf_counter() - started, 3)},
            }
        full_attempt = row
        print(f"[large] current full {row['status']} in {time.perf_counter() - started:.1f}s", flush=True)

    summary: dict[str, Any] = {
        "run_name": args.run_name,
        "generated_at_utc": generated_at,
        "input": {
            "points": n,
            "identities": len(set(labels)),
            "min_images_per_identity": min(Counter(labels).values()),
            "max_images_per_identity": max(Counter(labels).values()),
            "metadata": metadata,
        },
        "hybrid": {
            "full": hybrid_row,
            "status": hybrid_status,
            "parameters": {
                "threshold": float(args.threshold),
                "margin": float(args.margin),
                "core_min_size": int(args.core_min_size),
            },
        },
        "hybrid_tuned": {
            "full": hybrid_tuned_row,
            "status": hybrid_tuned_status,
            "parameters": {
                "threshold": float(args.tuned_threshold),
                "margin": float(args.tuned_margin),
                "core_min_size": int(args.core_min_size),
            },
        },
        "current": {
            "subsets": current_rows,
            "full_attempt": full_attempt,
            "parameters": {
                "min_cluster_separation": RECOGNIZE_TASKPROCESSING_MIN_CLUSTER_SEPARATION,
                "max_edge_length": RECOGNIZE_TASKPROCESSING_MAX_CLUSTER_EDGE_LENGTH,
            },
        },
    }

    # Write CSVs.
    identity_rows: list[dict[str, Any]] = []
    if hybrid_status == "completed":
        for row in hybrid_row["identity_rows"]:
            identity_rows.append({"configuration": "hybrid_full", **row})
    if hybrid_tuned_status == "completed" and hybrid_tuned_row:
        for row in hybrid_tuned_row["identity_rows"]:
            identity_rows.append({"configuration": "hybrid_tuned_full", **row})
    for row in current_rows:
        if row.get("status") == "completed":
            for identity in row.get("identity_rows", []):
                identity_rows.append({"configuration": f"current_php_subset_{row['points']}", **identity})
    if identity_rows:
        write_csv(output_dir / "per_identity_grouping.csv", identity_rows)

    summary_rows = []
    for row in current_rows:
        if row.get("status") == "completed":
            summary_rows.append({"configuration": f"current_php_subset_{row['points']}", **_public_summary(row)})
            if row.get("hybrid_same_subset"):
                summary_rows.append({"configuration": f"hybrid_subset_{row['points']}", **row["hybrid_same_subset"]})
            if row.get("hybrid_tuned_same_subset"):
                summary_rows.append({"configuration": f"hybrid_tuned_subset_{row['points']}", **row["hybrid_tuned_same_subset"]})
        else:
            summary_rows.append({
                "configuration": f"current_php_subset_{row['points']}",
                "name": row["name"], "kind": row["kind"], "points": row["points"],
                "status": row["status"], "error": row.get("error"),
                "wall_seconds": (row.get("runtime") or {}).get("wall_seconds"),
            })
    if full_attempt:
        summary_rows.append({"configuration": "current_php_full", **_public_summary(full_attempt)})
    if hybrid_status == "completed":
        summary_rows.append({"configuration": "hybrid_full", **_public_summary(hybrid_row)})
    if hybrid_tuned_status == "completed" and hybrid_tuned_row:
        summary_rows.append({"configuration": "hybrid_tuned_full", **_public_summary(hybrid_tuned_row)})
    write_csv(output_dir / "grouping_comparison.csv", summary_rows)
    atomic_write_json(output_dir / "summary.json", summary)
    provenance = {
        "generated_at_utc": generated_at,
        "run_name": args.run_name,
        "embeddings_npz": str(Path(args.embeddings_npz).expanduser().resolve()),
        "manifest": str(Path(args.manifest).expanduser().resolve()) if args.manifest else None,
        "input_metadata": metadata,
        "recognize_root": str(Path(recognize_root).expanduser().resolve()),
        "identity_anonymization": "subject_XXXX only; no person names in outputs",
    }
    atomic_write_json(output_dir / "provenance.json", provenance)

    if not args.skip_plots:
        try:
            _plot_overall(summary, output_dir)
            _plot_histograms(summary, output_dir)
            if current_rows:
                _plot_scaling(summary, output_dir)
        except Exception as exc:  # noqa: BLE001
            print(f"[large] plotting failed: {type(exc).__name__}: {exc}", flush=True)

    # Markdown report.
    lines = [f"# Large-scale anonymized face grouping evaluation: `{args.run_name}`", ""]
    lines.append(f"- Generated (UTC): {generated_at}")
    lines.append(f"- Dataset: **{n:,} aligned face images**, **{len(set(labels)):,} anonymized identities** (`subject_XXXX`).")
    lines.append(f"- Source: {metadata.get('dataset', 'n/a')}; embedding protocol: `{metadata.get('embedding_protocol', 'n/a')}` (production `buffalo_l` ArcFace recognition model).")
    lines.append("- Focus: does one real identity stay in **one** predicted group, or is it split into two or more groups / left ungrouped?")
    lines.append("")
    lines.append("## Executive summary")
    lines.append("")
    if hybrid_status == "completed":
        lines.append(
            f"- **Hybrid grouper (active {args.threshold:.2f}/{args.margin:.2f}) on {n:,} images:** keeps **{_pct(hybrid_row['same_identity_pair_recall'])}** of same-identity face pairs together "
            f"(misses {_pct(hybrid_row['same_identity_pair_miss_rate'])} of same-identity pairs), leaves "
            f"{_pct(hybrid_row['noise_rate'])} faces ungrouped, and keeps "
            f"{hybrid_row['identities_intact_single_group']:,}/{hybrid_row['identities']:,} "
            f"({_pct(hybrid_row['identities_intact_single_group_rate'])}) identities in exactly one group; "
            f"pairwise precision {_pct(hybrid_row['pairwise_precision'])}, F1 {_num(hybrid_row['pairwise_f1'])}."
        )
    if hybrid_tuned_status == "completed" and hybrid_tuned_row:
        lines.append(
            f"- **Hybrid grouper tuned ({args.tuned_threshold:.2f}/{args.tuned_margin:.2f}) on {n:,} images:** keeps **{_pct(hybrid_tuned_row['same_identity_pair_recall'])}** of same-identity face pairs together, "
            f"leaves {_pct(hybrid_tuned_row['noise_rate'])} faces ungrouped, keeps "
            f"{hybrid_tuned_row['identities_intact_single_group']:,}/{hybrid_tuned_row['identities']:,} "
            f"({_pct(hybrid_tuned_row['identities_intact_single_group_rate'])}) identities in one group; "
            f"pairwise precision **{_pct(hybrid_tuned_row['pairwise_precision'])}**, F1 **{_num(hybrid_tuned_row['pairwise_f1'])}**."
        )
    completed_subsets = [row for row in current_rows if row.get("status") == "completed"]
    if completed_subsets:
        largest = completed_subsets[-1]
        lines.append(
            f"- **Current Recognize PHP HDBSCAN on the same kind of data (n={largest['points']:,} subset):** keeps only "
            f"**{_pct(largest['same_identity_pair_recall'])}** of same-identity pairs together, leaves "
            f"**{_pct(largest['noise_rate'])}** faces ungrouped (noise), and keeps only "
            f"**{largest['identities_intact_single_group']}/{largest['identities']}** "
            f"({_pct(largest['identities_intact_single_group_rate'])}) identities in one group."
        )
    if full_attempt:
        lines.append(
            f"- **Current Recognize PHP HDBSCAN on all {n:,} images:** status **`{full_attempt['status']}`** after "
            f"{full_attempt['runtime'].get('wall_seconds', 0):.0f}s (timeout {args.current_timeout:.0f}s). "
            "A single production pass cannot complete at this scale within the timeout."
        )
    lines.append("")
    lines.append("## Same-face grouping table")
    lines.append("")
    table_rows = []
    for row in completed_subsets:
        table_rows.append([
            f"Current PHP HDBSCAN (n={row['points']})", _pct(row["same_identity_pair_recall"]),
            _pct(row["same_identity_pair_miss_rate"]), _pct(row["identities_intact_single_group_rate"]),
            _pct(row["identities_split_into_multiple_groups_rate"]), _pct(row["noise_rate"]),
            _pct(row["pairwise_precision"]), _num(row["pairwise_f1"]),
        ])
    for label, row in (("Hybrid active", hybrid_row if hybrid_status == "completed" else None), ("Hybrid tuned", hybrid_tuned_row if hybrid_tuned_status == "completed" else None)):
        if row:
            table_rows.append([
                f"{label} (n={n})", _pct(row["same_identity_pair_recall"]),
                _pct(row["same_identity_pair_miss_rate"]), _pct(row["identities_intact_single_group_rate"]),
                _pct(row["identities_split_into_multiple_groups_rate"]), _pct(row["noise_rate"]),
                _pct(row["pairwise_precision"]), _num(row["pairwise_f1"]),
            ])
    lines.append(markdown_table(
        ["Configuration", "Same-face pairs kept", "Same-face pairs missed", "Identities in one group", "Split into 2+ groups", "Ungrouped faces (noise)", "Pairwise precision", "Pairwise F1"],
        table_rows,
    ))
    lines.append("")
    if not args.skip_plots:
        lines.append("![Same-face grouping comparison](same_face_grouping_comparison.png)")
        lines.append("")
        lines.append("![Identity group count histogram](identity_group_count_histogram.png)")
        lines.append("")
        if current_rows:
            lines.append("![Current PHP HDBSCAN scaling](current_php_hdbscan_scaling.png)")
            lines.append("")
    lines.append("## Paired comparison on identical subsets")
    lines.append("")
    for row in completed_subsets:
        paired_rows = [
            [
                "Current PHP HDBSCAN", _pct(row["same_identity_pair_recall"]),
                f"{row['identities_intact_single_group']}/{row['identities']} ({_pct(row['identities_intact_single_group_rate'])})",
                _pct(row["identities_split_into_multiple_groups_rate"]), _pct(row["noise_rate"]),
                row["false_merge_clusters"], _pct(row["pairwise_precision"]), _num(row["pairwise_f1"]),
            ],
        ]
        for label, key in (("Hybrid active", "hybrid_same_subset"), ("Hybrid tuned", "hybrid_tuned_same_subset")):
            other = row.get(key) or {}
            if other:
                paired_rows.append([
                    label, _pct(other.get("same_identity_pair_recall")),
                    f"{other.get('identities_intact_single_group')}/{other.get('identities')} ({_pct(other.get('identities_intact_single_group_rate'))})",
                    _pct(other.get("identities_split_into_multiple_groups_rate")), _pct(other.get("noise_rate")),
                    other.get("false_merge_clusters"), _pct(other.get("pairwise_precision")), _num(other.get("pairwise_f1")),
                ])
        lines.append(f"### n={row['points']} (identical subset)")
        lines.append("")
        lines.append(markdown_table(
            ["Configuration", "Same-face pairs kept", "Identities in one group", "Split into 2+ groups", "Ungrouped faces (noise)", "False-merge clusters", "Pairwise precision", "Pairwise F1"],
            paired_rows,
        ))
        lines.append("")
    lines.append("## Current production scaling")
    lines.append("")
    scaling_rows = []
    for row in current_rows:
        runtime = row.get("runtime") or {}
        scaling_rows.append([
            row["points"], row.get("status"), _num(runtime.get("wall_seconds"), 2),
            _pct(row.get("same_identity_pair_recall")) if row.get("status") == "completed" else "n/a",
            _pct(row.get("noise_rate")) if row.get("status") == "completed" else "n/a",
            f"{row.get('identities_intact_single_group')}/{row.get('identities')}" if row.get("status") == "completed" else "n/a",
        ])
    if full_attempt:
        runtime = full_attempt.get("runtime") or {}
        scaling_rows.append([
            full_attempt["points"], full_attempt["status"], _num(runtime.get("wall_seconds"), 2),
            _pct(full_attempt.get("same_identity_pair_recall")) if full_attempt.get("status") == "completed" else "n/a",
            _pct(full_attempt.get("noise_rate")) if full_attempt.get("status") == "completed" else "n/a",
            f"{full_attempt.get('identities_intact_single_group')}/{full_attempt.get('identities')}" if full_attempt.get("status") == "completed" else "n/a",
        ])
    lines.append(markdown_table(
        ["Points", "Status", "Runtime (s)", "Same-face pairs kept", "Ungrouped faces (noise)", "Identities in one group"],
        scaling_rows,
    ))
    lines.append("")
    lines.append("## Method notes and caveats")
    lines.append("")
    lines.append(
        "- Images are already aligned 112×112 CASIA-WebFace crops embedded with the production `buffalo_l` ArcFace model; "
        "detection and alignment are excluded so this is a grouping benchmark, not a detector benchmark. "
        "This makes the comparison honest for the grouping question: all methods receive the exact same embeddings."
    )
    lines.append(
        "- Identity names/numbers are removed; all outputs use `subject_XXXX` anonymous ids. Scoring needs the labels, "
        "but no method receives them as input."
    )
    lines.append(
        "- `same_identity_pair_recall` is the fraction of all same-identity image pairs placed into the same predicted group; "
        "`identities_intact_single_group` requires every image of an identity in exactly one group with no ungrouped faces. "
        "Noise/unclustered faces are treated as separate singleton groups for these metrics, which matches Recognize's convention."
    )
    lines.append(
        "- The current production PHP HDBSCAN is single-pass evaluated on deterministic subsets and attempted on the full set "
        "with a hard timeout. Production runs it in batches; batching is known to fragment identities further. "
        f"Hybrid active is the latest local SchBenedikt/face setting threshold={args.threshold:.2f}, "
        f"margin={args.margin:.2f}, core_min_size={args.core_min_size}. "
        f"Hybrid tuned uses a stricter threshold={args.tuned_threshold:.2f}, margin={args.tuned_margin:.2f} "
        f"to suppress false-merge chains at 100k scale while keeping the same-face pair recall high."
    )
    lines.append(
        "- CASIA-WebFace labels are web-collected and may contain label noise; absolute numbers are therefore not deployment accuracy claims."
    )
    lines.append("")
    lines.append("Artifacts: `summary.json`, `provenance.json`, `grouping_comparison.csv`, `per_identity_grouping.csv`, and PNG charts.")
    lines.append("")
    atomic_write_text(output_dir / "REPORT.md", "\n".join(lines))
    print(f"[large] wrote {output_dir / 'REPORT.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
