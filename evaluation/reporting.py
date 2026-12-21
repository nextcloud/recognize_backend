# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Result serialisation, Markdown tables, CSV and plotting helpers."""

from __future__ import annotations

import csv
import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np


def to_builtin(value: Any) -> Any:
    """Recursively convert NumPy/Path values to strict JSON-compatible types.

    Non-finite floats (NaN/Inf) are converted to ``None``; callers that need
    literal infinities use the dedicated curve serialisation helpers in the
    metric modules.
    """
    if isinstance(value, Mapping):
        return {str(key): to_builtin(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_builtin(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return [to_builtin(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        if math.isfinite(value):
            return value
        return None
    if isinstance(value, (str, int, bool)) or value is None:
        return value
    return str(value)


def atomic_write_text(path: str | Path, text: str) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            handle.write(text)
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def atomic_write_json(path: str | Path, data: Any) -> None:
    text = json.dumps(to_builtin(data), indent=2, sort_keys=False, ensure_ascii=False, allow_nan=False)
    atomic_write_text(path, text + "\n")


def write_csv(
    path: str | Path,
    rows: Iterable[Mapping[str, Any]],
    columns: Sequence[str] | None = None,
) -> int:
    """Write a list of dicts to CSV atomically. Returns the row count."""
    row_list = list(rows)
    if columns is None:
        columns = []
        seen: set[str] = set()
        for row in row_list:
            for key in row:
                if key not in seen:
                    seen.add(key)
                    columns.append(str(key))
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            prefix=f".{destination.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_path = Path(handle.name)
            writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
            writer.writeheader()
            for row in row_list:
                writer.writerow({key: _csv_cell(row.get(key)) for key in columns})
        os.replace(temporary_path, destination)
        temporary_path = None
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return len(row_list)


def _csv_cell(value: Any) -> Any:
    value = to_builtin(value)
    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, ensure_ascii=False)
    return value


def format_number(value: Any, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "n/a"
        return f"{value:.{digits}f}"
    return str(value)


def markdown_table(
    headers: Sequence[str],
    rows: Iterable[Sequence[Any]],
    *,
    digits: int = 4,
) -> str:
    header_line = "| " + " | ".join(str(header) for header in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    lines = [header_line, separator]
    for row in rows:
        lines.append(
            "| " + " | ".join(format_number(cell, digits=digits) for cell in row) + " |"
        )
    return "\n".join(lines)


def _pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def save_figure(fig: Any, path: str | Path) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = destination.with_name(f".{destination.name}.tmp{destination.suffix}")
    fig.savefig(temporary_path, dpi=140, bbox_inches="tight")
    os.replace(temporary_path, destination)


def plot_verification(
    verification: Mapping[str, Any],
    score_summary: Mapping[str, Any],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """Save ROC, PR, threshold-sweep and score-distribution plots."""
    plt = _pyplot()
    prefix = Path(output_prefix)
    written: list[str] = []

    curves = verification.get("curves") or {}
    roc = curves.get("roc")
    pr = curves.get("pr")
    if roc and pr:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(roc["fpr"], roc["tpr"], label="ROC")
        axes[0].plot([0, 1], [0, 1], linestyle="--", color="grey", linewidth=1)
        axes[0].set_xlabel("False positive rate (different pairs)")
        axes[0].set_ylabel("True positive rate (same pairs)")
        axes[0].set_title(
            f"ROC (AUC={verification.get('auc', 0):.4f}, EER={verification.get('eer', 0):.4f})"
        )
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[1].plot(pr["recall"], pr["precision"], label="PR")
        axes[1].set_xlabel("Recall (same-pair TAR)")
        axes[1].set_ylabel("Precision")
        axes[1].set_title(f"PR (AP={verification.get('average_precision', 0):.4f})")
        axes[1].set_xlim(0, 1.02)
        axes[1].set_ylim(0, 1.02)
        axes[1].grid(alpha=0.3)
        axes[1].legend()
        fig.suptitle(title)
        fig.tight_layout()
        path = prefix.with_name(prefix.name + "_roc_pr.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))

    sweep = verification.get("threshold_sweep") or []
    if sweep:
        thresholds = [row["cosine_threshold"] for row in sweep]
        tar = [row.get("true_accept_rate") for row in sweep]
        far = [row.get("false_accept_rate") for row in sweep]
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        axes[0].plot(thresholds, tar, marker="o", markersize=2, label="TAR (same accepted)")
        axes[0].plot(thresholds, far, marker="o", markersize=2, label="FAR (different accepted)")
        axes[0].set_xlabel("Cosine threshold")
        axes[0].set_ylabel("Rate")
        axes[0].set_title("Decision rates by threshold")
        axes[0].set_ylim(-0.02, 1.02)
        axes[0].grid(alpha=0.3)
        axes[0].legend()
        axes[1].plot(thresholds, far, marker="o", markersize=2, label="FAR")
        axes[1].set_yscale("symlog", linthresh=1e-4)
        axes[1].set_xlabel("Cosine threshold")
        axes[1].set_ylabel("False accept rate (symlog)")
        axes[1].set_title("FAR detail")
        axes[1].grid(alpha=0.3, which="both")
        axes[1].legend()
        fig.suptitle(title)
        fig.tight_layout()
        path = prefix.with_name(prefix.name + "_thresholds.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))

    same = (score_summary or {}).get("same") or {}
    different = (score_summary or {}).get("different") or {}
    if same.get("count") and different.get("count"):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        labels = ["same", "different"]
        means = [same.get("mean", 0.0), different.get("mean", 0.0)]
        p05 = [same.get("p05", 0.0), different.get("p05", 0.0)]
        p95 = [same.get("p95", 0.0), different.get("p95", 0.0)]
        lower_error = [means[i] - p05[i] for i in range(2)]
        upper_error = [p95[i] - means[i] for i in range(2)]
        ax.bar(labels, means, yerr=[lower_error, upper_error], capsize=5)
        ax.set_ylabel("Cosine similarity (clipped 0..1)")
        ax.set_title("Score summary (mean with 5th-95th percentile error bars)")
        ax.grid(axis="y", alpha=0.3)
        path = prefix.with_name(prefix.name + "_score_summary.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))
    return written


def plot_detection(
    curves_by_setting: Mapping[str, Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    plt = _pyplot()
    fig, ax = plt.subplots(figsize=(7, 5))
    for setting in ("easy", "medium", "hard"):
        if setting not in curves_by_setting:
            continue
        curve = curves_by_setting[setting]
        recall = curve.get("recall") or []
        precision = curve.get("precision") or []
        ap = curve.get("ap")
        label = f"{setting} (AP={ap:.4f})" if ap is not None else setting
        ax.plot(recall, precision, label=label)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    path = Path(str(output_prefix) + "_wider_pr.png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_scenario_diagnostics(
    diagnostics: Mapping[str, Any],
    output_prefix: str | Path,
) -> list[str]:
    plt = _pyplot()
    scenarios = diagnostics.get("scenarios") or {}
    categories = [name for name in scenarios if name != "face_size"]
    if not categories:
        return []
    fig, axes = plt.subplots(len(categories), 1, figsize=(8, 2.3 * len(categories)))
    if len(categories) == 1:
        axes = [axes]
    for ax, category in zip(axes, categories):
        buckets = scenarios[category]
        names = list(buckets)
        values = [buckets[name].get("recall") or 0.0 for name in names]
        ax.barh(names, values)
        ax.set_xlim(0, 1.0)
        ax.set_xlabel("Recall")
        ax.set_title(category)
        ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = Path(str(output_prefix) + "_scenario_recall.png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_clustering_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    plt = _pyplot()
    if not rows:
        return []
    names = [str(row.get("name")) for row in rows]
    metrics = [
        ("pairwise_precision", "Pairwise precision"),
        ("pairwise_recall", "Pairwise recall"),
        ("pairwise_f1", "Pairwise F1"),
        ("v_measure", "V-measure"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    x = np.arange(len(names))
    width = 0.2
    for offset, (key, label) in enumerate(metrics):
        values = [float(row.get(key) or 0.0) for row in rows]
        axes[0].bar(x + (offset - 1.5) * width, values, width, label=label)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names, rotation=20, ha="right")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Clustering quality (higher is better)")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    noise = [float(row.get("noise_rate") or 0.0) for row in rows]
    clusters = [float(row.get("predicted_clusters_excluding_noise") or 0.0) for row in rows]
    ax2 = axes[1]
    ax2.bar(x - 0.18, noise, 0.36, label="Noise rate")
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Noise rate")
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=20, ha="right")
    ax2.grid(axis="y", alpha=0.3)
    ax2b = ax2.twinx()
    ax2b.bar(x + 0.18, clusters, 0.36, color="tab:orange", alpha=0.7, label="Clusters")
    ax2b.set_ylabel("Predicted clusters")
    lines, labels = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, fontsize=8)
    ax2.set_title("Noise vs cluster count")
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(str(output_prefix) + "_algorithm_comparison.png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_benchmarks(
    stage_rows: Sequence[Mapping[str, Any]],
    batch_rows: Sequence[Mapping[str, Any]],
    scaling_rows: Sequence[Mapping[str, Any]],
    php_rows: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    plt = _pyplot()
    written: list[str] = []
    if stage_rows:
        fig, ax = plt.subplots(figsize=(8, 4.5))
        names = [str(row.get("stage")) for row in stage_rows]
        medians = [float(row.get("median_ms") or 0.0) for row in stage_rows]
        ax.barh(names, medians)
        ax.set_xlabel("Median milliseconds per unit (log scale)")
        ax.set_xscale("log")
        ax.set_title(f"{title}: production stage latency")
        ax.grid(axis="x", alpha=0.3)
        fig.tight_layout()
        path = Path(str(output_prefix) + "_stages.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))
    if batch_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for kind in sorted({str(row.get("kind")) for row in batch_rows}):
            rows = [row for row in batch_rows if str(row.get("kind")) == kind]
            axes[0].plot(
                [row.get("batch_size") for row in rows],
                [float(row.get("seconds_per_image") or 0.0) for row in rows],
                marker="o",
                label=kind,
            )
            axes[1].plot(
                [row.get("batch_size") for row in rows],
                [float(row.get("seconds_per_face") or 0.0) for row in rows],
                marker="o",
                label=kind,
            )
        axes[0].set_xlabel("Batch size")
        axes[0].set_ylabel("Seconds per image")
        axes[0].set_title("infer_items batch scaling")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        axes[1].set_xlabel("Batch size")
        axes[1].set_ylabel("Seconds per face")
        axes[1].set_title("Embedding batch scaling")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        path = Path(str(output_prefix) + "_batch_scaling.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))
    if scaling_rows or php_rows:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
        for algorithm in sorted({str(row.get("algorithm")) for row in scaling_rows}):
            rows = [row for row in scaling_rows if str(row.get("algorithm")) == algorithm]
            axes[0].plot(
                [row.get("n") for row in rows],
                [float(row.get("seconds") or 0.0) for row in rows],
                marker="o",
                label=algorithm,
            )
        if php_rows:
            axes[0].plot(
                [row.get("n") for row in php_rows],
                [float(row.get("wall_seconds") or 0.0) for row in php_rows],
                marker="s",
                linestyle="--",
                label="recognize_php_hdbscan",
            )
        axes[0].set_xlabel("Number of items")
        axes[0].set_ylabel("Seconds")
        axes[0].set_title("Clustering scaling")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)
        if scaling_rows:
            metric_rows: dict[int, float] = {}
            for row in scaling_rows:
                if row.get("kind") == "pair_verification_metrics":
                    metric_rows[int(row["n"])] = float(row.get("seconds") or 0.0)
            if metric_rows:
                axes[1].plot(
                    sorted(metric_rows),
                    [metric_rows[n] for n in sorted(metric_rows)],
                    marker="o",
                    color="tab:purple",
                    label="all-pairs verification metrics",
                )
        axes[1].set_xlabel("Number of embeddings")
        axes[1].set_ylabel("Seconds")
        axes[1].set_title("Pairwise metric scaling")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
        fig.suptitle(title)
        fig.tight_layout()
        path = Path(str(output_prefix) + "_scaling.png")
        save_figure(fig, path)
        plt.close(fig)
        written.append(str(path))
    return written


def plot_incremental_batches(
    records: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    plt = _pyplot()
    if not records:
        return []
    batches = [str(record.get("batch")) for record in records]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    precision = [record.get("cumulative_pairwise_precision") or 0.0 for record in records]
    recall = [record.get("cumulative_pairwise_recall") or 0.0 for record in records]
    f1 = [record.get("cumulative_pairwise_f1") or 0.0 for record in records]
    axes[0].plot(batches, precision, marker="o", label="Pairwise precision")
    axes[0].plot(batches, recall, marker="o", label="Pairwise recall")
    axes[0].plot(batches, f1, marker="o", label="Pairwise F1")
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Score")
    axes[0].set_title("Cumulative clustering quality")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[0].tick_params(axis="x", rotation=20)

    noise = [record.get("cumulative_noise_rate") or 0.0 for record in records]
    axes[1].plot(batches, noise, marker="o", color="tab:red", label="Noise rate")
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Noise rate")
    axes[1].set_title("Unclustered faces over batches")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=20)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(str(output_prefix) + "_incremental.png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_system_metric_comparison(
    systems: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """Grouped bar chart comparing systems on mapped 0..1 quality metrics."""
    plt = _pyplot()
    if not systems:
        return []
    metric_names = list((systems[0].get("metrics") or {}).keys())
    if not metric_names:
        return []
    names = [str(system.get("name")) for system in systems]
    fig, ax = plt.subplots(figsize=(max(9, 1.15 * len(metric_names) + 3), 4.8))
    x = np.arange(len(metric_names))
    width = 0.8 / max(1, len(systems))
    for index, (name, system) in enumerate(zip(names, systems)):
        values = [float((system.get("metrics") or {}).get(metric) or 0.0) for metric in metric_names]
        offset = (index - (len(systems) - 1) / 2.0) * width
        bars = ax.bar(x + offset, values, width, label=name)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                min(1.03, value + 0.015),
                f"{value:.3f}",
                ha="center",
                va="bottom",
                fontsize=7,
                rotation=90,
            )
    ax.set_xticks(x)
    ax.set_xticklabels(metric_names, rotation=25, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score (higher is better)")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(str(output_prefix) + ".png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_grouping_outcome_comparison(
    systems: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """Counts of identities by grouping outcome (intact, split, noise, merges)."""
    plt = _pyplot()
    if not systems:
        return []
    categories = [
        ("identities_intact_single_group", "Intact: all faces in 1 group"),
        ("identities_split_into_multiple_groups", "Split into 2+ groups"),
        ("identities_with_ungrouped_faces", "Has ungrouped faces"),
        ("identities_all_faces_ungrouped", "All faces ungrouped"),
        ("false_merge_clusters", "False-merge clusters"),
    ]
    names = [str(system.get("name")) for system in systems]
    x = np.arange(len(categories))
    width = 0.8 / max(1, len(systems))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for index, (name, system) in enumerate(zip(names, systems)):
        summary = system.get("summary") or {}
        values = [float(summary.get(key) or 0.0) for key, _ in categories]
        offset = (index - (len(systems) - 1) / 2.0) * width
        bars = ax.bar(x + offset, values, width, label=name)
        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                value + 0.5,
                f"{int(value)}",
                ha="center",
                va="bottom",
                fontsize=7,
            )
    ax.set_xticks(x)
    ax.set_xticklabels([label for _, label in categories], rotation=20, ha="right")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    path = Path(str(output_prefix) + ".png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_identity_grouping_examples(
    examples: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """Stacked bars per identity showing group sizes and ungrouped faces."""
    plt = _pyplot()
    if not examples:
        return []
    row_height = 0.36
    fig, ax = plt.subplots(figsize=(11, max(4.5, 0.75 * len(examples) * 2 + 1.6)))
    group_colors = ["tab:blue", "tab:orange", "tab:green", "tab:purple", "tab:brown", "tab:cyan"]
    y_positions: list[float] = []
    y_labels: list[str] = []
    max_faces = 1
    for example_index, example in enumerate(examples):
        identity = str(example.get("identity"))
        faces = int(example.get("faces") or 0)
        max_faces = max(max_faces, faces)
        for system_key, offset, suffix in (
            ("current", 0.2, "current"),
            ("new", -0.2, "new"),
        ):
            detail = example.get(system_key) or {}
            y = -(example_index * 1.0) + offset
            y_positions.append(y)
            y_labels.append(f"{identity} ({suffix})")
            left = 0.0
            group_sizes = list(detail.get("group_sizes_list") or [])
            for group_index, size in enumerate(group_sizes):
                color = group_colors[min(group_index, len(group_colors) - 1)]
                ax.barh(y, size, left=left, height=row_height, color=color)
                if size > 0:
                    ax.text(
                        left + size / 2.0,
                        y,
                        str(int(size)),
                        ha="center",
                        va="center",
                        fontsize=7,
                        color="white",
                    )
                left += size
            noise = int(detail.get("noise_points") or 0)
            if noise:
                ax.barh(y, noise, left=left, height=row_height, color="tab:red")
                ax.text(
                    left + noise / 2.0,
                    y,
                    str(noise),
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white",
                )
                left += noise
    ax.set_yticks(y_positions)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlim(0, max_faces + 0.5)
    ax.set_xlabel("Faces in this ground-truth identity")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = Path(str(output_prefix) + ".png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_verification_comparison(
    systems: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """ROC and threshold-sweep comparison for multiple systems."""
    plt = _pyplot()
    if not systems:
        return []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for system in systems:
        name = str(system.get("name"))
        verification = system.get("verification") or {}
        curves = verification.get("curves") or {}
        roc = curves.get("roc")
        if roc:
            auc = verification.get("auc")
            label = f"{name} (AUC={auc:.4f})" if auc is not None else name
            axes[0].plot(roc.get("fpr") or [], roc.get("tpr") or [], label=label)
        sweep = verification.get("threshold_sweep") or []
        if sweep:
            thresholds = [float(row.get("cosine_threshold")) for row in sweep]
            tar = [float(row.get("true_accept_rate") or 0.0) for row in sweep]
            far = [float(row.get("false_accept_rate") or 0.0) for row in sweep]
            axes[1].plot(thresholds, tar, marker="o", markersize=2, label=f"{name} TAR")
            axes[1].plot(thresholds, far, marker="o", markersize=2, linestyle="--", label=f"{name} FAR")
    axes[0].plot([0, 1], [0, 1], linestyle=":", color="grey", linewidth=1)
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].set_xlabel("False positive rate (different pairs)")
    axes[0].set_ylabel("True positive rate (same pairs)")
    axes[0].set_title("ROC comparison")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    axes[1].set_xlabel("Cosine threshold")
    axes[1].set_ylabel("Rate")
    axes[1].set_ylim(-0.02, 1.02)
    axes[1].set_title("TAR / FAR by threshold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(str(output_prefix) + ".png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]


def plot_detection_framing_comparison(
    rows: Sequence[Mapping[str, Any]],
    output_prefix: str | Path,
    *,
    title: str,
) -> list[str]:
    """Horizontal bar chart of detection coverage across framing variants."""
    plt = _pyplot()
    if not rows:
        return []
    labels = [str(row.get("label")) for row in rows]
    values = [float(row.get("detection_coverage") or 0.0) for row in rows]
    fig, ax = plt.subplots(figsize=(10, max(3.5, 0.6 * len(rows) + 1.8)))
    positions = np.arange(len(rows))
    colors = [
        "tab:red" if (row.get("diagnostic_only") is False and float(row.get("detection_coverage") or 0.0) < 0.5)
        else ("tab:orange" if row.get("diagnostic_only") else "tab:blue")
        for row in rows
    ]
    bars = ax.barh(positions, values, color=colors)
    for bar, row, value in zip(bars, rows, values):
        ax.text(
            min(0.98, value + 0.01),
            bar.get_y() + bar.get_height() / 2.0,
            f"{row.get('images_embedded')}/{row.get('images_considered')} ({value * 100:.1f}%)",
            va="center",
            fontsize=8,
        )
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.28)
    ax.set_xlabel("Share of images with an embedded face")
    ax.set_title(title)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    path = Path(str(output_prefix) + ".png")
    save_figure(fig, path)
    plt.close(fig)
    return [str(path)]
