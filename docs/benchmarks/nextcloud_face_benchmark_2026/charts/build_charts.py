#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the charts for the local Nextcloud smart-face-recognition benchmark.

All values are read from the anonymized summary files in ``../data``.
Run from anywhere with the repository virtual environment:

    python3 docs/benchmarks/nextcloud_face_benchmark_2026/charts/build_charts.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Patch

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
OUT = HERE

OLD = "#A84A4A"
OLD_AUTO = "#C38A35"
NEW = "#187A68"
INK = "#14212B"
MUTED = "#5B6773"
GRID = "#DCE3E8"
BG = "#F4F7F9"
CARD = "#FFFFFF"
SPLIT = "#D89B2E"
KEPT = "#187A68"
LOST = "#D6DEE5"


def load(name: str) -> dict:
    with (DATA / name).open(encoding="utf-8") as fh:
        return json.load(fh)


def pct(value: float | None) -> float:
    return 100.0 * float(value or 0.0)


def assigned_rate(data: dict) -> float:
    total = float(data.get("source_images") or data.get("labelled_detections") or 0)
    return float(data.get("assigned_detections") or 0) / total if total else 0.0


def unassigned_rate(data: dict) -> float:
    return 1.0 - assigned_rate(data)


def style_axis(ax, grid_axis: str = "x") -> None:
    ax.set_facecolor(CARD)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#C4CDD5")
    ax.tick_params(colors=MUTED, labelsize=9.5)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def header(fig, title: str, subtitle: str, *, title_size: float = 23) -> None:
    fig.text(0.045, 0.965, title, fontsize=title_size, fontweight="bold", color=INK, va="top")
    fig.text(0.045, 0.922, subtitle, fontsize=10.5, color=MUTED, va="top")


def footer(fig, text: str) -> None:
    fig.text(0.045, 0.025, text, fontsize=8.2, color=MUTED, va="bottom")


def kpi_card(fig, x: float, width: float, label: str, before: str, after: str, delta: str) -> None:
    ax = fig.add_axes([x, 0.735, width, 0.16])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(
        FancyBboxPatch(
            (0.012, 0.04),
            0.976,
            0.92,
            boxstyle="round,pad=0.008,rounding_size=0.045",
            facecolor=CARD,
            edgecolor="#D9E1E7",
            linewidth=1.0,
        )
    )
    ax.add_patch(plt.Rectangle((0.012, 0.90), 0.976, 0.06, color=NEW, alpha=0.85))
    ax.text(0.06, 0.73, label.upper(), fontsize=8.2, fontweight="bold", color=MUTED, va="center")
    ax.text(0.06, 0.39, before, fontsize=15, color=OLD, va="center")
    ax.text(0.34, 0.39, "→", fontsize=13, color=MUTED, va="center")
    ax.text(0.47, 0.37, after, fontsize=24, fontweight="bold", color=NEW, va="center")
    ax.text(0.06, 0.12, delta, fontsize=8.8, color=NEW, va="center")


def build_headline(old: dict, old_auto: dict, new: dict) -> None:
    fig = plt.figure(figsize=(15, 9.4), facecolor=BG)
    header(
        fig,
        "Nextcloud face grouping: old PHP HDBSCAN vs smart-face-recognition",
        "Local Nextcloud benchmark · 1,383 high-resolution images · 475 anonymized identities · 2026-12-20",
    )

    cards = [
        (
            "Ungrouped main faces",
            f"{pct(unassigned_rate(old)):.1f}%",
            f"{pct(unassigned_rate(new)):.1f}%",
            f"{pct(unassigned_rate(new)) - pct(unassigned_rate(old)):+.1f} pp",
        ),
        (
            "Identities fully intact",
            f"{pct(old['identities_fully_intact_rate']):.1f}%",
            f"{pct(new['identities_fully_intact_rate']):.1f}%",
            f"{pct(new['identities_fully_intact_rate']) - pct(old['identities_fully_intact_rate']):+.1f} pp",
        ),
        (
            "Same-identity pairs kept",
            f"{pct(old['pairwise_recall']):.1f}%",
            f"{pct(new['pairwise_recall']):.1f}%",
            f"{pct(new['pairwise_recall']) - pct(old['pairwise_recall']):+.1f} pp",
        ),
        (
            "Pairwise F1",
            f"{old['pairwise_f1']:.3f}",
            f"{new['pairwise_f1']:.3f}",
            f"{new['pairwise_f1'] - old['pairwise_f1']:+.3f}",
        ),
    ]
    gap = 0.018
    width = (0.91 - 3 * gap) / 4
    for idx, card in enumerate(cards):
        kpi_card(fig, 0.045 + idx * (width + gap), width, *card)

    fig.text(0.045, 0.675, "1) Faces and identities", fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.56, 0.675, "2) Pairwise grouping quality", fontsize=13.5, fontweight="bold", color=INK, va="top")

    series = [
        ("Old PHP HDBSCAN (single pass)", old),
        ("Old PHP HDBSCAN (automatic upload)", old_auto),
        ("New smart-face-recognition", new),
    ]
    colors = [OLD, OLD_AUTO, NEW]

    ax = fig.add_axes([0.185, 0.14, 0.335, 0.47])
    style_axis(ax)
    metrics = [
        ("Main faces assigned ↑", assigned_rate),
        ("Main faces ungrouped ↓", unassigned_rate),
        ("Identities fully intact ↑", lambda d: d["identities_fully_intact_rate"]),
        ("Identities all noise ↓", lambda d: d["identities_all_noise_rate"]),
    ]
    bar_h = 0.22
    for idx, ((label, data), color) in enumerate(zip(series, colors)):
        offset = (idx - 1) * bar_h * 1.16
        for pos, (_, getter) in enumerate(metrics):
            value = pct(getter(data))
            ypos = (len(metrics) - 1 - pos) + offset
            ax.barh(ypos, value, height=bar_h, color=color, label=label if pos == 0 else None)
            ax.text(value + 1.4, ypos, f"{value:.1f}%", va="center", fontsize=8.2, color=INK)
    ax.set_yticks(range(len(metrics))[::-1])
    ax.set_yticklabels([m[0] for m in metrics], fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent", fontsize=9.2, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, 1.14), ncol=1, frameon=False, fontsize=8.4)

    ax2 = fig.add_axes([0.62, 0.14, 0.335, 0.47])
    style_axis(ax2)
    pair_metrics = [
        ("Pairwise precision ↑", "pairwise_precision"),
        ("Pairwise recall ↑", "pairwise_recall"),
        ("Pairwise F1 ↑", "pairwise_f1"),
    ]
    bar_h2 = 0.22
    for idx, ((label, data), color) in enumerate(zip(series, colors)):
        offset = (idx - 1) * bar_h2 * 1.16
        for pos, (_, key) in enumerate(pair_metrics):
            value = pct(data[key])
            ypos = (len(pair_metrics) - 1 - pos) + offset
            ax2.barh(ypos, value, height=bar_h2, color=color)
            ax2.text(value + 1.4, ypos, f"{value:.1f}%", va="center", fontsize=8.2, color=INK)
    ax2.set_yticks(range(len(pair_metrics))[::-1])
    ax2.set_yticklabels([m[0] for m in pair_metrics], fontsize=9.4, color=INK)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0, 113)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Percent", fontsize=9.2, color=MUTED)
    fig.text(
        0.62,
        0.085,
        "Pairwise precision 100% = no wrong merges. 0 mixed clusters in every run.\n"
        "New: 9 split identities (all 4–8 photos); old: 434 identities with no group at all.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(
        fig,
        "Source: data/baseline_old_hdbscan*.json and data/baseline_smartface_package.json · "
        "metrics on the 1,383 main benchmark faces (extra detections counted separately)",
    )
    fig.savefig(OUT / "01_headline_improvement.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_identity_sizes(old: dict, old_auto: dict, new: dict) -> None:
    fig = plt.figure(figsize=(15, 7.8), facecolor=BG)
    header(
        fig,
        "Grouping outcomes by identity size",
        "Share of identities per outcome bucket · old PHP HDBSCAN vs new smart-face-recognition grouping",
    )

    systems = [
        ("Old single pass", old),
        ("Old automatic", old_auto),
        ("New smart-face", new),
    ]
    buckets = [
        ("2", "2 photos"),
        ("3", "3 photos"),
        ("4-8", "4–8 photos"),
    ]

    for idx, (bucket, title) in enumerate(buckets):
        ax = fig.add_axes([0.185 + idx * 0.265, 0.19, 0.235, 0.53])
        style_axis(ax)
        b0 = systems[0][1]["by_identity_size"][bucket]
        ax.set_title(
            f"{title}  ·  {b0['identities']} identities  ·  {b0['faces']} faces",
            loc="left",
            fontsize=11.5,
            fontweight="bold",
            color=INK,
            pad=10,
        )
        y_positions = [2, 1, 0]
        for (name, data), ypos in zip(systems, y_positions):
            bucket_data = data["by_identity_size"][bucket]
            identities = bucket_data["identities"]
            parts = [
                (bucket_data["fully_intact"] / identities * 100.0, NEW, "Fully intact"),
                (bucket_data["split"] / identities * 100.0, SPLIT, "Split into 2+ groups"),
                (bucket_data["all_noise"] / identities * 100.0, OLD, "All noise / ungrouped"),
            ]
            left = 0.0
            for value, color, part_name in parts:
                if value <= 0:
                    continue
                ax.barh(
                    ypos,
                    value,
                    left=left,
                    height=0.56,
                    color=color,
                    edgecolor="white",
                    linewidth=0.9,
                )
                if value >= 8:
                    ax.text(
                        left + value / 2,
                        ypos,
                        f"{value:.1f}%",
                        ha="center",
                        va="center",
                        fontsize=8.8,
                        color="white",
                        fontweight="bold",
                    )
                left += value
        ax.set_yticks(y_positions)
        if idx == 0:
            ax.set_yticklabels([s[0] for s in systems], fontsize=9.6, color=INK)
            ax.tick_params(axis="y", length=0)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 100)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
        ax.grid(axis="y", visible=False)

    handles = [
        Patch(facecolor=NEW, label="Fully intact (all faces in one group)"),
        Patch(facecolor=SPLIT, label="Split into 2+ groups"),
        Patch(facecolor=OLD, label="All faces ungrouped / noise"),
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.075),
        ncol=3,
        frameon=False,
        fontsize=9.2,
    )
    footer(
        fig,
        "Old system: 0 of 200 two-photo and 0 of 190 three-photo identities got a group in both runs. "
        "New: 1,380 of 1,383 main faces assigned; 2 extreme close-ups missed; 9 of 85 four-to-eight-photo identities split.",
    )
    fig.savefig(OUT / "02_identity_size_outcomes.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_pairwise(old: dict, old_auto: dict, new: dict) -> None:
    fig = plt.figure(figsize=(15, 7.5), facecolor=BG)
    header(
        fig,
        "Pairwise grouping quality",
        "Same-identity image pairs are the positive class · false merges are different-identity pairs in one group",
    )
    series = [
        ("Old PHP HDBSCAN (single pass)", old),
        ("Old PHP HDBSCAN (automatic upload)", old_auto),
        ("New smart-face-recognition", new),
    ]
    colors = [OLD, OLD_AUTO, NEW]

    fig.text(0.045, 0.865, "1) Precision, recall and F1", fontsize=13, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.065, 0.17, 0.45, 0.58])
    style_axis(ax, grid_axis="y")
    metric_keys = ["pairwise_precision", "pairwise_recall", "pairwise_f1"]
    metric_labels = ["Precision", "Recall", "F1"]
    x = np.arange(len(metric_keys))
    width = 0.24
    legend_names = ["Old single pass", "Old automatic", "New smart-face"]
    for idx, ((name, data), color) in enumerate(zip(series, colors)):
        values = [pct(data[key]) for key in metric_keys]
        positions = x + (idx - 1) * width
        ax.bar(positions, values, width=width * 0.92, color=color, label=legend_names[idx])
        for pos, value in zip(positions, values):
            ax.text(pos, value + 2.0, f"{value:.1f}%", ha="center", va="bottom", fontsize=8.4, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, fontsize=10.5, color=INK)
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("Percent", fontsize=9.5, color=MUTED)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False, fontsize=8.4)

    old_total = old["pairwise_noise_as_singletons"]["true_same_identity_pairs"]
    new_total = new["pairwise_noise_as_singletons"]["true_same_identity_pairs"]
    fig.text(
        0.57,
        0.865,
        f"2) Same-identity pairs (old: {old_total:,} · new: {new_total:,})",
        fontsize=13,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax2 = fig.add_axes([0.70, 0.17, 0.26, 0.58])
    style_axis(ax2)
    total = max(old_total, new_total)
    y_positions = [2, 1, 0]
    for (name, data), ypos, color in zip(series, y_positions, colors):
        block = data["pairwise_noise_as_singletons"]
        tp = block["tp_pairs"]
        fn = block["fn_pairs"]
        block_total = block["true_same_identity_pairs"]
        ax2.barh(ypos, tp, height=0.55, color=color, edgecolor="white", linewidth=0.8)
        ax2.barh(ypos, fn, left=tp, height=0.55, color=LOST, edgecolor="white", linewidth=0.8)
        ax2.text(tp / 2, ypos, f"{tp:,} kept", va="center", ha="center", fontsize=8.5, color="white", fontweight="bold")
        if fn > 100:
            ax2.text(tp + fn / 2, ypos, f"{fn:,} lost", va="center", ha="center", fontsize=8.8, color=INK)
        else:
            ax2.text(block_total + 20, ypos, f"{fn} lost", va="center", ha="left", fontsize=8.6, color=MUTED)
    ax2.set_yticks(y_positions)
    ax2.set_yticklabels([s[0] for s in series], fontsize=9.0, color=INK)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0, total * 1.11)
    ax2.set_xticks([0, 500, 1000, 1500])
    ax2.set_xlabel("Image pairs", fontsize=9.5, color=MUTED)
    ax2.grid(axis="y", visible=False)

    fig.text(
        0.065,
        0.095,
        f"False-positive pairs (wrong merges): 0 in all runs. New run: 1,381 of 1,383 main faces detected ({new_total:,} true pairs), "
        f"{new['pairwise_noise_as_singletons']['tp_pairs']:,} kept, {new['pairwise_noise_as_singletons']['fn_pairs']} lost because 9 identities are split into two groups.",
        fontsize=8.8,
        color=MUTED,
        va="top",
    )
    footer(fig, "Source: pairwise_noise_as_singletons in the baseline JSON files (noise faces count as singletons)")
    fig.savefig(OUT / "03_pairwise_quality.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_cluster_sizes(old: dict, old_auto: dict, new: dict) -> None:
    fig = plt.figure(figsize=(15, 7.5), facecolor=BG)
    header(
        fig,
        "Cluster size distribution",
        "Number of main-face clusters by number of faces · 3 systems on the same 1,383 images",
    )
    series = [
        ("Old PHP HDBSCAN (single pass)", old),
        ("Old PHP HDBSCAN (automatic upload)", old_auto),
        ("New smart-face-recognition", new),
    ]
    colors = [OLD, OLD_AUTO, NEW]
    sizes = [str(n) for n in range(2, 9)]
    x = np.arange(len(sizes))
    width = 0.26

    ax = fig.add_axes([0.065, 0.19, 0.9, 0.56])
    style_axis(ax, grid_axis="y")
    max_value = 0
    for idx, ((name, data), color) in enumerate(zip(series, colors)):
        dist = data["cluster_size_distribution"]
        values = [int(dist.get(size, 0)) for size in sizes]
        max_value = max(max_value, max(values))
        positions = x + (idx - 1) * width
        ax.bar(
            positions,
            values,
            width=width * 0.94,
            color=color,
            label=f"{name} ({data['clusters_created']} clusters)",
        )
        for pos, value in zip(positions, values):
            if value > 0:
                ax.text(pos, value + max_value * 0.015, str(value), ha="center", va="bottom", fontsize=8.0, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{size} faces" for size in sizes], fontsize=9.8, color=INK)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Clusters", fontsize=9.8, color=MUTED)
    ax.set_ylim(0, max_value * 1.18)
    ax.legend(loc="upper right", frameon=False, fontsize=9.0)

    new_dist = new["cluster_size_distribution"]
    fig.text(
        0.065,
        0.095,
        f"Old HDBSCAN cannot form clusters below 4–5 faces. New grouping creates {new_dist.get('2', 0)} two-face and {new_dist.get('3', 0)} three-face clusters,\n"
        f"matching the 200 two-photo and 190 three-photo identities except 2 extreme close-up faces undetected (one 2-photo identity all noise). New DB total: {new['clusters_created'] + 1} clusters ({new['clusters_created']} with main faces + 1 extra-only).",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: cluster_size_distribution in the baseline JSON files")
    fig.savefig(OUT / "04_cluster_size_distribution.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_detections(old: dict, old_auto: dict, new: dict) -> None:
    fig = plt.figure(figsize=(15, 6.8), facecolor=BG)
    header(
        fig,
        "Stored detections and clusters",
        "Same 1,383 images and 475 identities · detection count and number of groups with benchmark main faces",
    )
    series = [
        ("Old PHP HDBSCAN (single pass)", old),
        ("Old PHP HDBSCAN (automatic upload)", old_auto),
        ("New smart-face-recognition", new),
    ]
    colors = [OLD, OLD_AUTO, NEW]

    fig.text(0.045, 0.84, "1) Stored face detections", fontsize=13, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.17, 0.18, 0.38, 0.56])
    style_axis(ax)
    y_positions = [2, 1, 0]
    for (name, data), ypos, color in zip(series, y_positions, colors):
        main_faces = data["labelled_detections"]
        extra = data["extra_unlabelled_detections"]
        ax.barh(ypos, main_faces, height=0.55, color=color, edgecolor="white", linewidth=0.8)
        ax.barh(ypos, extra, left=main_faces, height=0.55, color="#D89B2E", edgecolor="white", linewidth=0.8)
        ax.text(main_faces + extra + 18, ypos, f"{data['detections_total']:,}", va="center", fontsize=9.0, color=INK, fontweight="bold")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(
        ["Old PHP HDBSCAN\n(single pass)", "Old PHP HDBSCAN\n(automatic upload)", "New smart-face\nrecognition"],
        fontsize=9.3,
        color=INK,
    )
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1550)
    ax.set_xlabel("Detections", fontsize=9.5, color=MUTED)
    ax.legend(
        handles=[
            Patch(
                facecolor=NEW,
                label=f"Labelled main faces ({old['labelled_detections']:,} / {old_auto['labelled_detections']:,} / {new['labelled_detections']:,})",
            ),
            Patch(
                facecolor="#D89B2E",
                label=f"Extra unlabelled detections ({old['extra_unlabelled_detections']} / {old_auto['extra_unlabelled_detections']} / {new['extra_unlabelled_detections']})",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.17),
        ncol=1,
        frameon=False,
        fontsize=8.4,
    )

    fig.text(0.57, 0.84, "2) Clusters with benchmark main faces", fontsize=13, fontweight="bold", color=INK, va="top")
    ax2 = fig.add_axes([0.66, 0.18, 0.3, 0.56])
    style_axis(ax2, grid_axis="y")
    counts = [data["clusters_created"] for _, data in series]
    x = np.arange(len(series))
    ax2.bar(x, counts, width=0.55, color=colors)
    for pos, value in zip(x, counts):
        ax2.text(pos, value + max(counts) * 0.015, str(value), ha="center", va="bottom", fontsize=9.2, color=INK, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["Old\nsingle pass", "Old\nautomatic", "New\nsmart-face"], fontsize=9.1, color=INK)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Clusters", fontsize=9.5, color=MUTED)
    ax2.set_ylim(0, max(counts) * 1.16)

    fig.text(
        0.045,
        0.095,
        f"New run: {new['extra_unlabelled_detections']} extra detections on {new['files_with_multiple_detections']} images (old: {old['extra_unlabelled_detections']} extra on 3 images); {new['images_without_detection']} main faces not detected at min 0.60.\n"
        f"Extra boxes are unlabelled and excluded from identity metrics; the bridge filters boxes below 3% normalized width or height. New DB total: {new['clusters_created'] + 1} clusters, {new['clusters_created']} with main faces.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: baseline_old_hdbscan*.json and baseline_smartface_package.json")
    fig.savefig(OUT / "05_detections_and_clusters.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_false_positives() -> None:
    data = load("false_positive_validation.json")
    validation = data["validation"]
    configs = validation["configs"]
    total_images = int(validation["images"])

    fig = plt.figure(figsize=(15, 8.6), facecolor=BG)
    header(
        fig,
        "False face detections on non-face images",
        f"{total_images} non-face validation images · maps, charts, logos, icons, screenshots, document pages · local run {validation['date']}",
    )

    old_cfg = next(c for c in configs if c["id"] == "old_production_auto")
    new_cfg = next(c for c in configs if c["id"] == "retinaface_060")
    cards = [
        (
            "False boxes",
            str(old_cfg["false_boxes"]),
            str(new_cfg["false_boxes"]),
            f"-{old_cfg['false_boxes']} boxes on {total_images} images",
        ),
        (
            "Images with false faces",
            f"{old_cfg['images_with_false_boxes']} / {total_images}",
            f"{new_cfg['images_with_false_boxes']} / {total_images}",
            "all false detections removed",
        ),
    ]
    benchmark = validation.get("benchmark") or {}
    if benchmark.get("main_faces_kept"):
        total_faces = int(benchmark.get("main_faces_total", benchmark["main_faces_kept"]))
        lost_faces = int(benchmark.get("main_faces_lost", total_faces - benchmark["main_faces_kept"]))
        cards.append(
            (
                "Benchmark main faces kept",
                f"{total_faces:,}",
                f"{benchmark['main_faces_kept']:,}",
                f"{lost_faces} extreme close-ups missed at min 0.60",
            )
        )
    gap = 0.018
    width = (0.91 - (len(cards) - 1) * gap) / len(cards)
    for idx, card in enumerate(cards):
        kpi_card(fig, 0.045 + idx * (width + gap), width, *card)

    fig.text(
        0.045,
        0.675,
        "False boxes by detector configuration (lower is better)",
        fontsize=13.5,
        fontweight="bold",
        color=INK,
        va="top",
    )

    ax = fig.add_axes([0.285, 0.24, 0.66, 0.42])
    style_axis(ax)
    colors = {
        "old_production_auto": OLD,
        "opencv_only": "#B85C4A",
        "mtcnn_only": OLD_AUTO,
        "retinaface_045": SPLIT,
        "retinaface_060": NEW,
    }
    y_positions = list(range(len(configs)))[::-1]
    max_boxes = max(int(c["false_boxes"]) for c in configs)
    for cfg, ypos in zip(configs, y_positions):
        boxes = int(cfg["false_boxes"])
        color = colors.get(cfg["id"], MUTED)
        ax.barh(ypos, boxes, height=0.56, color=color)
        if boxes:
            ax.text(
                boxes + max_boxes * 0.018,
                ypos,
                f"{boxes} {'box' if boxes == 1 else 'boxes'}",
                va="center",
                fontsize=9.4,
                color=INK,
                fontweight="bold" if cfg["id"] == "old_production_auto" else "normal",
            )
        else:
            ax.text(
                max_boxes * 0.018,
                ypos,
                "0 boxes",
                va="center",
                fontsize=9.6,
                color=NEW,
                fontweight="bold",
            )
        if "images_with_false_boxes" in cfg:
            ax.text(
                max_boxes * 0.018 + max_boxes * 0.17,
                ypos,
                f"({cfg['images_with_false_boxes']} of {total_images} images affected)",
                va="center",
                fontsize=8.6,
                color=MUTED if cfg["id"] != "old_production_auto" else INK,
            )
    ax.set_yticks(y_positions)
    ax.set_yticklabels([c["label"] for c in configs], fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max_boxes * 1.42)
    ax.set_xlabel("False face detections on non-face images", fontsize=9.5, color=MUTED)
    ax.grid(axis="y", visible=False)

    fig.text(
        0.045,
        0.165,
        "Old production config: 9 false boxes on 3 of 45 images (2 coat of arms, 3 map, 4 statistics). OpenCV Haar reported scores 0.94-0.98; real OpenCV faces scored lower.",
        fontsize=8.8,
        color=MUTED,
        va="top",
    )
    fig.text(
        0.045,
        0.128,
        "New detection: RetinaFace only, min_confidence 0.60, secondary/tiling off, backend + confidence filter in smart_face.py. Package 1.5.1 also disables uncalibrated fallbacks at the source.",
        fontsize=8.8,
        color=MUTED,
        va="top",
    )
    footer(
        fig,
        "Source: data/false_positive_validation.json · local non-face validation run · benchmark main faces: 1,381 of 1,383 detected at min 0.60",
    )
    fig.savefig(OUT / "06_false_positives.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_post_filter() -> None:
    data = load("detection_filter_benchmark.json")
    detection = data["detection"]
    grouping = data["grouping"]["result"]
    timing = data["timing"]
    config = data["config"]

    fig = plt.figure(figsize=(15, 7.6), facecolor=BG)
    header(
        fig,
        "Post-filter detection and grouping benchmark (offline)",
        f"{detection['images_processed']:,} images · production integration filter with package {config['package_version']} · "
        f"RetinaFace only, min {config['min_confidence']:.2f}, landmark visibility filter",
    )

    fig.text(
        0.045,
        0.80,
        "1) Detection candidates and filter decisions",
        fontsize=13,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax = fig.add_axes([0.2, 0.2, 0.37, 0.52])
    style_axis(ax)
    raw = detection["raw_candidates"]
    accepted = detection["accepted_detections"]
    main = detection["main_faces_detected"]
    extra = detection["extra_detections"]
    missed = detection["main_faces_missed"]
    rejected = detection["rejected_candidates"]
    expected_main = main + missed
    labels = [
        "Rejected by filter",
        "Expected main faces",
        "Accepted detections",
        "Raw candidates",
    ]
    y_positions = [0, 1, 2, 3]
    # Raw candidates
    ax.barh(3, raw, height=0.5, color="#5B6773", edgecolor="white", linewidth=0.8)
    # Accepted: main + extra
    ax.barh(2, main, height=0.5, color=NEW, edgecolor="white", linewidth=0.8)
    ax.barh(2, extra, left=main, height=0.5, color="#D89B2E", edgecolor="white", linewidth=0.8)
    # Expected main: detected + missed
    ax.barh(1, main, height=0.5, color=NEW, edgecolor="white", linewidth=0.8)
    ax.barh(1, missed, left=main, height=0.5, color=OLD, edgecolor="white", linewidth=0.8)
    # Rejected: all_landmarks_outside_image
    rejected_color = "#7c3aed"
    ax.barh(0, rejected, height=0.5, color=rejected_color, edgecolor="white", linewidth=0.8)
    totals = [rejected, expected_main, accepted, raw]
    for ypos, total in zip(y_positions, totals):
        ax.text(total + 18, ypos, f"{total:,}", va="center", fontsize=9.2, color=INK, fontweight="bold")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels, fontsize=9.3, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(raw, 1) * 1.14)
    ax.set_xlabel("Face candidates", fontsize=9.5, color=MUTED)
    fig.legend(
        handles=[
            Patch(facecolor=NEW, label=f"Main faces matched: {main:,} / {expected_main:,}"),
            Patch(facecolor="#D89B2E", label=f"Extra detections: {extra}"),
            Patch(facecolor=OLD, label=f"Missed main faces: {missed}"),
            Patch(facecolor="#7c3aed", label=f"Rejected (all landmarks outside): {rejected}"),
        ],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=4,
        frameon=False,
        fontsize=8.5,
    )

    fig.text(
        0.61,
        0.80,
        "2) Offline grouping outcomes",
        fontsize=13,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax2 = fig.add_axes([0.69, 0.30, 0.27, 0.42])
    style_axis(ax2, grid_axis="y")
    outcome_labels = ["Fully intact", "Split", "All noise"]
    outcome_values = [
        grouping["identities_fully_intact"],
        grouping["identities_split"],
        grouping["identities_all_noise"],
    ]
    outcome_colors = [NEW, SPLIT, OLD]
    x = np.arange(len(outcome_labels))
    ax2.bar(x, outcome_values, width=0.55, color=outcome_colors)
    for pos, value in zip(x, outcome_values):
        ax2.text(pos, value + 10, str(value), ha="center", va="bottom", fontsize=9.2, color=INK, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(outcome_labels, fontsize=9.1, color=INK)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Identities", fontsize=9.5, color=MUTED)
    ax2.set_ylim(0, max(outcome_values) * 1.18)
    fig.text(
        0.61,
        0.20,
        f"Pairwise precision {grouping['pairwise_precision']:.3f} · recall {grouping['pairwise_recall']:.3f} · F1 {grouping['pairwise_f1']:.3f}\n"
        f"{grouping['clusters_created']} clusters · {grouping['assigned_detections']:,} assigned · {grouping['ungrouped_detections']} ungrouped · {grouping['mixed_clusters']} mixed clusters",
        fontsize=8.8,
        color=INK,
        va="top",
        linespacing=1.4,
    )
    fig.text(
        0.045,
        0.105,
        f"Offline CPU run: {timing['wall_seconds']:.0f} s wall with {timing['workers']} workers x {config['worker_threads']} threads "
        f"({timing['images_per_second']:.2f} images/s, p50 {timing['image_seconds_p50']:.2f} s/image); "
        f"{detection['boxes_out_of_normalized_bounds']} boxes outside [0, 1], {detection['boxes_clamped']} clamped.\n"
        f"Detection snapshot: {grouping['detections_total']:,} detections, {grouping['extra_unlabelled_detections']} extra detections; "
        f"same grouping configuration as the live bridge (threshold {data['grouping']['config']['threshold']}, margin {data['grouping']['config']['margin']}, core_min_size {data['grouping']['config']['core_min_size']}).",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: data/detection_filter_benchmark.json · no images, embeddings or database rows changed")
    fig.savefig(OUT / "07_post_filter_benchmark.png", dpi=160, facecolor=BG)
    plt.close(fig)


def _load_extension(name: str) -> dict:
    return load(f"extension/{name}")


def build_extension_grouping() -> None:
    datasets = [
        ("CelebA remaining", "celeb", "502 images · 407 identities"),
        ("LFW subset", "lfw", "544 images · 185 identities"),
        ("CASIA aligned", "casia", "400 images · 100 identities"),
        ("CFP pose stress", "cfp", "280 images · 20 identities"),
        ("Combined extension", "ext_grouping", "1,726 images · 712 identities"),
        ("Extended CelebA", "celeb_extended", "1,885 images · 494 identities"),
    ]
    results = {}
    for _label, key, _sub in datasets:
        path = DATA / "extension" / f"{key}.json"
        if not path.exists():
            return
        results[key] = _load_extension(f"{key}.json")

    fig = plt.figure(figsize=(15, 9.0), facecolor=BG)
    header(
        fig,
        "Extension benchmark: more images and four new test datasets",
        "Live Nextcloud Recognize library after adding 1,726 grouping images (plus 80 WIDER multi-face images) · 2026-12-21",
    )

    combined = results["ext_grouping"]
    cards = [
        ("Grouping images added", "0", "1,726", "+80 WIDER detection-only images"),
        ("Anonymized identities added", "0", str(combined["source_identities"]), "four datasets, no identity hints"),
        (
            "Main faces assigned",
            "-",
            f"{pct(combined['assigned_detections'] / combined['source_images']):.1f}%",
            f"{combined['assigned_detections']:,} / {combined['source_images']:,}",
        ),
        (
            "Pairwise F1",
            "-",
            f"{combined['pairwise_f1']:.3f}",
            f"precision {combined['pairwise_precision']:.3f} · mixed clusters {combined['mixed_clusters']}",
        ),
    ]
    gap = 0.018
    width = (0.91 - 3 * gap) / 4
    for idx, card in enumerate(cards):
        kpi_card(fig, 0.045 + idx * (width + gap), width, *card)

    fig.text(0.045, 0.675, "1) Grouping quality per dataset", fontsize=13.5, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.205, 0.16, 0.43, 0.48])
    style_axis(ax)
    labels = [d[0] for d in datasets]
    ypositions = np.arange(len(datasets))[::-1]
    assigned = [pct(results[k]["assigned_detections"] / results[k]["source_images"]) for _, k, _ in datasets]
    intact = [pct(results[k]["identities_fully_intact_rate"]) for _, k, _ in datasets]
    h = 0.34
    ax.barh(ypositions + h / 2, assigned, height=h, color=NEW, label="Main faces assigned")
    ax.barh(ypositions - h / 2, intact, height=h, color="#6FAE9E", label="Identities fully intact")
    for y, a, i in zip(ypositions, assigned, intact):
        ax.text(a + 1.3, y + h / 2, f"{a:.1f}%", va="center", fontsize=7.8, color=INK)
        ax.text(i + 1.3, y - h / 2, f"{i:.1f}%", va="center", fontsize=7.8, color=INK)
    ax.set_yticks(ypositions)
    ax.set_yticklabels(labels, fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent", fontsize=9.2, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, frameon=False, fontsize=8.4)

    fig.text(0.64, 0.675, "2) Identity outcomes", fontsize=13.5, fontweight="bold", color=INK, va="top")
    ax2 = fig.add_axes([0.72, 0.30, 0.25, 0.34])
    style_axis(ax2, grid_axis="y")
    full = [results[k]["identities_fully_intact"] for _, k, _ in datasets]
    split = [results[k]["identities_split"] for _, k, _ in datasets]
    noise = [results[k]["identities_all_noise"] for _, k, _ in datasets]
    nodet = [results[k]["identities_no_detection"] for _, k, _ in datasets]
    x = np.arange(len(datasets))
    ax2.bar(x, full, color=NEW, label="Fully intact")
    bottom = np.array(full, dtype=float)
    ax2.bar(x, split, bottom=bottom, color=SPLIT, label="Split")
    bottom += np.array(split, dtype=float)
    ax2.bar(x, noise, bottom=bottom, color=OLD, label="All noise")
    bottom += np.array(noise, dtype=float)
    ax2.bar(x, nodet, bottom=bottom, color=LOST, label="No detection")
    ax2.set_xticks(x)
    ax2.set_xticklabels([d[0].split()[0] for d in datasets], rotation=35, ha="right", fontsize=8.4, color=INK)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Identities", fontsize=9.2, color=MUTED)
    ax2.set_ylim(0, max(np.array(full) + np.array(split) + np.array(noise) + np.array(nodet)) * 1.20)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.6)

    fig.text(
        0.045,
        0.10,
        f"Combined extension: {combined['identities_fully_intact']} / {combined['identities_detected']} detected identities fully intact, "
        f"{combined['identities_split']} split, {combined['identities_all_noise']} all noise, {combined['identities_no_detection']} no detection; "
        f"{combined['extra_unlabelled_detections']} extra detections, {combined['mixed_clusters']} mixed clusters ({combined['mixed_cluster_faces']} faces).\n"
        f"Extended CelebA: original 1,383 images + 502 remaining CelebA images (494 identities). LFW/CASIA/CFP are new datasets; "
        f"CFP has no detector pre-screening and reflects pose-hard misses.\n"
        f"All images live in Photos/FaceBenchmark-2026-Ext/ and were processed by the same production ExApp and grouping bridge.",
        fontsize=8.1,
        color=MUTED,
        va="top",
        linespacing=1.35,
    )
    footer(fig, "Source: data/extension/*.json · live Nextcloud run 2026-12-21 · no images or embeddings committed")
    fig.savefig(OUT / "08_extension_grouping.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_extension_detection() -> None:
    data_path = DATA / "extension" / "detection_analysis.json"
    wider_path = DATA / "extension" / "wider.json"
    if not data_path.exists() or not wider_path.exists():
        return
    analysis = json.loads(data_path.read_text(encoding="utf-8"))
    wider = json.loads(wider_path.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(15, 7.6), facecolor=BG)
    header(
        fig,
        "Extension detection and WIDER multi-face stress test",
        "Main-face recall against expected/fiducial boxes (IoU ≥ 0.5) and WIDER annotated face matching",
    )
    names = ["celeb", "lfw", "casia", "cfp"]
    labels = ["CelebA remaining", "LFW subset", "CASIA aligned", "CFP pose stress"]
    recalls = [pct(analysis[n]["main_face_detection_recall"]) for n in names]
    no_det = [pct(analysis[n]["images_without_detection"] / analysis[n]["images"]) for n in names]

    fig.text(0.045, 0.83, "1) Main-face detection recall per dataset", fontsize=13, fontweight="bold", color=INK, va="top")
    ax = fig.add_axes([0.20, 0.22, 0.40, 0.54])
    style_axis(ax)
    y = np.arange(len(names))[::-1]
    ax.barh(y + 0.18, recalls, height=0.33, color=NEW, label="Main face matched (IoU ≥ 0.5)")
    ax.barh(y - 0.18, no_det, height=0.33, color=OLD, label="Images without detection")
    for yy, r, n in zip(y, recalls, no_det):
        ax.text(r + 1.2, yy + 0.18, f"{r:.1f}%", va="center", fontsize=8.3, color=INK)
        ax.text(n + 1.2, yy - 0.18, f"{n:.1f}%", va="center", fontsize=8.3, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 113)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent of images", fontsize=9.2, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncol=1, frameon=False, fontsize=8.2)

    fig.text(0.63, 0.83, "2) WIDER multi-face detection (80 images, 318 faces)", fontsize=13, fontweight="bold", color=INK, va="top")
    ax2 = fig.add_axes([0.70, 0.22, 0.26, 0.54])
    style_axis(ax2, grid_axis="y")
    vals = [
        ("GT faces", wider["gt_faces"], LOST),
        ("Detections", wider["detections"], MUTED),
        ("Matched TP", wider["matched_tp_all_gt"], NEW),
        ("False pos.", wider["unmatched_detections_fp"], OLD),
        ("Missed FN", wider["unmatched_gt_fn_all_gt"], SPLIT),
    ]
    x = np.arange(len(vals))
    ax2.bar(x, [v[1] for v in vals], color=[v[2] for v in vals], width=0.62)
    for pos, (_label, value, _color) in enumerate(vals):
        ax2.text(pos, value + max(v[1] for v in vals) * 0.015, str(value), ha="center", va="bottom", fontsize=9.0, color=INK, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([v[0] for v in vals], fontsize=8.4, color=INK)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylabel("Boxes", fontsize=9.2, color=MUTED)
    ax2.set_ylim(0, max(v[1] for v in vals) * 1.18)

    cfp_pose = analysis["cfp"].get("by_cfp_pose", {})
    pose_text = ""
    if cfp_pose:
        parts = [f"{pose}: {pct(v['main_detection_recall']):.1f}% ({v['main_matched']}/{v['images']})" for pose, v in cfp_pose.items()]
        pose_text = "CFP pose recall: " + " · ".join(parts) + ". "
    fig.text(
        0.045,
        0.095,
        f"{pose_text}WIDER: {wider['images']} images, {wider['gt_faces']} annotated faces, {wider['detections']} stored detections; "
        f"precision {wider['precision_all_gt']['precision'] if wider['precision_all_gt']['precision'] is not None else 'n/a'}, "
        f"recall (eligible ≥3% faces) {wider['recall_eligible_gt'] if wider['recall_eligible_gt'] is not None else 'n/a'}.\n"
        f"Extra detections: " + ", ".join(f"{n} {analysis[n]['extra_detections']}" for n in names) +
        f"; boxes outside [0,1]: " + ", ".join(f"{n} {analysis[n]['boxes_out_of_bounds']}" for n in names) + ".",
        fontsize=8.4,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: data/extension/detection_analysis.json and wider.json")
    fig.savefig(OUT / "09_extension_detection.png", dpi=160, facecolor=BG)
    plt.close(fig)


def _load_improvement(name: str) -> dict:
    with (DATA / "improvements" / name).open(encoding="utf-8") as fh:
        return json.load(fh)


def build_improvements_grouping() -> None:
    old_orig = load("baseline_smartface_package.json")
    old_ext = _load_extension("ext_grouping.json")
    old_wider = _load_extension("wider.json")
    new_orig = _load_improvement("original_grouping.json")
    new_ext = _load_improvement("extension_grouping.json")
    new_combined = _load_improvement("combined_grouping.json")
    new_wider = _load_improvement("wider.json")
    run = _load_improvement("run_summary.json")
    grouping = _load_improvement("grouping_summary.json")

    fig = plt.figure(figsize=(15, 9.4), facecolor=BG)
    header(
        fig,
        "After improvements: package 1.8.0 · SCRFD · core/minFaces kNN + bounded refinement",
        "Offline re-run of the production filter · 1,383 original + 1,726 extension grouping images + 80 WIDER images · 2026-12-22",
        title_size=21,
    )
    cards = [
        (
            "Original pairwise F1",
            f"{old_orig['pairwise_f1']:.3f}",
            f"{new_orig['pairwise_f1']:.3f}",
            f"recall {old_orig['pairwise_recall']:.3f} → {new_orig['pairwise_recall']:.3f} · precision {new_orig['pairwise_precision']:.3f}",
        ),
        (
            "Original intact identities",
            f"{pct(old_orig['identities_fully_intact_rate']):.1f}%",
            f"{pct(new_orig['identities_fully_intact_rate']):.1f}%",
            f"{new_orig['identities_fully_intact']} / {new_orig['source_identities']} · splits {old_orig['identities_split']} → {new_orig['identities_split']}",
        ),
        (
            "Extension pairwise F1",
            f"{old_ext['pairwise_f1']:.3f}",
            f"{new_ext['pairwise_f1']:.3f}",
            f"recall {old_ext['pairwise_recall']:.3f} → {new_ext['pairwise_recall']:.3f} · precision {new_ext['pairwise_precision']:.3f}",
        ),
        (
            "WIDER detection precision",
            f"{old_wider['precision_all_gt']['precision']:.3f}",
            f"{new_wider['precision_all_gt']['precision']:.3f}",
            f"FP {old_wider['unmatched_detections_fp']} → {new_wider['unmatched_detections_fp']} · eligible recall {old_wider['recall_eligible_gt']:.3f} → {new_wider['recall_eligible_gt']:.3f}",
        ),
    ]
    gap = 0.018
    width = (0.91 - 3 * gap) / 4
    for idx, card in enumerate(cards):
        kpi_card(fig, 0.045 + idx * (width + gap), width, *card)

    fig.text(0.045, 0.695, "1) Original benchmark: old 1.5.1 vs new 1.8.0", fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.57, 0.695, "2) Pairwise F1 per dataset: old 1.5.1 vs new 1.8.0", fontsize=13.5, fontweight="bold", color=INK, va="top")

    ax = fig.add_axes([0.17, 0.15, 0.36, 0.43])
    style_axis(ax)
    metrics = [
        ("Main faces assigned ↑", old_orig["assigned_detections"] / old_orig["source_images"], new_orig["assigned_detections"] / new_orig["source_images"]),
        ("Identities fully intact ↑", old_orig["identities_fully_intact_rate"], new_orig["identities_fully_intact_rate"]),
        ("Pairwise recall ↑", old_orig["pairwise_recall"], new_orig["pairwise_recall"]),
        ("Pairwise F1 ↑", old_orig["pairwise_f1"], new_orig["pairwise_f1"]),
    ]
    bar_h = 0.31
    for idx, (label, old_value, new_value) in enumerate(metrics):
        ypos = len(metrics) - 1 - idx
        ax.barh(ypos + 0.18, pct(old_value), height=bar_h, color=OLD, label="Package 1.5.1 / RetinaFace" if idx == 0 else None)
        ax.barh(ypos - 0.18, pct(new_value), height=bar_h, color=NEW, label="Package 1.8.0 / SCRFD + bounded refinement" if idx == 0 else None)
        ax.text(pct(old_value) + 1.3, ypos + 0.18, f"{pct(old_value):.1f}%", va="center", fontsize=8.0, color=INK)
        ax.text(pct(new_value) + 1.3, ypos - 0.18, f"{pct(new_value):.1f}%", va="center", fontsize=8.0, color=INK, fontweight="bold")
    ax.set_yticks(range(len(metrics))[::-1])
    ax.set_yticklabels([m[0] for m in metrics], fontsize=9.4, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent", fontsize=9.2, color=MUTED)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=7.8)

    datasets = [
        ("Original 1,383", old_orig, new_orig),
        ("CelebA remaining", _load_extension("celeb.json"), _load_improvement("celeb.json")),
        ("LFW subset", _load_extension("lfw.json"), _load_improvement("lfw.json")),
        ("CASIA aligned", _load_extension("casia.json"), _load_improvement("casia.json")),
        ("CFP pose stress", _load_extension("cfp.json"), _load_improvement("cfp.json")),
        ("Combined extension", old_ext, new_ext),
    ]
    ax2 = fig.add_axes([0.66, 0.15, 0.31, 0.43])
    style_axis(ax2)
    labels = [d[0] for d in datasets]
    ypositions = np.arange(len(datasets))[::-1]
    old_f1 = [pct(d[1]["pairwise_f1"]) for d in datasets]
    new_f1 = [pct(d[2]["pairwise_f1"]) for d in datasets]
    h = 0.33
    ax2.barh(ypositions + h / 2, old_f1, height=h, color=OLD, label="Old 1.5.1")
    ax2.barh(ypositions - h / 2, new_f1, height=h, color=NEW, label="New 1.8.0")
    for y, o, n in zip(ypositions, old_f1, new_f1):
        ax2.text(o + 1.2, y + h / 2, f"{o:.1f}%", va="center", fontsize=7.8, color=INK)
        ax2.text(n + 1.2, y - h / 2, f"{n:.1f}%", va="center", fontsize=7.8, color=INK, fontweight="bold")
    ax2.set_yticks(ypositions)
    ax2.set_yticklabels(labels, fontsize=9.2, color=INK)
    ax2.tick_params(axis="y", length=0)
    ax2.set_xlim(0, 118)
    ax2.set_xticks([0, 20, 40, 60, 80, 100])
    ax2.set_xlabel("Pairwise F1 (%)", fontsize=9.2, color=MUTED)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.2)

    detection = run["detection"]
    diag = grouping.get("diagnostics", {})
    fig.text(
        0.045,
        0.095,
        f"Detection: original {detection['original_main_faces_detected']} / 1,383 main faces detected, {detection['original_extra_detections']} extras (old 1,381 main, 23 extras); "
        f"extension {run['inputs']['extension_images'] - 11:,} / {run['inputs']['extension_images']:,} images detected (old 1,448).\n"
        f"Grouping: {diag.get('faces_valid', 0):,} eligible detections in {grouping['grouping_seconds']:.3f}s single CPU process, {diag.get('clusters', 0)} clusters, {diag.get('mutual_edges', 0):,} mutual edges; "
        f"combined mixed clusters: {new_combined['mixed_clusters']} ({new_combined['mixed_cluster_faces']} faces), all cross-dataset links (no within-dataset mixed clusters).\n"
        "Original artifacts of the 1.5.1 baseline remain unchanged; new artifacts are in data/improvements/.",
        fontsize=8.4,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: data/baseline_smartface_package.json, data/extension/*.json and data/improvements/*.json")
    fig.savefig(OUT / "10_improvements_1_8.png", dpi=160, facecolor=BG)
    plt.close(fig)


def build_improvements_efficiency() -> None:
    inc = _load_improvement("incremental_holdout.json")
    grouping = _load_improvement("grouping_summary.json")
    run = _load_improvement("run_summary.json")
    ext_det = _load_improvement("extension_detection.json")
    old_det = _load_extension("detection_analysis.json")
    old_wider = _load_extension("wider.json")
    new_wider = _load_improvement("wider.json")

    fig = plt.figure(figsize=(15, 8.8), facecolor=BG)
    header(
        fig,
        "Efficiency and incremental assignment (package 1.8.0)",
        "Batch grouping, multi-vote incremental holdout simulation and detection coverage · smart-face-recognition 1.8.0 / SCRFD",
    )
    cards = [
        (
            f"Batch grouping ({grouping['eligible_detections']:,} faces)",
            "1 pass",
            f"{grouping['grouping_seconds']:.2f}s",
            f"{grouping['diagnostics'].get('clusters', 0)} clusters · {grouping['diagnostics'].get('mutual_edges', 0):,} mutual edges",
        ),
        (
            f"Incremental precision ({inc['held_out_faces']} held out)",
            "multi-vote",
            f"{pct(inc['assignment_precision']):.1f}%",
            f"{inc['attached_correct']} correct · {inc['attached_wrong']} wrong subject · {inc['unmatched_new']} unmatched",
        ),
        (
            "Incremental coverage",
            "ID-safe",
            f"{pct(inc['assignment_coverage']):.1f}%",
            f"{inc['attached_to_existing']} / {inc['held_out_faces']} attached in {inc['seconds']:.3f}s · {inc['existing_clusters']} existing clusters",
        ),
        (
            "Extension image coverage",
            "83.9%",
            "99.4%",
            "1.5.1 → 1.8.0 · 1,715 / 1,726 images (old 1,448)",
        ),
    ]
    gap = 0.018
    width = (0.91 - 3 * gap) / 4
    for idx, card in enumerate(cards):
        kpi_card(fig, 0.045 + idx * (width + gap), width, *card)

    fig.text(0.045, 0.69, "1) Incremental holdout simulation (15% held out, multi-vote)", fontsize=13.5, fontweight="bold", color=INK, va="top")
    fig.text(0.57, 0.69, "2) Images with any main-face detection: old vs new", fontsize=13.5, fontweight="bold", color=INK, va="top")

    ax = fig.add_axes([0.21, 0.16, 0.32, 0.42])
    style_axis(ax)
    items = [
        ("Correct subject attached", inc["attached_correct"], NEW),
        ("Wrong subject attached", inc["attached_wrong"], OLD),
        ("Unmatched (ungrouped)", inc["unmatched_new"], LOST),
    ]
    y_positions = list(range(len(items)))[::-1]
    for ypos, (label, value, color) in zip(y_positions, items):
        ax.barh(ypos, value, height=0.5, color=color, edgecolor="white", linewidth=0.8)
        ax.text(value + max(inc["held_out_faces"] * 0.012, 3), ypos, f"{value} ({pct(value / inc['held_out_faces']):.1f}%)", va="center", fontsize=8.8, color=INK)
    ax.set_yticks(y_positions)
    ax.set_yticklabels([item[0] for item in items], fontsize=9.3, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, max(inc["held_out_faces"] * 1.16, 10))
    ax.set_xlabel("Held-out faces", fontsize=9.2, color=MUTED)

    names = [
        ("CelebA remaining", "celeb_remaining", "celeb"),
        ("LFW subset", "lfw", "lfw"),
        ("CASIA aligned", "casia", "casia"),
        ("CFP pose stress", "cfp", "cfp"),
    ]
    labels, old_rates, new_rates = [], [], []
    for label, new_key, old_key in names:
        new = ext_det["by_dataset"][new_key]
        old = old_det[old_key]
        new_images = new["images_total"]
        new_any = new_images - new["images_without_detection"]
        old_images = (old.get("images_total") or new_images)
        old_any = old_images - old.get("images_without_detection", 0)
        labels.append(label)
        old_rates.append(pct(old_any / old_images))
        new_rates.append(pct(new_any / new_images))
    ax2 = fig.add_axes([0.66, 0.16, 0.31, 0.42])
    style_axis(ax2, grid_axis="y")
    x = np.arange(len(labels))
    width_bar = 0.34
    ax2.bar(x - width_bar / 2, old_rates, width=width_bar, color=OLD, label="Old 1.5.1 / RetinaFace")
    ax2.bar(x + width_bar / 2, new_rates, width=width_bar, color=NEW, label="New 1.8.0 / SCRFD")
    def _fmt_rate(value):
        return f"{value:.0f}%" if abs(value - round(value)) < 0.05 else f"{value:.1f}%"

    for pos, o, n in zip(x, old_rates, new_rates):
        ax2.text(pos - width_bar / 2, o + 1.5, _fmt_rate(o), ha="center", va="bottom", fontsize=7.6, color=INK)
        ax2.text(pos + width_bar / 2, n + 1.5, _fmt_rate(n), ha="center", va="bottom", fontsize=7.6, color=INK, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(["CelebA\nremaining", "LFW", "CASIA", "CFP"], fontsize=9.1, color=INK)
    ax2.tick_params(axis="x", length=0)
    ax2.set_ylim(0, 116)
    ax2.set_yticks([0, 20, 40, 60, 80, 100])
    ax2.set_ylabel("Images with detection (%)", fontsize=9.2, color=MUTED)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.2)

    fig.text(
        0.045,
        0.095,
        f"Incremental: {inc['attached_to_existing_mixed_cluster']} correct-subject + {inc['attached_wrong']} wrong-subject attachments targeted pre-existing mixed clusters "
        f"(bridge preserves existing IDs/titles and never splits/renames clusters); {inc['new_groups_created']} new groups created, {inc['unmatched_new']} held-out faces stayed ungrouped.\n"
        f"WIDER trade-off: precision {old_wider['precision_all_gt']['precision']:.3f} → {new_wider['precision_all_gt']['precision']:.3f}, "
        f"false positives {old_wider['unmatched_detections_fp']} → {new_wider['unmatched_detections_fp']}, eligible recall {old_wider['recall_eligible_gt']:.3f} → {new_wider['recall_eligible_gt']:.3f}.\n"
        f"Detection wall time: original {run['timing']['original']['wall_seconds']:.1f}s (6 workers × 2 threads, SCRFD) vs old {1062.962:.1f}s (4 workers × 2 threads, RetinaFace); "
        "different worker counts, so not a normalized speedup.",
        fontsize=8.4,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: data/improvements/incremental_holdout.json, grouping_summary.json, run_summary.json, extension_detection.json, wider.json")
    fig.savefig(OUT / "11_improvements_incremental.png", dpi=160, facecolor=BG)
    plt.close(fig)


def main() -> int:
    old = load("baseline_old_hdbscan.json")
    old_auto = load("baseline_old_hdbscan_incremental.json")
    new = load("baseline_smartface_package.json")
    build_headline(old, old_auto, new)
    build_identity_sizes(old, old_auto, new)
    build_pairwise(old, old_auto, new)
    build_cluster_sizes(old, old_auto, new)
    build_detections(old, old_auto, new)
    build_false_positives()
    if (DATA / "detection_filter_benchmark.json").exists():
        build_post_filter()
    if (DATA / "extension" / "ext_grouping.json").exists():
        build_extension_grouping()
    if (DATA / "extension" / "detection_analysis.json").exists():
        build_extension_detection()
    if (DATA / "improvements" / "original_grouping.json").exists():
        build_improvements_grouping()
    if (DATA / "improvements" / "incremental_holdout.json").exists():
        build_improvements_efficiency()
    print("Wrote charts to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
