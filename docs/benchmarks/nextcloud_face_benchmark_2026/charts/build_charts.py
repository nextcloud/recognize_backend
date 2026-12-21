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


def header(fig, title: str, subtitle: str) -> None:
    fig.text(0.045, 0.965, title, fontsize=23, fontweight="bold", color=INK, va="top")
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
    print("Wrote charts to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
