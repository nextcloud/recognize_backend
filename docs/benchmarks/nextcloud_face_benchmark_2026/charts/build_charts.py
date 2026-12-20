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
            f"{pct(old['ungrouped_rate']):.1f}%",
            f"{pct(new['ungrouped_rate']):.1f}%",
            f"{pct(new['ungrouped_rate']) - pct(old['ungrouped_rate']):+.1f} pp",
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
        ("Main faces assigned ↑", lambda d: d["assigned_detections"] / d["labelled_detections"]),
        ("Main faces ungrouped ↓", lambda d: d["ungrouped_rate"]),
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
        "New: all 1,383 main faces assigned; 9 of 85 four-to-eight-photo identities split.",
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

    fig.text(
        0.57,
        0.865,
        "2) Same-identity pairs out of 1,620",
        fontsize=13,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax2 = fig.add_axes([0.70, 0.17, 0.26, 0.58])
    style_axis(ax2)
    total = old["pairwise_noise_as_singletons"]["true_same_identity_pairs"]
    y_positions = [2, 1, 0]
    for (name, data), ypos, color in zip(series, y_positions, colors):
        block = data["pairwise_noise_as_singletons"]
        tp = block["tp_pairs"]
        fn = block["fn_pairs"]
        ax2.barh(ypos, tp, height=0.55, color=color, edgecolor="white", linewidth=0.8)
        ax2.barh(ypos, fn, left=tp, height=0.55, color=LOST, edgecolor="white", linewidth=0.8)
        ax2.text(tp / 2, ypos, f"{tp:,} kept", va="center", ha="center", fontsize=8.5, color="white", fontweight="bold")
        if fn > 100:
            ax2.text(tp + fn / 2, ypos, f"{fn:,} lost", va="center", ha="center", fontsize=8.8, color=INK)
        else:
            ax2.text(total + 20, ypos, f"{fn} lost", va="center", ha="left", fontsize=8.6, color=MUTED)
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
        "False-positive pairs (wrong merges): 0 in all runs. "
        "New run loses 53 of 1,620 same-identity pairs because 9 identities are split into two groups.",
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

    fig.text(
        0.065,
        0.095,
        "Old HDBSCAN cannot form clusters below 4–5 faces. New grouping creates 213 two-face and 194 three-face clusters,\n"
        "matching the 200 two-photo and 190 three-photo identities. New DB total: 486 clusters (484 with main faces + 2 extra-only).",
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
            Patch(facecolor=NEW, label="Main benchmark faces (1,383)"),
            Patch(facecolor="#D89B2E", label="Extra unlabelled detections (7 / 7 / 27)"),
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
        "New run: 27 extra detections on 20 images (old: 7 extra on 3 images). Extra boxes are unlabelled and excluded from identity metrics;\n"
        "the bridge filters boxes below 3% normalized width or height. New DB total: 486 clusters, 484 with main faces.",
        fontsize=8.6,
        color=MUTED,
        va="top",
        linespacing=1.4,
    )
    footer(fig, "Source: baseline_old_hdbscan*.json and baseline_smartface_package.json")
    fig.savefig(OUT / "05_detections_and_clusters.png", dpi=160, facecolor=BG)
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
    print("Wrote charts to", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
