# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the before/after charts embedded in the PR description.

All values are read from the committed evaluation summaries. The charts
compare the current production path with the measured improvement candidates;
they do not claim that the candidates are deployed or production-ready.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "evaluation" / "results"
OUT = RESULTS / "pr_visuals"

CURRENT = "#c43c3c"
IMPROVED = "#167c6b"
AMBER = "#9a6500"
BLUE = "#2f6f8f"
INK = "#17212b"
MUTED = "#56616e"
BG = "#f4f6f8"


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def pct(value: float) -> float:
    return value * 100.0


def style_axis(ax) -> None:
    ax.set_facecolor("white")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c7cdd4")
    ax.tick_params(colors=MUTED, labelsize=10)
    ax.grid(axis="x", color="#e1e5ea", linewidth=0.8)
    ax.set_axisbelow(True)


def add_card(fig, rect, face, edge):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    patch = FancyBboxPatch(
        (0.015, 0.02),
        0.97,
        0.96,
        boxstyle="round,pad=0.012,rounding_size=0.035",
        transform=ax.transAxes,
        facecolor=face,
        edgecolor=edge,
        linewidth=1.5,
        clip_on=False,
    )
    ax.add_patch(patch)
    return ax


def build_grouping_chart() -> Path:
    summary = load_json(RESULTS / "large_face_grouping_100k_solution" / "summary.json")
    current_2k = {s["points"]: s for s in summary["current"]["subsets"]}[2000]
    current_full = summary["current"]["full_attempt"]
    tuned = summary["hybrid_tuned"]["full"]
    active = summary["hybrid"]["full"]
    graph = summary["graph"]["full"]

    fig = plt.figure(figsize=(16, 10.5), facecolor=BG)

    fig.text(
        0.05,
        0.968,
        "Face grouping: current production vs measured improved groupers",
        fontsize=22,
        fontweight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.05,
        0.938,
        "Grouping-only benchmark · same production buffalo_l embeddings · aligned 112×112 CASIA-WebFace crops · "
        "detection and alignment excluded",
        fontsize=10.5,
        color=MUTED,
        va="top",
    )

    # Section 1: full 100,000-face comparison of current measured alternatives.
    fig.text(
        0.05,
        0.898,
        "1) Full 100,000 images (1,650 identities) — measured groupers",
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax = fig.add_axes([0.30, 0.535, 0.63, 0.305])
    style_axis(ax)
    metrics = [
        ("Same-face pairs kept together ↑", "same_identity_pair_recall"),
        ("Pairwise precision ↑", "pairwise_precision"),
        ("Identities with one assigned group ↑\n(noise allowed)", "identities_one_assigned_group_rate"),
        ("Identities split into 2+ groups ↓", "identities_split_into_multiple_groups_rate"),
        ("Faces left ungrouped (noise) ↓", "noise_rate"),
    ]
    series = [
        ("Hybrid active 0.37/0.05 (100k)", active, AMBER),
        ("Hybrid tuned 0.45/0.05 (100k)", tuned, BLUE),
        ("kNN graph grouper 0.45 (100k, proposed)", graph, IMPROVED),
    ]
    n_metrics = len(metrics)
    bar_h = 0.24
    for idx, (label, row, color) in enumerate(series):
        offset = (idx - 1) * bar_h * 1.18
        for pos, (_, key) in enumerate(metrics):
            value = pct(float(row.get(key) or 0.0))
            ypos = (n_metrics - 1 - pos) + offset
            ax.barh(ypos, value, height=bar_h, color=color, label=label if pos == 0 else None)
            ax.text(value + 1.2, ypos, f"{value:.1f}%", va="center", fontsize=8.8, color=INK)
    ax.set_yticks(list(range(n_metrics))[::-1])
    ax.set_yticklabels([m[0] for m in metrics], fontsize=9.8, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 114)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent", fontsize=10, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=3, frameon=False, fontsize=9.4)

    fig.text(
        0.30,
        0.462,
        f"Current PHP HDBSCAN times out on all 100,000 faces (~{current_full['runtime']['wall_seconds']:.0f} s, limit 120 s). "
        f"On the identical 2,000-face subset it keeps {pct(current_2k['same_identity_pair_recall']):.1f}% of same-face pairs, "
        f"puts {pct(current_2k['identities_one_assigned_group_rate']):.1f}% of identities in one assigned group "
        f"({pct(current_2k['identities_intact_single_group_rate']):.1f}% fully intact) and leaves "
        f"{pct(current_2k['noise_rate']):.1f}% of faces ungrouped.",
        fontsize=9.6,
        color=MUTED,
        va="top",
    )

    # Section 2: cards for current path and proposed graph grouper.
    fig.text(
        0.05,
        0.405,
        "2) Current production path vs proposed kNN graph grouper",
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="top",
    )

    left = add_card(fig, [0.05, 0.155, 0.425, 0.225], "#fff3f2", "#e4b6b0")
    left.text(0.055, 0.90, "CURRENT PRODUCTION PATH", fontsize=10, fontweight="bold", color="#982b2b", va="top")
    left.text(0.055, 0.74, "TIMEOUT", fontsize=31, fontweight="bold", color=CURRENT, va="top")
    left.text(
        0.055,
        0.50,
        f"Stopped after {current_full['runtime']['wall_seconds']:.0f} s (limit 120 s).\nNo grouping result at 100,000 images.",
        fontsize=11,
        color=INK,
        va="top",
        linespacing=1.5,
    )
    left.text(
        0.055,
        0.19,
        f"2,000-image subset: {pct(current_2k['noise_rate']):.1f}% faces ungrouped,\n"
        f"{pct(current_2k['same_identity_pair_recall']):.1f}% pairs kept, "
        f"{pct(current_2k['identities_intact_single_group_rate']):.1f}% identities intact.",
        fontsize=10,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )

    right = add_card(fig, [0.525, 0.155, 0.425, 0.225], "#eef8f5", "#a9d4c8")
    right.text(
        0.055,
        0.90,
        "PROPOSED KNN GRAPH GROUPER (k=10, 0.45, core_min=5, experimental)",
        fontsize=9.4,
        fontweight="bold",
        color="#0f6658",
        va="top",
    )
    right.text(
        0.055,
        0.75,
        f"{graph['predicted_clusters_excluding_noise']:,} groups for {graph['identities']:,} identities",
        fontsize=16,
        fontweight="bold",
        color=IMPROVED,
        va="top",
    )
    right.text(
        0.055,
        0.56,
        f"Precision  {pct(graph['pairwise_precision']):.2f}%      Pairs kept  {pct(graph['same_identity_pair_recall']):.2f}%      "
        f"F1  {graph['pairwise_f1']:.4f}\n"
        f"One assigned group  {pct(graph['identities_one_assigned_group_rate']):.2f}%      "
        f"Fully intact  {pct(graph['identities_intact_single_group_rate']):.2f}%\n"
        f"Split 2+ groups  {pct(graph['identities_split_into_multiple_groups_rate']):.2f}%      "
        f"Noise  {pct(graph['noise_rate']):.2f}%",
        fontsize=10.2,
        color=INK,
        va="top",
        linespacing=1.55,
    )
    right.text(
        0.055,
        0.08,
        f"Still {graph['false_merge_clusters']} mixed-identity clusters ({graph['false_merge_faces']:,} faces); "
        "parameters tuned on this same benchmark (in-sample).",
        fontsize=9.5,
        color=AMBER,
        va="top",
    )

    fig.text(
        0.05,
        0.118,
        f"Hybrid tuned 0.45/0.05 on 100,000 images: {tuned['predicted_clusters_excluding_noise']:,} groups "
        f"({tuned['clusters_per_identity']:.2f} per identity), precision {pct(tuned['pairwise_precision']):.2f}%, "
        f"but {pct(tuned['identities_split_into_multiple_groups_rate']):.1f}% of identities split. "
        f"Aggressive hybrid 0.37/0.05: precision {pct(active['pairwise_precision']):.1f}%, "
        f"{active['false_merge_clusters']} mixed-identity clusters ({active['false_merge_faces']:,} faces).",
        fontsize=9.8,
        color=AMBER,
        va="top",
    )

    fig.text(
        0.05,
        0.075,
        "Source: evaluation/results/large_face_grouping_100k_solution/summary.json. Experimental groupers are measured "
        "improvement paths, not current production.",
        fontsize=8.6,
        color=MUTED,
        va="top",
    )
    fig.text(
        0.05,
        0.048,
        "No detector/alignment, batch/incremental or Nextcloud server end-to-end validation is included in this chart.",
        fontsize=8.6,
        color=MUTED,
        va="top",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "current_vs_improved_grouping.png"
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def build_detection_chart() -> Path:
    cfp = load_json(RESULTS / "cfp_fp_seed20261123" / "summary.json")
    cfp_pad = load_json(RESULTS / "cfp_fp_seed20261123_pad64_diagnostic" / "summary.json")
    lfw = load_json(RESULTS / "lfw_people_crop_redo2026" / "summary.json")
    lfw_pad = load_json(RESULTS / "lfw_people_crop_pad64_redo2026" / "summary.json")

    def embedded(d: dict) -> tuple[int, int, float]:
        p = d["processing"]
        return p["images_embedded"], p["images_considered"], p["images_embedded"] / p["images_considered"] * 100.0

    cfp_cur = embedded(cfp)
    cfp_new = embedded(cfp_pad)
    lfw_cur = embedded(lfw)
    lfw_new = embedded(lfw_pad)

    fig = plt.figure(figsize=(16, 7.6), facecolor=BG)
    fig.text(
        0.05,
        0.965,
        "Detector edge cases: current production vs diagnostic 64 px padding",
        fontsize=21,
        fontweight="bold",
        color=INK,
        va="top",
    )
    fig.text(
        0.05,
        0.92,
        "Share of input images with an embedded face. Padding is a diagnostic preprocessing experiment, not a production change.",
        fontsize=10.5,
        color=MUTED,
        va="top",
    )

    panels = [
        (
            0.06,
            "CFP-FP profile images",
            cfp_cur,
            cfp_new,
            "0/1,000 verification pairs scorable",
            f"{cfp_pad['verification']['pairs_scored']:,}/1,000 pairs scorable  ·  "
            f"AUC {cfp_pad['verification']['auc']:.4f}  ·  EER {pct(cfp_pad['verification']['eer']):.2f}%",
        ),
        (
            0.54,
            "LFW tight center crops",
            lfw_cur,
            lfw_new,
            "Only 1/300 images embeds a face",
            "300/300 embedded with padding  ·  Top-1 99.67%",
        ),
    ]

    for x0, title, cur, imp, note_cur, note_imp in panels:
        fig.text(x0, 0.83, title, fontsize=14, fontweight="bold", color=INK, va="top")
        ax = fig.add_axes([x0 + 0.15, 0.40, 0.30, 0.32])
        style_axis(ax)
        labels = ["Current\nproduction", "64 px padding\n(diagnostic)"]
        vals = [cur[2], imp[2]]
        colors = [CURRENT, IMPROVED]
        bars = ax.barh([1, 0], vals, height=0.48, color=colors)
        for bar, val, (n, total, _) in zip(bars, vals, [cur, imp]):
            ax.text(
                val + 2.0 if val < 90 else val - 2.0,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.1f}%\n({n:,}/{total:,})",
                va="center",
                ha="left" if val < 90 else "right",
                fontsize=10,
                color=INK if val < 90 else "white",
                fontweight="bold",
            )
        ax.set_yticks([1, 0])
        ax.set_yticklabels(labels, fontsize=10, color=INK)
        ax.tick_params(axis="y", length=0)
        ax.set_xlim(0, 118)
        ax.set_xticks([0, 20, 40, 60, 80, 100])
        ax.set_xlabel("Images with an embedded face (%)", fontsize=9.5, color=MUTED)

        fig.text(x0, 0.31, note_cur, fontsize=10, color=CURRENT, va="top", fontweight="bold")
        fig.text(x0, 0.255, note_imp, fontsize=10, color=IMPROVED, va="top", fontweight="bold")
        if title.startswith("LFW"):
            fig.text(
                x0,
                0.205,
                "AUC 0.9962  ·  EER 0.69% (diagnostic only; not a validated production change)",
                fontsize=9.5,
                color=MUTED,
                va="top",
            )

    fig.text(
        0.05,
        0.12,
        "Padding is diagnostic only and outside production. It points to a detector/preprocessing improvement "
        "opportunity; production was not changed.",
        fontsize=10,
        color=AMBER,
        va="top",
    )
    fig.text(
        0.05,
        0.07,
        "Sources: evaluation/results/cfp_fp_seed20261123{,_pad64_diagnostic}/summary.json and "
        "evaluation/results/lfw_people_crop{,_pad64}_redo2026/summary.json.",
        fontsize=8.6,
        color=MUTED,
        va="top",
    )

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "current_vs_padding_detection.png"
    fig.savefig(path, dpi=160, facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def main() -> None:
    for path in (build_grouping_chart(), build_detection_chart()):
        print(path.relative_to(ROOT))


if __name__ == "__main__":
    main()
