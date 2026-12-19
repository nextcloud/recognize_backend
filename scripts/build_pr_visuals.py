# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the before/after charts embedded in the PR description.

All values are read from the committed evaluation summaries. The charts
compare the current production path with the measured improvement candidates;
they do not claim that the candidates are deployed or production-ready.
"""

from __future__ import annotations

import csv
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
    summary = load_json(RESULTS / "large_face_grouping_100k" / "summary.json")
    current_2k = {s["points"]: s for s in summary["current"]["subsets"]}[2000]
    current_full = summary["current"]["full_attempt"]
    tuned = summary["hybrid_tuned"]["full"]
    active = summary["hybrid"]["full"]
    with (RESULTS / "large_face_grouping_100k" / "grouping_comparison.csv").open(
        encoding="utf-8", newline=""
    ) as fh:
        rows = {row["configuration"]: row for row in csv.DictReader(fh)}
    tuned_2k = rows["hybrid_tuned_subset_2000"]
    tuned_full = rows["hybrid_tuned_full"]

    fig = plt.figure(figsize=(16, 10.5), facecolor=BG)

    fig.text(
        0.05,
        0.968,
        "Face grouping: current production vs measured improved grouper",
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

    # Section 1: paired comparison on the same 2,000 images.
    fig.text(
        0.05,
        0.898,
        "1) Same 2,000 images — paired comparison",
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="top",
    )
    ax = fig.add_axes([0.28, 0.535, 0.64, 0.305])
    style_axis(ax)
    metrics = [
        (
            "Same-face pairs kept together ↑",
            pct(current_2k["same_identity_pair_recall"]),
            pct(float(tuned_2k["same_identity_pair_recall"])),
        ),
        (
            "Identities kept in one group ↑",
            pct(current_2k["identities_intact_single_group_rate"]),
            pct(float(tuned_2k["identities_intact_single_group_rate"])),
        ),
        (
            "Faces left ungrouped (noise) ↓",
            pct(current_2k["noise_rate"]),
            pct(float(tuned_2k["noise_rate"])),
        ),
    ]
    ys = [2.0, 1.0, 0.0]
    height = 0.31
    for y, (_, cur, imp) in zip(ys, metrics):
        ax.barh(y + height / 1.7, cur, height=height, color=CURRENT, label="Current production PHP HDBSCAN" if y == 2.0 else None)
        ax.barh(y - height / 1.7, imp, height=height, color=IMPROVED, label="Improved hybrid grouper, tuned 0.45/0.05 (measured)" if y == 2.0 else None)
        ax.text(cur + 1.2, y + height / 1.7, f"{cur:.1f}%", va="center", fontsize=10.5, color=INK, fontweight="bold")
        ax.text(imp + 1.2, y - height / 1.7, f"{imp:.1f}%", va="center", fontsize=10.5, color=INK, fontweight="bold")
    ax.set_yticks(ys)
    ax.set_yticklabels([m[0] for m in metrics], fontsize=10.8, color=INK)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Percent of faces / identities / pairs", fontsize=10, color=MUTED)
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, 1.15), ncol=2, frameon=False, fontsize=10.2)

    fig.text(
        0.28,
        0.470,
        f"False-merge clusters on this subset: {current_2k['false_merge_clusters']} (current) vs "
        f"{tuned_2k['false_merge_clusters']} (tuned); pairwise precision stays high for both "
        f"({pct(current_2k['pairwise_precision']):.1f}% vs {pct(float(tuned_2k['pairwise_precision'])):.1f}%).",
        fontsize=9.6,
        color=MUTED,
        va="top",
    )

    # Section 2: full 100k result.
    fig.text(
        0.05,
        0.432,
        "2) Full 100,000 images (1,650 identities)",
        fontsize=15,
        fontweight="bold",
        color=INK,
        va="top",
    )

    left = add_card(fig, [0.05, 0.155, 0.425, 0.235], "#fff3f2", "#e4b6b0")
    left.text(0.055, 0.90, "CURRENT PRODUCTION PATH", fontsize=10, fontweight="bold", color="#982b2b", va="top")
    left.text(0.055, 0.74, "TIMEOUT", fontsize=31, fontweight="bold", color=CURRENT, va="top")
    left.text(
        0.055,
        0.51,
        f"Stopped after {current_full['runtime']['wall_seconds']:.0f} s (limit 120 s).\nNo grouping result at 100,000 images.",
        fontsize=11,
        color=INK,
        va="top",
        linespacing=1.5,
    )
    left.text(
        0.055,
        0.22,
        f"On the 2,000-image subset it still leaves\n{pct(current_2k['noise_rate']):.1f}% of faces ungrouped and keeps only "
        f"{pct(current_2k['identities_intact_single_group_rate']):.1f}% of identities in one group.",
        fontsize=10,
        color=MUTED,
        va="top",
        linespacing=1.45,
    )

    right = add_card(fig, [0.525, 0.155, 0.425, 0.235], "#eef8f5", "#a9d4c8")
    right.text(
        0.055,
        0.90,
        "MEASURED IMPROVED PATH — HYBRID GROUPER TUNED (0.45/0.05)",
        fontsize=9.6,
        fontweight="bold",
        color="#0f6658",
        va="top",
    )
    right.text(0.055, 0.75, "Completes on 100,000 images", fontsize=17, fontweight="bold", color=IMPROVED, va="top")
    right.text(
        0.055,
        0.56,
        f"Precision  {pct(tuned['pairwise_precision']):.2f}%      F1  {tuned['pairwise_f1']:.4f}\n"
        f"Same-face pairs kept  {pct(tuned['same_identity_pair_recall']):.2f}%      Noise  {pct(tuned['noise_rate']):.2f}%\n"
        f"Identities in one group  {pct(tuned['identities_intact_single_group_rate']):.2f}%      "
        f"Split  {pct(tuned['identities_split_into_multiple_groups_rate']):.2f}%",
        fontsize=10.5,
        color=INK,
        va="top",
        linespacing=1.55,
    )
    right.text(
        0.055,
        0.08,
        f"Still {tuned_full['false_merge_clusters']} mixed-identity clusters ({int(tuned_full['false_merge_faces']):,} faces) "
        f"and {pct(tuned['identities_split_into_multiple_groups_rate']):.1f}% of identities split.",
        fontsize=9.7,
        color=AMBER,
        va="top",
    )

    fig.text(
        0.05,
        0.122,
        f"Aggressive hybrid 0.37/0.05 on 100,000 images: precision {pct(active['pairwise_precision']):.1f}% and "
        f"{active['false_merge_clusters']} mixed-identity clusters ({active['false_merge_faces']:,} faces). "
        "A lower threshold creates many false groups; threshold tuning is critical.",
        fontsize=10,
        color=AMBER,
        va="top",
    )

    fig.text(
        0.05,
        0.075,
        "Source: evaluation/results/large_face_grouping_100k/summary.json. Hybrid grouper is an experimental measured "
        "improvement path, not current production.",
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
