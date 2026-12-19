#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained interactive HTML story about grouping failures."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LARGE = ROOT / "evaluation/results/large_face_grouping_100k/summary.json"
FAIR = ROOT / "evaluation/results/lfw_fair_comparison_redo2026/summary.json"
INCREMENTAL = ROOT / "evaluation/results/lfw_full_frame_clustering_redo2026/summary.json"
OUT = ROOT / "evaluation/results/grouping_problems_visualization.html"


def pick(row: dict, keys: list[str]) -> dict:
    return {key: row.get(key) for key in keys}


def large_data() -> dict:
    summary = json.loads(LARGE.read_text())
    row_keys = [
        "name", "points", "identities", "status",
        "same_identity_pair_recall", "same_identity_pair_miss_rate",
        "identities_intact_single_group", "identities_intact_single_group_rate",
        "identities_split_into_multiple_groups", "identities_split_into_multiple_groups_rate",
        "identities_with_ungrouped_faces", "identities_all_faces_ungrouped",
        "noise_points", "noise_rate", "pairwise_precision", "pairwise_f1",
        "false_merge_clusters", "false_merge_faces", "false_merged_identities",
        "group_count_histogram", "predicted_clusters_excluding_noise",
    ]
    subsets = []
    for row in summary["current"]["subsets"]:
        item = pick(row, row_keys)
        item["runtime"] = pick(row.get("runtime") or {}, ["wall_seconds"])
        item["hybrid_active_same_subset"] = pick(row.get("hybrid_same_subset") or {}, row_keys)
        item["hybrid_tuned_same_subset"] = pick(row.get("hybrid_tuned_same_subset") or {}, row_keys)
        subsets.append(item)
    return {
        "input": summary["input"],
        "current_subsets": subsets,
        "current_full": pick(summary["current"]["full_attempt"] or {}, ["status", "runtime", "points"]),
        "hybrid_active_full": pick(summary["hybrid"]["full"], row_keys + ["runtime"]),
        "hybrid_tuned_full": pick(summary["hybrid_tuned"]["full"], row_keys + ["runtime"]),
        "timeout": 120,
    }


def fair_data() -> dict:
    summary = json.loads(FAIR.read_text())
    out = {"variants": []}
    for variant in summary["variants"]:
        rows = []
        for cluster in variant["clusters"]:
            metrics = cluster["metrics"]
            diagnostics = cluster["diagnostics"]["summary"]
            rows.append({
                "name": cluster["name"],
                "points": metrics.get("points"),
                "clusters": metrics.get("predicted_clusters_excluding_noise"),
                "noise_rate": metrics.get("noise_rate"),
                "pairwise_precision": metrics.get("pairwise_precision"),
                "pairwise_recall": metrics.get("pairwise_recall"),
                "pairwise_f1": metrics.get("pairwise_f1"),
                "identities": diagnostics.get("identities"),
                "intact": diagnostics.get("identities_intact_single_group"),
                "split": diagnostics.get("identities_split_into_multiple_groups"),
                "ungrouped": diagnostics.get("identities_with_ungrouped_faces"),
                "false_merges": diagnostics.get("false_merge_clusters"),
            })
        out["variants"].append({
            "key": variant["key"], "label": variant["label"], "rows": rows,
            "recognition": {
                "recognize": pick(variant.get("recognize_row") or {}, ["images_embedded", "top1", "auc", "eer"]),
                "sch": pick(variant.get("sch_row") or {}, ["images_embedded", "top1", "auc", "eer"]),
            },
        })
    return out


def incremental_data() -> dict:
    summary = json.loads(INCREMENTAL.read_text())
    inc = summary["incremental"]
    metrics = inc["final_metrics"]
    same_pairs = metrics.get("true_same_identity_pairs") or 0
    return {
        "points": metrics.get("points"),
        "identities": metrics.get("true_clusters"),
        "predicted_clusters": metrics.get("predicted_clusters_excluding_noise"),
        "noise_rate": metrics.get("noise_rate"),
        "pairwise_precision": metrics.get("pairwise_precision"),
        "pairwise_recall": (metrics.get("true_positive_pairs", 0) / same_pairs) if same_pairs else None,
        "true_positive_pairs": metrics.get("true_positive_pairs"),
        "true_same_pairs": same_pairs,
        "batch_size": (inc.get("parameters") or {}).get("batch_size"),
        "status": inc.get("status"),
    }


TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<title>Face grouping: current problems and improvements</title>
<style>
:root{--ink:#132235;--muted:#5a6b7f;--line:#dce5ee;--bg:#f4f7fa;--card:#fff;--bad:#d84343;--warn:#e08a1e;--good:#16856b;--accent:#235b8a;--soft:#e9f2fa}
*{box-sizing:border-box}
body{margin:0;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg);line-height:1.45}
header{background:linear-gradient(135deg,#10283f,#1d4b70);color:#fff;padding:34px 22px 28px}
.wrap{max-width:1160px;margin:0 auto}
h1{font-size:clamp(1.55rem,3vw,2.5rem);margin:0 0 8px;letter-spacing:-.02em}
header p{margin:6px 0 0;color:#d7e7f4;max-width:850px}
.badge{display:inline-block;background:#ffffff22;border:1px solid #ffffff55;color:#fff;border-radius:999px;padding:4px 10px;font-size:.78rem;margin-bottom:12px}
main{padding:22px 18px 50px}
section{margin:0 0 26px;background:var(--card);border:1px solid var(--line);border-radius:16px;padding:22px;box-shadow:0 5px 18px #18314d0d}
h2{margin:0 0 5px;font-size:1.35rem;letter-spacing:-.01em}
.sub{color:var(--muted);margin:0 0 16px;font-size:.94rem}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-top:12px}
.card{border:1px solid var(--line);border-radius:13px;padding:15px;background:#fff}
.card.bad{border-color:#f0b8b8;background:#fff8f8}
.card.good{border-color:#a8dcd0;background:#f4fbf8}
.card .num{font-size:1.85rem;font-weight:750;letter-spacing:-.03em;line-height:1.1}
.card .lbl{font-size:.86rem;color:var(--muted);margin-top:4px}
.card .tiny{font-size:.78rem;color:var(--muted);margin-top:7px}
.pillbar{display:flex;flex-wrap:wrap;gap:7px;margin:10px 0 16px}
button.pill{border:1px solid var(--line);background:#fff;color:var(--ink);border-radius:999px;padding:7px 12px;font:inherit;font-size:.86rem;cursor:pointer;transition:.15s}
button.pill:hover{border-color:var(--accent)}
button.pill.active{background:var(--accent);border-color:var(--accent);color:#fff}
.bars{display:flex;flex-direction:column;gap:10px;margin-top:8px}
.bar-row{display:grid;grid-template-columns:minmax(185px,1.15fr) 3.6fr minmax(64px,auto);align-items:center;gap:10px}
.bar-label{font-size:.86rem;line-height:1.25}
.bar-label small{display:block;color:var(--muted);font-size:.75rem}
.bar-track{height:25px;background:#edf2f7;border-radius:7px;overflow:hidden;position:relative}
.bar-fill{height:100%;width:0;border-radius:7px;transition:width .55s cubic-bezier(.2,.7,.2,1);background:var(--accent)}
.bar-fill.bad{background:linear-gradient(90deg,#c93b3b,#ec6a5d)}
.bar-fill.good{background:linear-gradient(90deg,#14755f,#27ad8b)}
.bar-fill.warn{background:linear-gradient(90deg,#c27616,#e7a43c)}
.bar-val{font-size:.85rem;font-weight:650;text-align:right;font-variant-numeric:tabular-nums}
.legend{display:flex;flex-wrap:wrap;gap:14px;color:var(--muted);font-size:.82rem;margin-top:12px}
.dot{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:middle}
.callout{border-left:4px solid var(--accent);background:var(--soft);padding:11px 13px;border-radius:8px;margin:12px 0 0;font-size:.92rem}
.grid2{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:16px}
.waffle-wrap{display:flex;flex-wrap:wrap;gap:20px;align-items:flex-start}
.waffle{display:grid;grid-template-columns:repeat(10,20px);gap:4px;flex:0 0 auto}
.waffle div{width:20px;height:20px;border-radius:4px;background:#e7edf3;transition:.2s}
.waffle div.intact{background:var(--good)}
.waffle div.split{background:var(--warn)}
.waffle div.ungrouped{background:var(--bad)}
.waffle div.partial{background:#e7a43c;opacity:.7}
.waffle-legend{font-size:.86rem;min-width:230px;flex:1}
.waffle-legend p{margin:0 0 7px}
.big-number{font-size:2rem;font-weight:750;letter-spacing:-.03em;line-height:1.05}
.table{width:100%;border-collapse:collapse;margin-top:12px;font-size:.86rem}
.table th,.table td{padding:8px 9px;border-bottom:1px solid var(--line);text-align:right}
.table th:first-child,.table td:first-child{text-align:left}
.table th{color:var(--muted);font-weight:650;font-size:.78rem;text-transform:uppercase;letter-spacing:.03em}
.table tr:hover td{background:#f7fafc}
.tip{position:fixed;pointer-events:none;background:#132235;color:#fff;padding:7px 9px;border-radius:7px;font-size:.8rem;opacity:0;transition:opacity .1s;z-index:20;max-width:260px}
.step{display:flex;gap:11px;align-items:flex-start;padding:11px 0;border-bottom:1px solid var(--line)}
.step:last-child{border-bottom:0}
.step .n{flex:0 0 26px;height:26px;border-radius:50%;background:var(--accent);color:#fff;display:flex;align-items:center;justify-content:center;font-size:.8rem;font-weight:700}
.step b{display:block;margin-bottom:2px}
.step span{font-size:.88rem;color:var(--muted)}
.note{font-size:.8rem;color:var(--muted);border-top:1px solid var(--line);padding-top:12px;margin-top:14px}
footer{color:var(--muted);font-size:.78rem;max-width:1160px;margin:0 auto;padding:0 18px 28px}
@media(max-width:650px){.bar-row{grid-template-columns:1fr;gap:3px}.bar-val{text-align:left}.waffle{grid-template-columns:repeat(10,17px)}.waffle div{width:17px;height:17px}}
</style>
</head>
<body>
<header><div class="wrap">
<span class="badge">Interactive data story · December 2026</span>
<h1>Faces are often put into the wrong groups</h1>
<p>The current Recognize algorithm (PHP HDBSCAN) leaves 87% of faces ungrouped on 2,000 faces. On 100,000 faces, one single pass hits a timeout. The interactive charts show the problem and the measured path to improvement.</p>
</div></header>
<main class="wrap">

<section id="overview">
<h2>The situation in four numbers</h2>
<p class="sub">Dataset: 100,000 real CASIA-WebFace images, 1,650 anonymized identities. All methods receive identical face embeddings. This is only about grouping, not face recognition or detection.</p>
<div class="cards">
  <div class="card bad"><div class="num" id="kpi-noise">87.2%</div><div class="lbl">Faces without a group (noise) with current PHP HDBSCAN on n=2,000</div><div class="tiny">1,743 of 2,000 faces stay isolated.</div></div>
  <div class="card bad"><div class="num" id="kpi-intact">1.44%</div><div class="lbl">Identities stay in exactly one group (13 of 902) with current n=2,000</div><div class="tiny">Almost all others contain ungrouped faces.</div></div>
  <div class="card bad"><div class="num" id="kpi-pairs">30.1%</div><div class="lbl">Same-face pairs placed in the same group (current, n=2,000)</div><div class="tiny">69.9% of pairs of the same person are separated.</div></div>
  <div class="card bad"><div class="num">Timeout</div><div class="lbl">Current PHP HDBSCAN on all 100,000 faces</div><div class="tiny">Aborted after ~167 s (limit 120 s).</div></div>
</div>
<div class="callout" id="hero-callout"></div>
</section>

<section id="compare">
<h2>The same 2,000 faces, different groupers</h2>
<p class="sub">Pick a metric. The first three bars use exactly the same 2,000 images. The last two show behaviour on all 100,000 images.</p>
<div class="pillbar" id="metric-pills"></div>
<div class="bars" id="metric-bars"></div>
<div class="legend">
  <span><i class="dot" style="background:#c93b3b"></i>Current (PHP HDBSCAN)</span>
  <span><i class="dot" style="background:#235b8a"></i>Hybrid active (0.37 / 0.05)</span>
  <span><i class="dot" style="background:#16856b"></i>Hybrid tuned (0.45 / 0.05)</span>
</div>
<p class="callout" id="metric-callout"></p>
</section>

<section id="waffle">
<h2>What happens to 100 identities?</h2>
<p class="sub">Each square stands for about 1% of identities. Green = all faces in one group. Orange = split across multiple groups. Red = contains ungrouped faces. Use the buttons to switch methods.</p>
<div class="pillbar" id="waffle-pills"></div>
<div class="waffle-wrap">
  <div class="waffle" id="waffle-grid" aria-label="Waffle chart of identities"></div>
  <div class="waffle-legend" id="waffle-legend"></div>
</div>
</section>

<section id="scaling">
<h2>Scaling: the current algorithm times out at 100,000</h2>
<p class="sub">Runtime of the current PHP HDBSCAN (real PHP execution) on growing subsets and the attempted run on all 100,000 faces. The hybrid grouper needs only ~8–11 seconds on 100,000 images.</p>
<div class="pillbar" id="scale-pills"></div>
<div class="bars" id="scale-bars"></div>
<p class="callout">The 2,000-face subset already needs ~17 seconds. At 100,000, the attempt ends in a timeout after ~167 seconds. Use the log scale to compare short hybrid runs (~11 s) with slow or timed-out current runs. Production uses batches; the emulated batch run below shows that batching can make fragmentation worse.</p>
</section>

<section id="tradeoff">
<h2>Same-face recall vs. precision: the trade-off at a glance</h2>
<p class="sub">Each point is a measured grouper configuration. Top-right is better: many same-face pairs kept together and few false merges. Hover a point for details. Current PHP HDBSCAN sits far left; hybrid tuned is top-right.</p>
<div class="pillbar" id="scatter-legend">
  <span class="pill" style="cursor:default"><i class="dot" style="background:#d84343"></i>Current PHP HDBSCAN</span>
  <span class="pill" style="cursor:default"><i class="dot" style="background:#235b8a"></i>Hybrid active (0.37)</span>
  <span class="pill" style="cursor:default"><i class="dot" style="background:#16856b"></i>Hybrid tuned (0.45)</span>
</div>
<div id="pr-scatter" style="border:1px solid #dce5ee;border-radius:12px;padding:8px;background:#fff"></div>
<p class="callout" id="pr-callout"></p>
</section>

<section id="batch">
<h2>Production batching makes the problem worse in the emulated workflow</h2>
<p class="sub">Emulated Recognize batch/incremental workflow around the real PHP HDBSCAN on 296 LFW full-frame faces: fixed batches of 120 with overlap voting. This is a small-sample emulation, not a 100k run and not a full Nextcloud server test.</p>
<div class="cards" id="batch-cards"></div>
<p class="callout">Single-pass current PHP HDBSCAN on these 296 faces had 15 ungrouped faces (5.07%). The emulated batch workflow leaves 191 of 296 faces ungrouped (64.53%) and keeps only 168 of 564 same-face pairs together (29.79%). Batching is a risk, not a fix. The 100k production batch workflow is still not measured.</p>
</section>

<section id="coverage">
<h2>What is measured, what is missing</h2>
<p class="sub">The evidence is strongest for grouping quality at 100k. Other important aspects are only partly covered or not covered. This table keeps the scope honest.</p>
<table class="table">
<thead><tr><th>Area</th><th>Status</th><th>What we have</th><th>What is still missing</th></tr></thead>
<tbody>
<tr><td>Same-face grouping at 100k</td><td><span class="badge" style="background:#e9f8f3;color:#14755f;border-color:#a8dcd0;margin:0">Measured</span></td><td>100,000 aligned CASIA-WebFace images, 1,650 anonymized identities; same-face pair recall, intact/split/ungrouped identities, precision/F1.</td><td>Real photos with detection/alignment; clean manual labels.</td></tr>
<tr><td>Detection and alignment</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Partly measured</span></td><td>LFW full-frame 300 and 150 images: recognize embeds 296/300, latest SchBenedikt/face 300/300; Top-1 98.99% vs 98.00%, AUC 0.9914 vs 0.9844.</td><td>Detection/alignment at 100k scale and on real user photos.</td></tr>
<tr><td>Production batch/incremental workflow</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Partly measured</span></td><td>Emulated around real PHP HDBSCAN on 296 LFW faces: 64.53% noise, 29.79% same-face pair recall, 25 clusters for 62 identities.</td><td>100k batch run; actual taskprocessing queue, DB mappers, ACL scoping.</td></tr>
<tr><td>Nextcloud server end-to-end</td><td><span class="badge" style="background:#fff0f0;color:#b52d2d;border-color:#f0b8b8;margin:0">Not measured</span></td><td>Only core PHP HDBSCAN and an emulated wrapper are exercised by the suite.</td><td>Real server, database, API, queue, user feedback constraints (must-link / cannot-link), memory and timing limits.</td></tr>
<tr><td>Labels and domain bias</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Caveat</span></td><td>CASIA-WebFace labels and LFW sample are documented; all results use only relative comparisons.</td><td>Clean manual labels and representative private photo collections.</td></tr>
<tr><td>Hardware and tuning</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Limited</span></td><td>CPU-only host; active 0.37 vs tuned 0.45 compared on full 100k; tuned still splits 79.52% of identities.</td><td>Target hardware/GPU runs and better sub-group merge/refinement tuning.</td></tr>
</tbody>
</table>
</section>

<section id="lfw">
<h2>On small LFW samples it looks better — but not good enough</h2>
<p class="sub">LFW, 300 images, 62 identities, identical images for both systems. Pick a metric for the direct comparison.</p>
<div class="pillbar" id="lfw-pills"></div>
<div class="bars" id="lfw-bars"></div>
<div class="callout" id="lfw-callout"></div>
</section>

<section id="problems">
<h2>What exactly is the problem?</h2>
<div class="grid2">
  <div>
    <h3>Current Recognize algorithm</h3>
    <div class="step"><div class="n">1</div><div><b>Too much noise</b><span>On the 2,000-face subset, 87.15% of faces stay ungrouped. On the 300-image subset it is 100% (0 of 258 identities keep a group).</span></div></div>
    <div class="step"><div class="n">2</div><div><b>The same person is split</b><span>Only 30.06% of pairs of the same face land in the same group. Almost 70% are separated.</span></div></div>
    <div class="step"><div class="n">3</div><div><b>Almost no identity stays complete</b><span>Only 13 of 902 identities (1.44%) stay in exactly one group; 889 of 902 contain ungrouped faces.</span></div></div>
    <div class="step"><div class="n">4</div><div><b>No scaling to 100,000</b><span>One single pass of the real PHP HDBSCAN needs over 120 seconds on 100,000 faces and aborts. Already 2,000 faces need ~17 seconds.</span></div></div>
  </div>
  <div>
    <h3>How to improve it clearly</h3>
    <div class="step"><div class="n">1</div><div><b>Hybrid grouper instead of PHP HDBSCAN</b><span>On the same 2,000 images, “same faces kept together” rises from 30.06% to 89.65%, noise falls from 87.15% to 0%, and 89.02% of identities stay intact (instead of 1.44%).</span></div></div>
    <div class="step"><div class="n">2</div><div><b>Calibrate the threshold</b><span>The active hybrid threshold 0.37 creates many false merges on 100,000 images (precision 76.58%). With 0.45, precision rises to 99.29% and F1 to 0.9463 — while still keeping 90.39% of same-face pairs together.</span></div></div>
    <div class="step"><div class="n">3</div><div><b>Reduce the remaining splits</b><span>Even with 0.45, 79.52% of identities on 100,000 images are still split across multiple groups. The next step is better merging of sub-groups without mixing identities.</span></div></div>
    <div class="step"><div class="n">4</div><div><b>Measure the right metrics over time</b><span>The evaluation now counts what matters: same-face pairs kept together, intact identities, splits and ungrouped faces — anonymized and reproducible.</span></div></div>
  </div>
</div>
</section>

<section id="table">
<h2>All key numbers at a glance</h2>
<table class="table">
<thead><tr><th>Method</th><th>Same-face pairs kept together</th><th>Intact identities</th><th>Split into 2+ groups</th><th>Ungrouped</th><th>Precision</th><th>F1</th></tr></thead>
<tbody id="summary-table"></tbody>
</table>
<p class="note">Important caveat: The 100k benchmark uses already aligned 112×112 faces; detection and alignment are excluded. CASIA-WebFace labels are web-collected and may contain errors. The numbers are therefore not a guarantee of production accuracy, but they clearly show the relative difference between the groupers. All identities are anonymized (`subject_XXXX`). This is a grouping-only benchmark, not an end-to-end production test.</p>
</section>

<footer>Sources: <code>evaluation/results/large_face_grouping_100k/REPORT.md</code>, <code>evaluation/results/lfw_fair_comparison_redo2026/REPORT.md</code>, <code>evaluation/results/lfw_full_frame_clustering_redo2026/REPORT.md</code>. Interactive and dependency-free, generated by <code>scripts/build_grouping_story.py</code>.</footer>
</main>
<div class="tip" id="tip"></div>
<script>
const DATA = __DATA__;

const fmtPct = v => (v === null || v === undefined) ? 'n/a' : (v * 100).toFixed(1) + '%';
const fmtNum = v => (v === null || v === undefined) ? 'n/a' : Number(v).toFixed(4);
const labels = {
  current: 'Current: PHP HDBSCAN',
  activeSame: 'Hybrid active (same n=2,000)',
  tunedSame: 'Hybrid tuned (same n=2,000)',
  activeFull: 'Hybrid active (100,000)',
  tunedFull: 'Hybrid tuned (100,000)'
};
const tips = {
  current: 'Current Recognize production algorithm (PHP HDBSCAN, min_cluster_separation=0.7, max_edge_length=1.0) on a random fixed subset of 2,000 faces.',
  activeSame: 'SchBenedikt/face hybrid grouper with current local settings 0.37 / 0.05 on exactly the same 2,000 faces.',
  tunedSame: 'Hybrid grouper with tuned threshold 0.45 / 0.05 on exactly the same 2,000 faces.',
  activeFull: 'Hybrid active 0.37 / 0.05 on all 100,000 faces. Low noise, but false merges (precision 76.58%).',
  tunedFull: 'Hybrid tuned 0.45 / 0.05 on all 100,000 faces. Clearly fewer false merges (precision 99.29%).'
};

const cur = DATA.large.current_subsets.find(r => r.points === 2000);
const rowsFor = () => ({
  current: cur,
  activeSame: cur.hybrid_active_same_subset,
  tunedSame: cur.hybrid_tuned_same_subset,
  activeFull: DATA.large.hybrid_active_full,
  tunedFull: DATA.large.hybrid_tuned_full
});
const rows = rowsFor();
const metrics = {
  recall: {label:'Same-face pairs kept together', key:'same_identity_pair_recall', better:'higher', desc:'Share of all pairs of two images of the same person that land in the same group.'},
  intact: {label:'Identities in exactly one group', key:'identities_intact_single_group_rate', better:'higher', desc:'Share of people whose faces are all in exactly one group.'},
  noise: {label:'Faces ungrouped (noise)', key:'noise_rate', better:'lower', desc:'Share of faces that the algorithm does not assign to any group.'},
  precision: {label:'Pairwise precision', key:'pairwise_precision', better:'higher', desc:'Share of merged pairs that are really the same person.'},
  f1: {label:'Pairwise F1', key:'pairwise_f1', better:'higher', desc:'Combination of precision and recall for grouping.'},
  split: {label:'Identities split into 2+ groups', key:'identities_split_into_multiple_groups_rate', better:'lower', desc:'Share of people split across multiple groups.'}
};
let activeMetric = 'recall';
const colors = {current:'bad', activeSame:'', tunedSame:'good', activeFull:'', tunedFull:'good'};
const order = ['current','activeSame','tunedSame','activeFull','tunedFull'];

function buildPills(el, entries, active, onPick) {
  el.innerHTML = '';
  entries.forEach(([key, label]) => {
    const b = document.createElement('button');
    b.className = 'pill' + (key === active ? ' active' : '');
    b.textContent = label;
    b.type = 'button';
    b.onclick = () => { onPick(key); buildPills(el, entries, key, onPick); };
    el.appendChild(b);
  });
}

function barRow(label, value, color, tipText) {
  const row = document.createElement('div');
  row.className = 'bar-row';
  row.innerHTML = `<div class="bar-label">${label}</div><div class="bar-track"><div class="bar-fill ${color}"></div></div><div class="bar-val">${fmtPct(value)}</div>`;
  const fill = row.querySelector('.bar-fill');
  const pct = value === null || value === undefined ? 0 : Math.max(0, Math.min(100, value * 100));
  requestAnimationFrame(() => fill.style.width = pct + '%');
  row.addEventListener('mousemove', e => showTip(e, tipText));
  row.addEventListener('mouseleave', hideTip);
  return row;
}

function renderMetric() {
  const m = metrics[activeMetric];
  const el = document.getElementById('metric-bars');
  el.innerHTML = '';
  order.forEach(key => {
    const v = rows[key] ? rows[key][m.key] : null;
    el.appendChild(barRow(labels[key], v, colors[key], `${labels[key]}: ${fmtPct(v)} · ${m.desc}`));
  });
  const curV = rows.current[m.key], bestV = rows.tunedSame[m.key];
  const diff = (curV === null || bestV === null) ? 'n/a' : ((bestV - curV) * 100).toFixed(1) + ' percentage points';
  const verb = m.better === 'higher' ? 'higher is better' : 'lower is better';
  document.getElementById('metric-callout').textContent = `${m.label}: ${verb}. Difference between current (n=2,000) and hybrid tuned on the same 2,000 images: ${diff}. On all 100,000 images, the current algorithm stays in timeout.`;
}

buildPills(document.getElementById('metric-pills'),
  Object.entries(metrics).map(([k,v]) => [k, v.label]),
  activeMetric,
  key => { activeMetric = key; renderMetric(); });
renderMetric();

// Waffle: each square = ~1% identities for n=2000 (902 identities)
const waffleSets = {
  current: {title:'Current: PHP HDBSCAN (n=2,000)', row: cur},
  activeSame: {title:'Hybrid active 0.37 (same n=2,000)', row: cur.hybrid_active_same_subset},
  tunedSame: {title:'Hybrid tuned 0.45 (same n=2,000)', row: cur.hybrid_tuned_same_subset}
};
let activeWaffle = 'current';
function renderWaffle() {
  const item = waffleSets[activeWaffle];
  const r = item.row;
  const total = r.identities;
  const intact = r.identities_intact_single_group;
  const split = r.identities_split_into_multiple_groups;
  const ungrouped = r.identities_with_ungrouped_faces;
  const allUngrouped = r.identities_all_faces_ungrouped || 0;
  // mutually exclusive-ish categories for the visual: intact, split (without ungrouped), has ungrouped only, both
  const rest = Math.max(0, total - intact);
  let nIntact = Math.round(intact / total * 100);
  let nSplit = Math.round(Math.min(rest, split) / total * 100);
  let nUngrouped = Math.round(Math.min(rest - Math.min(rest, split), Math.max(0, ungrouped - split)) / total * 100);
  let nPartial = 100 - nIntact - nSplit - nUngrouped;
  if (nIntact + nSplit + nUngrouped > 100) { nUngrouped = Math.max(0, 100 - nIntact - nSplit); nPartial = 0; }
  const grid = document.getElementById('waffle-grid');
  grid.innerHTML = '';
  const seq = [];
  for (let i=0;i<nIntact;i++) seq.push('intact');
  for (let i=0;i<nSplit;i++) seq.push('split');
  for (let i=0;i<nUngrouped;i++) seq.push('ungrouped');
  for (let i=0;i<nPartial;i++) seq.push('partial');
  while (seq.length < 100) seq.push('ungrouped');
  seq.slice(0,100).forEach(kind => {
    const d = document.createElement('div');
    d.className = kind;
    d.title = kind === 'intact' ? 'Identity stays in one group' : kind === 'split' ? 'Identity is split across multiple groups' : kind === 'ungrouped' ? 'Contains ungrouped faces' : 'Partly ungrouped';
    grid.appendChild(d);
  });
  document.getElementById('waffle-legend').innerHTML = `
    <div class="big-number">${fmtPct(intact/total)}</div>
    <p><b>${intact} of ${total}</b> identities stay in exactly one group.</p>
    <p><span class="dot" style="background:#16856b"></span> Intact: ${intact}</p>
    <p><span class="dot" style="background:#e08a1e"></span> Split into 2+ groups: ${split}</p>
    <p><span class="dot" style="background:#d84343"></span> Contains ungrouped faces: ${ungrouped} (all faces ungrouped: ${allUngrouped})</p>
    <p style="color:#5a6b7f;font-size:.8rem">Each square stands for about 1% of the ${total} identities.</p>`;
}
buildPills(document.getElementById('waffle-pills'),
  Object.entries(waffleSets).map(([k,v]) => [k, v.title]),
  activeWaffle,
  key => { activeWaffle = key; renderWaffle(); });
renderWaffle();

// LFW fair comparison
const lfwVariant = DATA.lfw.variants.find(v => v.key === 'lfw_full');
const lfwMap = {
  current: lfwVariant.rows.find(r => r.name.includes('recognize_backend current (PHP')),
  hybridOnly: lfwVariant.rows.find(r => r.name.includes('recognize_backend embeddings + SchBenedikt')),
  fullNew: lfwVariant.rows.find(r => r.name.includes('SchBenedikt/face current (hybrid'))
};
const lfwMetrics = {
  f1: {label:'Pairwise F1', key:'pairwise_f1'},
  recall: {label:'Same-face pairs kept together', key:'pairwise_recall'},
  noise: {label:'Ungrouped noise', key:'noise_rate'}
};
let activeLfw = 'f1';
function renderLfw() {
  const m = lfwMetrics[activeLfw];
  const el = document.getElementById('lfw-bars'); el.innerHTML = '';
  [['current', lfwMap.current, 'Current: Recognize + PHP HDBSCAN', 'bad'],
   ['hybridOnly', lfwMap.hybridOnly, 'Hybrid grouper on Recognize embeddings', 'good'],
   ['fullNew', lfwMap.fullNew, 'SchBenedikt/face current (hybrid)', 'good']].forEach(([k,r,label,color]) => {
    const v = r ? r[m.key] : null;
    el.appendChild(barRow(label, v, color, `${label}: ${fmtPct(v)}`));
  });
  const curRow = lfwMap.current;
  const hyRow = lfwMap.hybridOnly;
  document.getElementById('lfw-callout').textContent = `LFW 300 images: current ${curRow.intact}/${curRow.identities} identities intact, ${fmtPct(curRow.noise_rate)} noise, F1 ${fmtNum(curRow.pairwise_f1)}. With hybrid on the same Recognize embeddings: ${hyRow.intact}/${hyRow.identities} intact, ${fmtPct(hyRow.noise_rate)} noise, F1 ${fmtNum(hyRow.pairwise_f1)}.`;
}
buildPills(document.getElementById('lfw-pills'),
  Object.entries(lfwMetrics).map(([k,v]) => [k,v.label]), activeLfw,
  key => { activeLfw = key; renderLfw(); });
renderLfw();

// Summary table
const summaryRows = [
  ['Current · PHP HDBSCAN · n=300', cur, true],
  ['Current · PHP HDBSCAN · n=1,000', DATA.large.current_subsets.find(r=>r.points===1000)],
  ['Current · PHP HDBSCAN · n=2,000', cur],
  ['Hybrid active · 0.37 · n=2,000', cur.hybrid_active_same_subset],
  ['Hybrid tuned · 0.45 · n=2,000', cur.hybrid_tuned_same_subset],
  ['Hybrid active · 0.37 · n=100,000', DATA.large.hybrid_active_full],
  ['Hybrid tuned · 0.45 · n=100,000', DATA.large.hybrid_tuned_full]
];
// fix n=300 row from actual data
summaryRows[0][1] = DATA.large.current_subsets.find(r=>r.points===300);
const tbody = document.getElementById('summary-table');
summaryRows.forEach(([label, r]) => {
  if (!r) return;
  const tr = document.createElement('tr');
  tr.innerHTML = `<td>${label}</td><td>${fmtPct(r.same_identity_pair_recall)}</td><td>${r.identities_intact_single_group}/${r.identities} (${fmtPct(r.identities_intact_single_group_rate)})</td><td>${fmtPct(r.identities_split_into_multiple_groups_rate)}</td><td>${fmtPct(r.noise_rate)}</td><td>${fmtPct(r.pairwise_precision)}</td><td>${fmtNum(r.pairwise_f1)}</td>`;
  tbody.appendChild(tr);
});

// Precision-recall scatter (measured official points)
function renderScatter() {
  const pts = [
    {label:'Current n=1,000', x: DATA.large.current_subsets.find(r=>r.points===1000), color:'#d84343', tip:'Current PHP HDBSCAN on n=1,000: 33.6% same-face pairs kept, 98.83% precision, 89.00% noise.'},
    {label:'Current n=2,000', x: cur, color:'#d84343', tip:'Current PHP HDBSCAN on n=2,000: 30.06% same-face pairs kept, 99.54% precision, 87.15% noise.'},
    {label:'Hybrid active · same 2k', x: cur.hybrid_active_same_subset, color:'#235b8a', tip:'Hybrid active 0.37 on same 2,000: 89.65% same-face pairs kept, 98.63% precision, 0% noise.'},
    {label:'Hybrid tuned · same 2k', x: cur.hybrid_tuned_same_subset, color:'#16856b', tip:'Hybrid tuned 0.45 on same 2,000: 83.97% same-face pairs kept, 99.59% precision, 0% noise.'},
    {label:'Hybrid active · 100k', x: DATA.large.hybrid_active_full, color:'#235b8a', tip:'Hybrid active 0.37 on full 100,000: 92.68% same-face pairs kept, 76.58% precision (false-merge chains).'},
    {label:'Hybrid tuned · 100k', x: DATA.large.hybrid_tuned_full, color:'#16856b', tip:'Hybrid tuned 0.45 on full 100,000: 90.39% same-face pairs kept, 99.29% precision, F1 0.9463; still 79.52% identities split.'}
  ].filter(p => p.x && p.x.pairwise_precision !== null && p.x.pairwise_precision !== undefined);
  const W=760,H=360,padL=58,padR=22,padT=22,padB=50;
  const sx = v => padL + v*(W-padL-padR);
  const sy = v => padT + (1 - (v-0.70)/(0.30))*(H-padT-padB);
  let svg = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto;display:block" role="img" aria-label="Precision versus same-face recall scatter plot">`;
  svg += `<rect x="${padL}" y="${padT}" width="${W-padL-padR}" height="${H-padT-padB}" fill="#f8fbfd" stroke="#dce5ee"/>`;
  for (let g=0.70; g<=1.0001; g+=0.05) { const y=sy(g); svg += `<line x1="${padL}" y1="${y}" x2="${W-padR}" y2="${y}" stroke="#e5edf4"/><text x="${padL-8}" y="${y+4}" text-anchor="end" font-size="11" fill="#5a6b7f">${(g*100).toFixed(0)}%</text>`; }
  for (let r=0; r<=1.0001; r+=0.2) { const x=sx(r); svg += `<line x1="${x}" y1="${padT}" x2="${x}" y2="${H-padB}" stroke="#e5edf4"/><text x="${x}" y="${H-padB+20}" text-anchor="middle" font-size="11" fill="#5a6b7f">${(r*100).toFixed(0)}%</text>`; }
  svg += `<text x="${(padL+W-padR)/2}" y="${H-8}" text-anchor="middle" font-size="12" fill="#132235">Same-face pairs kept together (higher is better) →</text>`;
  svg += `<text x="16" y="${(padT+H-padB)/2}" text-anchor="middle" font-size="12" fill="#132235" transform="rotate(-90 16 ${(padT+H-padB)/2})">Pairwise precision (70–100%, higher is better) →</text>`;
  pts.forEach((p,i) => {
    const x=sx(p.x.same_identity_pair_recall), y=sy(p.x.pairwise_precision);
    svg += `<circle class="pr-dot" data-tip="${p.tip}" cx="${x}" cy="${y}" r="8" fill="${p.color}" stroke="#fff" stroke-width="2" style="cursor:pointer"/>`;
    const anchor = (p.label.includes('100k') && p.label.includes('Hybrid active')) ? 'end' : 'start';
    const dx = anchor === 'end' ? -11 : 11;
    const dy = (p.label.includes('current n=1')) ? -9 : (p.label.includes('Hybrid tuned · same') ? 16 : 4);
    svg += `<text x="${x+dx}" y="${y+dy}" text-anchor="${anchor}" font-size="10.5" fill="#132235">${p.label}</text>`;
  });
  svg += `</svg>`;
  const container = document.getElementById('pr-scatter');
  container.innerHTML = svg;
  container.querySelectorAll('.pr-dot').forEach(dot => {
    dot.addEventListener('mousemove', e => showTip(e, dot.dataset.tip));
    dot.addEventListener('mouseleave', hideTip);
  });
  document.getElementById('pr-callout').textContent = 'Current PHP HDBSCAN stays near 30% same-face pairs kept even on small subsets. Hybrid tuned keeps ~84–90% of same-face pairs and stays above 99% precision on both 2,000 and 100,000 images; the active 0.37 setting on 100k drops to 76.58% precision because of false-merge chains.';
}
renderScatter();

// Batch/incremental cards
const inc = DATA.incremental;
document.getElementById('batch-cards').innerHTML = `
  <div class="card bad"><div class="num">${fmtPct(inc.noise_rate)}</div><div class="lbl">Ungrouped faces in the emulated batch workflow (${inc.points} LFW faces, batch size ${inc.batch_size})</div><div class="tiny">${Math.round((inc.noise_rate||0)*inc.points)} of ${inc.points} faces left ungrouped.</div></div>
  <div class="card bad"><div class="num">${fmtPct(inc.pairwise_recall)}</div><div class="lbl">Same-face pairs kept together in the emulated batch workflow</div><div class="tiny">${inc.true_positive_pairs} of ${inc.true_same_pairs} same-face pairs.</div></div>
  <div class="card bad"><div class="num">${inc.predicted_clusters}</div><div class="lbl">Predicted groups for ${inc.identities} identities in the emulated batch workflow</div><div class="tiny">Precision is high (${fmtPct(inc.pairwise_precision)}) but recall collapses.</div></div>`;

// Scaling bars with linear/log toggle
let scaleMode = 'linear';
function renderScaling() {
  const el = document.getElementById('scale-bars');
  el.innerHTML = '';
  const maxSec = 180;
  const widthFor = sec => {
    if (scaleMode === 'log') {
      return Math.min(100, Math.max(2, Math.log10(Math.max(sec, 0.1) + 1) / Math.log10(maxSec + 1) * 100));
    }
    return Math.min(100, Math.max(1, sec / maxSec * 100));
  };
  DATA.large.current_subsets.forEach(r => {
    const sec = r.runtime && r.runtime.wall_seconds ? r.runtime.wall_seconds : 0;
    const row = document.createElement('div'); row.className = 'bar-row';
    row.innerHTML = `<div class="bar-label">Current · n=${r.points.toLocaleString('en-US')}</div><div class="bar-track"><div class="bar-fill bad"></div></div><div class="bar-val">${sec.toFixed(1)} s</div>`;
    const fill = row.querySelector('.bar-fill');
    requestAnimationFrame(() => fill.style.width = widthFor(sec) + '%');
    row.addEventListener('mousemove', e => showTip(e, `PHP HDBSCAN on ${r.points.toLocaleString('en-US')} faces: ${sec.toFixed(2)} s, ${fmtPct(r.same_identity_pair_recall)} same-face pairs kept together, ${fmtPct(r.noise_rate)} ungrouped.`));
    row.addEventListener('mouseleave', hideTip);
    el.appendChild(row);
  });
  const timeoutRow = document.createElement('div'); timeoutRow.className = 'bar-row';
  const timeoutSec = (DATA.large.current_full.runtime && DATA.large.current_full.runtime.wall_seconds) || 167;
  timeoutRow.innerHTML = `<div class="bar-label">Current · n=100,000 <small>Timeout (limit 120 s)</small></div><div class="bar-track"><div class="bar-fill bad"></div></div><div class="bar-val">~${timeoutSec.toFixed(0)} s</div>`;
  const tf = timeoutRow.querySelector('.bar-fill');
  requestAnimationFrame(() => tf.style.width = widthFor(timeoutSec) + '%');
  timeoutRow.addEventListener('mousemove', e => showTip(e, `Current PHP HDBSCAN aborts on 100,000 faces after ~${timeoutSec.toFixed(0)} s with timeout (limit 120 s).`));
  timeoutRow.addEventListener('mouseleave', hideTip);
  el.appendChild(timeoutRow);
  const hybridRow = document.createElement('div'); hybridRow.className = 'bar-row';
  const hSec = (DATA.large.hybrid_tuned_full.runtime && DATA.large.hybrid_tuned_full.runtime.wall_seconds) || 0;
  hybridRow.innerHTML = `<div class="bar-label">Hybrid tuned · n=100,000</div><div class="bar-track"><div class="bar-fill good"></div></div><div class="bar-val">${hSec.toFixed(1)} s</div>`;
  const hf = hybridRow.querySelector('.bar-fill');
  requestAnimationFrame(() => hf.style.width = widthFor(hSec) + '%');
  hybridRow.addEventListener('mousemove', e => showTip(e, `Hybrid grouper on all 100,000 faces: ${hSec.toFixed(1)} s, ${fmtPct(DATA.large.hybrid_tuned_full.same_identity_pair_recall)} same-face pairs kept together, precision ${fmtPct(DATA.large.hybrid_tuned_full.pairwise_precision)}.`));
  hybridRow.addEventListener('mouseleave', hideTip);
  el.appendChild(hybridRow);
}
buildPills(document.getElementById('scale-pills'), [['linear','Linear scale'],['log','Log scale']], scaleMode, key => { scaleMode = key; renderScaling(); });
renderScaling();

// Tooltip helper
const tipEl = document.getElementById('tip');
function showTip(e, text) {
  tipEl.textContent = text;
  tipEl.style.opacity = 1;
  tipEl.style.left = Math.min(window.innerWidth - 270, e.clientX + 12) + 'px';
  tipEl.style.top = Math.max(8, e.clientY - 38) + 'px';
}
function hideTip(){ tipEl.style.opacity = 0; }

// Hero callout
document.getElementById('hero-callout').textContent = 'In short: the current grouper detects most faces but does not assign them to groups. On the same 2,000 images, the hybrid grouper improves “in one group” from 1.44% to 89.02% and lowers noise from 87.15% to 0%.';
</script>
</body>
</html>
"""


def main() -> int:
    data = {"large": large_data(), "lfw": fair_data(), "incremental": incremental_data()}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
