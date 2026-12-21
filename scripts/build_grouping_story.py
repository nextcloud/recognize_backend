#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build a self-contained interactive HTML story about grouping failures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
LARGE = ROOT / "evaluation/results/large_face_grouping_100k_solution/summary.json"
FAIR = ROOT / "evaluation/results/lfw_fair_comparison_redo2026/summary.json"
INCREMENTAL = ROOT / "evaluation/results/lfw_full_frame_clustering_redo2026/summary.json"
CFP = ROOT / "evaluation/results/cfp_fp_seed20261123/summary.json"
CFP_PAD = ROOT / "evaluation/results/cfp_fp_seed20261123_pad64_diagnostic/summary.json"
LFW_CROP = ROOT / "evaluation/results/lfw_people_crop_redo2026/summary.json"
LFW_PAD = ROOT / "evaluation/results/lfw_people_crop_pad64_redo2026/summary.json"
WIDER = ROOT / "evaluation/results/wider_face_val/summary.json"
PER_ID = ROOT / "evaluation/results/large_face_grouping_100k/per_identity_grouping.csv"
OUT = ROOT / "evaluation/results/grouping_problems_visualization.html"


def pick(row: dict, keys: list[str]) -> dict:
    return {key: row.get(key) for key in keys}


def large_data() -> dict:
    summary = json.loads(LARGE.read_text())
    row_keys = [
        "name", "points", "identities", "status",
        "same_identity_pair_recall", "same_identity_pair_miss_rate",
        "identities_intact_single_group", "identities_intact_single_group_rate",
        "identities_one_assigned_group", "identities_one_assigned_group_rate",
        "identities_split_into_multiple_groups", "identities_split_into_multiple_groups_rate",
        "identities_with_ungrouped_faces", "identities_all_faces_ungrouped",
        "noise_points", "noise_rate", "pairwise_precision", "pairwise_f1",
        "false_merge_clusters", "false_merge_faces", "false_merged_identities",
        "group_count_histogram", "predicted_clusters_excluding_noise", "clusters_per_identity",
    ]
    subsets = []
    for row in summary["current"]["subsets"]:
        item = pick(row, row_keys)
        item["runtime"] = pick(row.get("runtime") or {}, ["wall_seconds"])
        item["hybrid_active_same_subset"] = pick(row.get("hybrid_same_subset") or {}, row_keys)
        item["hybrid_tuned_same_subset"] = pick(row.get("hybrid_tuned_same_subset") or {}, row_keys)
        item["graph_same_subset"] = pick(row.get("graph_same_subset") or {}, row_keys)
        subsets.append(item)
    return {
        "input": summary["input"],
        "current_subsets": subsets,
        "current_full": pick(summary["current"]["full_attempt"] or {}, ["status", "runtime", "points"]),
        "hybrid_active_full": pick(summary["hybrid"]["full"], row_keys + ["runtime"]),
        "hybrid_tuned_full": pick(summary["hybrid_tuned"]["full"], row_keys + ["runtime"]),
        "graph_full": pick(summary["graph"]["full"], row_keys + ["runtime"]),
        "graph_sweep": [pick(r, row_keys + ["parameters"]) for r in summary["graph"]["sweep"]],
        "graph_core_min_sweep": [pick(r, row_keys + ["parameters"]) for r in summary["graph"]["core_min_sweep"]],
        "graph_parameters": summary["graph"]["parameters"],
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


def detection_data() -> dict:
    cfp = json.loads(CFP.read_text())
    cfp_pad = json.loads(CFP_PAD.read_text())
    crop = json.loads(LFW_CROP.read_text())
    crop_pad = json.loads(LFW_PAD.read_text())
    wider = json.loads(WIDER.read_text())
    scenarios = wider["scenario_diagnostics"]["scenarios"]
    return {
        "cfp": {
            "considered": cfp["processing"]["images_considered"],
            "embedded": cfp["processing"]["images_embedded"],
            "no_face": cfp["processing"]["no_face"],
            "pairs_scored": cfp["verification"].get("pairs_scored", 0),
            "requested_pairs": cfp["dataset"]["requested_pairs"],
        },
        "cfp_pad": {
            "considered": cfp_pad["processing"]["images_considered"],
            "embedded": cfp_pad["processing"]["images_embedded"],
            "pairs_scored": cfp_pad["verification"].get("pairs_scored", 0),
            "auc": cfp_pad["verification"].get("auc"),
            "eer": cfp_pad["verification"].get("eer"),
        },
        "lfw_crop": {
            "considered": crop["processing"]["images_considered"],
            "embedded": crop["processing"]["images_embedded"],
            "no_face": crop["processing"]["no_face"],
        },
        "lfw_pad": {
            "considered": crop_pad["processing"]["images_considered"],
            "embedded": crop_pad["processing"]["images_embedded"],
            "top1": crop_pad["retrieval"]["top1"],
            "auc": crop_pad["verification"]["auc"],
            "eer": crop_pad["verification"]["eer"],
        },
        "wider": {
            "quality": {
                "easy": {"ap": wider["settings"]["easy"]["ap"], "ap_prod": wider["settings"]["easy"]["ap_production_filtered"]},
                "medium": {"ap": wider["settings"]["medium"]["ap"], "ap_prod": wider["settings"]["medium"]["ap_production_filtered"]},
                "hard": {"ap": wider["settings"]["hard"]["ap"], "ap_prod": wider["settings"]["hard"]["ap_production_filtered"]},
            },
            "overall_recall": wider["scenario_diagnostics"]["recall"],
            "precision": wider["scenario_diagnostics"]["precision"],
            "scenarios": [
                ("Heavy occlusion", scenarios["occlusion"]["heavy_occlusion"]["recall"]),
                ("Partial occlusion", scenarios["occlusion"]["partial_occlusion"]["recall"]),
                ("Heavy blur", scenarios["blur"]["heavy_blur"]["recall"]),
                ("Tiny faces <10px", scenarios["face_size"]["lt_10px"]["recall"]),
                ("Faces 10-20px", scenarios["face_size"]["10_to_20px"]["recall"]),
                ("Clear faces", scenarios["blur"]["clear"]["recall"]),
                ("Normal blur", scenarios["blur"]["normal_blur"]["recall"]),
            ],
        },
    }


def structural_data() -> list[dict]:
    import csv
    from evaluation.clustering.algorithms import recognize_min_cluster_size
    rows = list(csv.DictReader(PER_ID.open()))
    out = []
    for n in (300, 1000, 2000):
        conf = f"current_php_subset_{n}"
        sub = [row for row in rows if row["configuration"] == conf]
        min_size = recognize_min_cluster_size(n)
        small = [row for row in sub if int(row["faces"]) < min_size]
        small_noise = [row for row in small if int(row.get("noise_points") or 0) > 0]
        out.append({
            "n": n,
            "min_cluster_size": min_size,
            "identities": len(sub),
            "small_identities": len(small),
            "small_share": len(small) / len(sub) if sub else None,
            "small_faces": sum(int(row["faces"]) for row in small),
            "small_faces_share": sum(int(row["faces"]) for row in small) / n if n else None,
            "small_with_noise": len(small_noise),
            "noise_rate": sum(int(row.get("noise_points") or 0) for row in sub) / n if n else None,
        })
    return out


def batch_data() -> list[dict]:
    summary = json.loads(INCREMENTAL.read_text())
    batches = summary["incremental"]["batches"]
    return [{
        "batch": b["batch"],
        "fresh": b["fresh"],
        "php_clusters": b["php_clusters"],
        "unclustered_fresh": b["unclustered_fresh"],
        "cumulative_pairwise_recall": b["cumulative_pairwise_recall"],
        "cumulative_noise_rate": b["cumulative_noise_rate"],
        "cumulative_predicted_clusters_excluding_noise": b["cumulative_predicted_clusters_excluding_noise"],
    } for b in batches]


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
nav.toc{position:sticky;top:0;z-index:10;background:#ffffffee;backdrop-filter:blur(6px);border-bottom:1px solid var(--line);padding:8px 16px;display:flex;flex-wrap:wrap;gap:6px;justify-content:center}
nav.toc a{font-size:.8rem;color:var(--ink);text-decoration:none;border:1px solid var(--line);border-radius:999px;padding:5px 10px;background:#fff}
nav.toc a:hover{border-color:var(--accent);color:var(--accent)}
.problem-tag{display:inline-block;font-size:.72rem;font-weight:700;text-transform:uppercase;letter-spacing:.04em;background:#fff0f0;color:#b52d2d;border:1px solid #f0b8b8;border-radius:999px;padding:2px 8px;margin-bottom:6px}
.problem-tag.medium{background:#fff7e8;color:#a56610;border-color:#f0d09a}
.problem-tag.good{background:#e9f8f3;color:#14755f;border-color:#a8dcd0}
.mini-table td,.mini-table th{font-size:.82rem}
footer{color:var(--muted);font-size:.78rem;max-width:1160px;margin:0 auto;padding:0 18px 28px}
@media(max-width:650px){.bar-row{grid-template-columns:1fr;gap:3px}.bar-val{text-align:left}.waffle{grid-template-columns:repeat(10,17px)}.waffle div{width:17px;height:17px}}
</style>
</head>
<body>
<header><div class="wrap">
<span class="badge">Interactive data story · updated December 2026</span>
<h1>Faces are often put into the wrong groups</h1>
<p>The current Recognize algorithm (PHP HDBSCAN) leaves 87% of faces ungrouped on 2,000 faces. On 100,000 faces, one single pass hits a timeout. The interactive charts show the problem and the measured improvement paths, including the proposed kNN graph grouper.</p>
</div></header>
<nav class="toc" aria-label="Sections">
  <a href="#overview">Overview</a><a href="#compare">Grouping</a><a href="#structural">Structural defect</a><a href="#scaling">Scaling</a><a href="#batch">Batching</a><a href="#detection">Detection</a><a href="#tradeoff">Trade-off</a><a href="#solution">kNN solution</a><a href="#coverage">Scope</a><a href="#problems">Problems & fixes</a>
</nav>
<main class="wrap">

<section id="overview">
<h2>Bottom line: the grouping core is not production-ready</h2>
<p class="sub">Evidence from 100,000 anonymized CASIA-WebFace images plus smaller LFW/CFP/ WIDER checks. All grouping methods receive identical embeddings. The main failure is grouping plus edge-case detection, not the face embedding model itself.</p>
<div class="cards">
  <div class="card bad"><div class="num">87.2%</div><div class="lbl">Current faces left ungrouped at n=2,000</div><div class="tiny">1,743 of 2,000 faces stay isolated; only 1.44% (13/902) of identities stay complete.</div></div>
  <div class="card bad"><div class="num">30.1%</div><div class="lbl">Current same-face pairs kept together at n=2,000</div><div class="tiny">69.9% of pairs of the same person are separated. At n=300 current keeps 0.0%.</div></div>
  <div class="card bad"><div class="num">Timeout</div><div class="lbl">Current PHP HDBSCAN on 100,000 faces</div><div class="tiny">One single pass hits the 120 s limit after ~138 s (167 s in the first run); n=2,000 already takes ~17 s.</div></div>
  <div class="card bad"><div class="num">8.1%</div><div class="lbl">CFP-FP profile faces embedded by current detection</div><div class="tiny">Only 137/1,699 images detected; 0/1,000 verification pairs score. Tight LFW crops: 1/300 detected.</div></div>
  <div class="card good"><div class="num">80.1%</div><div class="lbl">Identities with one assigned group — proposed kNN graph grouper (100,000 faces)</div><div class="tiny">1,667 groups for 1,650 identities (1.01 per identity); precision 99.01%; 19.70% split; 4.70% ungrouped (experimental, grouping-only).</div></div>
</div>
<div class="callout" id="hero-callout"></div>
<p class="note"><b>Good news:</b> the embedding/verification model itself is strong on clean full-frame images: LFW full-frame Top-1 98.99%, AUC 0.9914, EER 1.95%. The defects are concentrated in <b>clustering</b>, <b>batch/incremental workflow</b> and <b>detector edge cases</b> (tight crops, profiles, small/blurred/occluded faces).</p>
</section>

<section id="compare">
<h2>Current grouper vs. measured alternatives</h2>
<p class="sub">Pick a metric. Current PHP HDBSCAN plus the two hybrid rows with n=2,000 use exactly the same 2,000 images. The 100,000 rows use all faces.</p>
<div class="pillbar" id="metric-pills"></div>
<div class="bars" id="metric-bars"></div>
<div class="legend">
  <span><i class="dot" style="background:#c93b3b"></i>Current (PHP HDBSCAN, n=2,000)</span>
  <span><i class="dot" style="background:#c27616"></i>Hybrid active (0.37 / 0.05)</span>
  <span><i class="dot" style="background:#235b8a"></i>Hybrid tuned (0.45 / 0.05)</span>
  <span><i class="dot" style="background:#14755f"></i>kNN graph grouper (0.45, proposed)</span>
</div>
<p class="callout" id="metric-callout"></p>
</section>

<section id="structural">
<h2>Structural defect: small identities can never form their own group</h2>
<p class="sub">The current grouper sets a minimum cluster size that grows with the number of faces: n=300 needs 3 faces, n=1,000 needs 4, n=2,000 needs 5. Any person with fewer faces than that minimum cannot become their own cluster in a single pass and is marked as noise. Random subsets contain mostly such small identities.</p>
<div class="bars" id="structural-bars"></div>
<table class="table mini-table" id="structural-table"></table>
<p class="callout" id="structural-callout"></p>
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
<p class="sub">Runtime of the current PHP HDBSCAN (real PHP execution) on growing subsets and the attempted run on all 100,000 faces. The hybrid grouper needs ~8–10 seconds on 100,000 images; the proposed kNN graph grouper needs ~120 seconds for exact top-10 neighbour search on CPU (graph construction is under a second).</p>
<div class="pillbar" id="scale-pills"></div>
<div class="bars" id="scale-bars"></div>
<p class="callout">The 2,000-face subset already needs ~17 seconds. At 100,000, the attempt hits the 120 s limit after ~138 seconds (167 s in the first run). Use the log scale to compare short hybrid runs (~10 s) and the ~120 s graph neighbour search with slow or timed-out current runs. Production uses batches; the emulated batch run below shows that batching can make fragmentation worse.</p>
</section>

<section id="detection">
<h2>More problems: detection misses tight crops, profiles and hard faces</h2>
<div class="grid2">
  <div>
    <span class="problem-tag">Detection coverage</span>
    <h3>Profiles and tight crops are rejected</h3>
    <div class="bars" id="coverage-bars"></div>
    <p class="callout" id="coverage-callout"></p>
  </div>
  <div>
    <span class="problem-tag">Hard-face recall</span>
    <h3>WIDER FACE at the production 0.5 cutoff</h3>
    <div class="bars" id="wider-bars"></div>
    <p class="callout" id="wider-callout"></p>
  </div>
</div>
<p class="note">The 64px padding runs are diagnostic only (applied outside production) and show how sensitive the detector is to margin.</p>
</section>

<section id="tradeoff">
<h2>Same-face pairs vs. precision: the grouping trade-off</h2>
<p class="sub">Each point is a measured grouper configuration on 100,000 faces (current PHP HDBSCAN: 1,000 and 2,000 subsets). Top-right is better: many same-face pairs kept together and few false merges. Hover a point for details. Current PHP HDBSCAN sits far left; the proposed kNN graph grouper and the tuned hybrid are top-right.</p>
<div class="pillbar" id="scatter-legend">
  <span class="pill" style="cursor:default"><i class="dot" style="background:#d84343"></i>Current PHP HDBSCAN</span>
  <span class="pill" style="cursor:default"><i class="dot" style="background:#c27616"></i>Hybrid active (0.37)</span>
  <span class="pill" style="cursor:default"><i class="dot" style="background:#235b8a"></i>Hybrid tuned (0.45)</span>
  <span class="pill" style="cursor:default"><i class="dot" style="background:#14755f"></i>kNN graph grouper (0.45)</span>
</div>
<div id="pr-scatter" style="border:1px solid #dce5ee;border-radius:12px;padding:8px;background:#fff"></div>
<p class="callout" id="pr-callout"></p>
</section>

<section id="solution">
<h2>Proposed system: kNN graph grouper (experimental)</h2>
<p class="sub">The hybrid grouper still splits most identities at 100,000 faces. The proposed kNN graph grouper links each face to its top-10 cosine neighbours, keeps edges with similarity ≥ 0.45, groups connected components and leaves components with fewer than 5 faces ungrouped. It has no greedy centroid assignment and no library-size dependent minimum cluster size.</p>
<div class="cards" id="solution-cards"></div>
<h3 style="margin:16px 0 4px">Threshold sweep on 100,000 faces (k=10, core_min_size=5)</h3>
<table class="table mini-table" id="graph-sweep-table"></table>
<h3 style="margin:16px 0 4px">Core-min-size sweep (threshold 0.45)</h3>
<table class="table mini-table" id="graph-coremin-table"></table>
<p class="callout" id="solution-callout"></p>
</section>

<section id="batch">
<h2>Production batching makes the problem worse in the emulated workflow</h2>
<p class="sub">Emulated Recognize batch/incremental workflow around the real PHP HDBSCAN on 296 LFW full-frame faces: fixed batches of 120 with overlap voting. This is a small-sample emulation, not a 100k run and not a full Nextcloud server test.</p>
<div class="cards" id="batch-cards"></div>
<h3 style="margin:16px 0 4px">How recall falls and noise grows batch by batch</h3>
<div class="bars" id="batch-bars"></div>
<p class="callout">Single-pass current PHP HDBSCAN on these 296 faces had 15 ungrouped faces (5.07%) and 92.4% same-face pair recall. The emulated batch workflow leaves 191 of 296 faces ungrouped (64.53%), keeps only 168 of 564 same-face pairs together (29.79%) and produces 25 clusters for 62 identities. Batch 3 returns 0 PHP clusters and leaves all 56 fresh faces unclustered. Batching is a risk, not a fix. The 100k production batch workflow is still not measured.</p>
</section>

<section id="coverage">
<h2>What is measured, what is missing</h2>
<p class="sub">The evidence is strongest for grouping quality at 100k. Other important aspects are only partly covered or not covered. This table keeps the scope honest.</p>
<table class="table">
<thead><tr><th>Area</th><th>Status</th><th>What we have</th><th>What is still missing</th></tr></thead>
<tbody>
<tr><td>Same-face grouping at 100k</td><td><span class="badge" style="background:#e9f8f3;color:#14755f;border-color:#a8dcd0;margin:0">Measured</span></td><td>100,000 aligned CASIA-WebFace images, 1,650 anonymized identities; current PHP HDBSCAN (subsets + timeout), hybrid grouper and proposed kNN graph grouper; pair recall/precision/F1, one-group/split/ungrouped identities, threshold and core-min sweeps.</td><td>Real photos with detection/alignment; clean manual labels; independent validation data.</td></tr>
<tr><td>Detection and alignment</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Partly measured</span></td><td>LFW full-frame: 296/300 embedded; Top-1 98.99%, AUC 0.9914. CFP-FP profile: 137/1,699 detected, 0/1,000 pairs scored. Tight LFW crops: 1/300 detected. WIDER production cut-off recall: 51.4%. Diagnostic padding raises CFP to 1,620/1,699 and crops to 300/300.</td><td>Detection/alignment at 100k scale on real user photos; detector fix for profiles/tight crops/hard faces.</td></tr>
<tr><td>Production batch/incremental workflow</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Partly measured</span></td><td>Emulated around real PHP HDBSCAN on 296 LFW faces: 64.53% noise, 29.79% same-face pair recall, 25 clusters for 62 identities.</td><td>100k batch run; actual taskprocessing queue, DB mappers, ACL scoping.</td></tr>
<tr><td>Nextcloud server end-to-end</td><td><span class="badge" style="background:#fff0f0;color:#b52d2d;border-color:#f0b8b8;margin:0">Not measured</span></td><td>Only core PHP HDBSCAN and an emulated wrapper are exercised by the suite.</td><td>Real server, database, API, queue, user feedback constraints (must-link / cannot-link), memory and timing limits.</td></tr>
<tr><td>Labels and domain bias</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Caveat</span></td><td>CASIA-WebFace labels and LFW sample are documented; all results use only relative comparisons.</td><td>Clean manual labels and representative private photo collections.</td></tr>
<tr><td>Hardware and tuning</td><td><span class="badge" style="background:#fff7e8;color:#a56610;border-color:#f0d09a;margin:0">Limited</span></td><td>CPU-only host; hybrid (0.37 and 0.45) and kNN graph grouper compared on full 100k; graph still splits 19.70% of identities, leaves 4.70% ungrouped and its parameters were tuned on the same benchmark (in-sample); exact top-10 neighbour search ~120 s.</td><td>Target hardware/GPU runs, independent validation and an end-to-end Nextcloud test.</td></tr>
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
    <h3>Measured improvement paths</h3>
    <div class="step"><div class="n">1</div><div><b>Hybrid grouper on small samples</b><span>On the same 2,000 images, “same faces kept together” rises from 30.06% to 89.65%, noise falls from 87.15% to 0%, and 89.02% of identities stay intact (instead of 1.44%).</span></div></div>
    <div class="step"><div class="n">2</div><div><b>At 100,000 faces the hybrid still splits identities</b><span>The active hybrid threshold 0.37 creates many false merges on 100,000 images (precision 76.58%). With 0.45, precision rises to 99.29% and F1 to 0.9463, but 79.52% of identities are still split across multiple groups.</span></div></div>
    <div class="step"><div class="n">3</div><div><b>Proposed kNN graph grouper reduces duplicate groups</b><span>On 100,000 faces it creates 1,667 groups for 1,650 identities (1.01 per identity), keeps 92.08% of same-face pairs at 99.01% precision, puts 80.06% of identities in one assigned group (noise allowed) and reduces split identities to 19.70% (4.70% of faces ungrouped). 21.15% of identities are fully intact with no noise.</span></div></div>
    <div class="step"><div class="n">4</div><div><b>Next step: validate and decide</b><span>The graph grouper is experimental, not production code; threshold, k and core_min_size were tuned on the same benchmark, exact top-10 neighbour search takes ~120 s on this CPU host, and 298 mixed-identity clusters remain. An end-to-end Nextcloud test and an independent validation set are still needed.</span></div></div>
  </div>
</div>
</section>

<section id="table">
<h2>All key numbers at a glance</h2>
<table class="table">
<thead><tr><th>Method</th><th>Groups</th><th>Pairs kept</th><th>One assigned group (noise allowed)</th><th>Fully intact (no noise)</th><th>Split into 2+ groups</th><th>Ungrouped</th><th>Precision</th><th>F1</th></tr></thead>
<tbody id="summary-table"></tbody>
</table>
<p class="note">Important caveat: The 100k benchmark uses already aligned 112×112 faces; detection and alignment are excluded. CASIA-WebFace labels are web-collected and may contain errors. The numbers are therefore not a guarantee of production accuracy, but they clearly show the relative difference between the groupers. All identities are anonymized (`subject_XXXX`). This is a grouping-only benchmark, not an end-to-end production test. The kNN graph grouper used core_min_size=5, which suits this 100k set; on the small n=300/1,000/2,000 subsets it leaves most faces ungrouped, so those rows are not directly comparable to the 100k tuning (small libraries need a smaller fixed value such as 2–3, see the core-min sweep).</p>
</section>

<footer>Sources: <code>evaluation/results/large_face_grouping_100k_solution/REPORT.md</code>, <code>evaluation/results/large_face_grouping_100k/REPORT.md</code>, <code>evaluation/results/lfw_fair_comparison_redo2026/REPORT.md</code>, <code>evaluation/results/lfw_full_frame_clustering_redo2026/REPORT.md</code>. Interactive and dependency-free, generated by <code>scripts/build_grouping_story.py</code>.</footer>
</main>
<div class="tip" id="tip"></div>
<script>
const DATA = __DATA__;

const fmtPct = v => (v === null || v === undefined) ? 'n/a' : (v * 100).toFixed(1) + '%';
const fmtNum = v => (v === null || v === undefined) ? 'n/a' : Number(v).toFixed(4);
const labels = {
  current: 'Current: PHP HDBSCAN (n=2,000)',
  activeSame: 'Hybrid active (same n=2,000)',
  tunedSame: 'Hybrid tuned (same n=2,000)',
  activeFull: 'Hybrid active (100,000)',
  tunedFull: 'Hybrid tuned (100,000)',
  graphFull: 'kNN graph grouper 0.45 (100,000)'
};
const tips = {
  current: 'Current Recognize production algorithm (PHP HDBSCAN, min_cluster_separation=0.7, max_edge_length=1.0) on a random fixed subset of 2,000 faces.',
  activeSame: 'SchBenedikt/face hybrid grouper with current local settings 0.37 / 0.05 on exactly the same 2,000 faces.',
  tunedSame: 'Hybrid grouper with tuned threshold 0.45 / 0.05 on exactly the same 2,000 faces.',
  activeFull: 'Hybrid active 0.37 / 0.05 on all 100,000 faces. Low noise, but false merges (precision 76.58%).',
  tunedFull: 'Hybrid tuned 0.45 / 0.05 on all 100,000 faces. Clearly fewer false merges (precision 99.29%), but 79.52% of identities split.',
  graphFull: 'Proposed experimental kNN graph grouper (top-10 cosine neighbours, edge >= 0.45, components <5 faces ungrouped) on all 100,000 faces: 1,667 groups (1.01 per identity), precision 99.01%, 80.06% identities with one assigned group, 19.70% split, 4.70% ungrouped.'
};

const cur = DATA.large.current_subsets.find(r => r.points === 2000);
const rowsFor = () => ({
  current: cur,
  activeSame: cur.hybrid_active_same_subset,
  tunedSame: cur.hybrid_tuned_same_subset,
  activeFull: DATA.large.hybrid_active_full,
  tunedFull: DATA.large.hybrid_tuned_full,
  graphFull: DATA.large.graph_full
});
const rows = rowsFor();
const metrics = {
  recall: {label:'Same-face pairs kept together', key:'same_identity_pair_recall', better:'higher', desc:'Share of all pairs of two images of the same person that land in the same group.'},
  oneGroup: {label:'Identities with one assigned group (noise allowed)', key:'identities_one_assigned_group_rate', better:'higher', desc:'Share of people whose assigned faces are all in exactly one group; ungrouped faces are allowed.'},
  intact: {label:'Identities fully intact (no noise)', key:'identities_intact_single_group_rate', better:'higher', desc:'Share of people whose faces are all assigned to exactly one group with no ungrouped faces.'},
  noise: {label:'Faces ungrouped (noise)', key:'noise_rate', better:'lower', desc:'Share of faces that the algorithm does not assign to any group.'},
  precision: {label:'Pairwise precision', key:'pairwise_precision', better:'higher', desc:'Share of merged pairs that are really the same person.'},
  f1: {label:'Pairwise F1', key:'pairwise_f1', better:'higher', desc:'Combination of precision and recall for grouping.'},
  split: {label:'Identities split into 2+ groups', key:'identities_split_into_multiple_groups_rate', better:'lower', desc:'Share of people split across multiple groups.'}
};
let activeMetric = 'recall';
const colors = {current:'bad', activeSame:'warn', tunedSame:'', activeFull:'warn', tunedFull:'', graphFull:'good'};
const order = ['current','activeSame','tunedSame','activeFull','tunedFull','graphFull'];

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
  const curV = rows.current[m.key], graphV = rows.graphFull[m.key];
  const verb = m.better === 'higher' ? 'higher is better' : 'lower is better';
  document.getElementById('metric-callout').textContent = `${m.label}: ${verb}. Current PHP HDBSCAN (n=2,000): ${fmtPct(curV)}. kNN graph grouper (n=100,000): ${fmtPct(graphV)}. Hybrid tuned (n=100,000): ${fmtPct(rows.tunedFull[m.key])}. Current PHP HDBSCAN times out on all 100,000 faces.`;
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
  tunedSame: {title:'Hybrid tuned 0.45 (same n=2,000)', row: cur.hybrid_tuned_same_subset},
  tunedFull: {title:'Hybrid tuned 0.45 (n=100,000)', row: DATA.large.hybrid_tuned_full},
  graphFull: {title:'kNN graph grouper 0.45 (n=100,000)', row: DATA.large.graph_full}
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
    <p><span class="dot" style="background:#16856b"></span> Fully intact (all faces in one group, no noise): ${intact}</p>
    <p><span class="dot" style="background:#4c78a8"></span> One assigned group (noise allowed): ${fmtPct(r.identities_one_assigned_group_rate)}</p>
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
  ['Current · PHP HDBSCAN · n=300', DATA.large.current_subsets.find(r=>r.points===300)],
  ['Current · PHP HDBSCAN · n=1,000', DATA.large.current_subsets.find(r=>r.points===1000)],
  ['Current · PHP HDBSCAN · n=2,000', cur],
  ['Hybrid active · 0.37 · n=2,000', cur.hybrid_active_same_subset],
  ['Hybrid tuned · 0.45 · n=2,000', cur.hybrid_tuned_same_subset],
  ['Hybrid active · 0.37 · n=100,000', DATA.large.hybrid_active_full],
  ['Hybrid tuned · 0.45 · n=100,000', DATA.large.hybrid_tuned_full],
  ['kNN graph 0.45 · n=2,000 (core_min=5)', cur.graph_same_subset],
  ['kNN graph 0.45 · n=100,000', DATA.large.graph_full]
];
const tbody = document.getElementById('summary-table');
summaryRows.forEach(([label, r]) => {
  if (!r) return;
  const tr = document.createElement('tr');
  tr.innerHTML = `<td>${label}</td><td>${(r.predicted_clusters_excluding_noise ?? 0).toLocaleString('en-US')}</td><td>${fmtPct(r.same_identity_pair_recall)}</td><td>${fmtPct(r.identities_one_assigned_group_rate)}</td><td>${fmtPct(r.identities_intact_single_group_rate)}</td><td>${fmtPct(r.identities_split_into_multiple_groups_rate)}</td><td>${fmtPct(r.noise_rate)}</td><td>${fmtPct(r.pairwise_precision)}</td><td>${fmtNum(r.pairwise_f1)}</td>`;
  tbody.appendChild(tr);
});

// Precision-recall scatter (measured official points)
function renderScatter() {
  const pts = [
    {label:'Current n=1,000', x: DATA.large.current_subsets.find(r=>r.points===1000), color:'#d84343', anchor:'start', dx:11, dy:8, tip:'Current PHP HDBSCAN on n=1,000: 33.60% same-face pairs kept, 98.83% precision, 89.00% noise.'},
    {label:'Current n=2,000', x: cur, color:'#d84343', anchor:'start', dx:11, dy:-8, tip:'Current PHP HDBSCAN on n=2,000: 30.06% same-face pairs kept, 99.54% precision, 87.15% noise, 4.10% identities with one assigned group.'},
    {label:'Hybrid active · 100k', x: DATA.large.hybrid_active_full, color:'#c27616', anchor:'end', dx:-11, dy:4, tip:'Hybrid active 0.37 on full 100,000: 92.68% same-face pairs kept, 76.58% precision (false-merge chains), 73.82% identities split.'},
    {label:'Hybrid tuned · 100k', x: DATA.large.hybrid_tuned_full, color:'#235b8a', anchor:'end', dx:-11, dy:-8, tip:'Hybrid tuned 0.45 on full 100,000: 90.39% same-face pairs kept, 99.29% precision, F1 0.9463; still 79.52% identities split.'},
    {label:'kNN graph grouper · 100k', x: DATA.large.graph_full, color:'#14755f', anchor:'end', dx:-11, dy:16, tip:'Proposed kNN graph grouper 0.45 on full 100,000: 92.08% same-face pairs kept, 99.01% precision, F1 0.9542, 80.06% identities with one assigned group, 19.70% split, 4.70% noise.'}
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
    svg += `<text x="${x+p.dx}" y="${y+p.dy}" text-anchor="${p.anchor}" font-size="10.5" fill="#132235">${p.label}</text>`;
  });
  svg += `</svg>`;
  const container = document.getElementById('pr-scatter');
  container.innerHTML = svg;
  container.querySelectorAll('.pr-dot').forEach(dot => {
    dot.addEventListener('mousemove', e => showTip(e, dot.dataset.tip));
    dot.addEventListener('mouseleave', hideTip);
  });
  document.getElementById('pr-callout').textContent = 'Current PHP HDBSCAN stays near 30% same-face pairs kept on small subsets and times out at 100,000. Hybrid tuned reaches 99.29% precision and 90.39% pairs kept at 100k but splits 79.52% of identities. The proposed kNN graph grouper keeps 92.08% of pairs at 99.01% precision and reduces splits to 19.70% (4.70% ungrouped), in an experimental grouping-only evaluation.';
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
  const timeoutSec = (DATA.large.current_full.runtime && DATA.large.current_full.runtime.wall_seconds) || 138;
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
  const graphRow = document.createElement('div'); graphRow.className = 'bar-row';
  const gSec = (DATA.large.graph_full.runtime && DATA.large.graph_full.runtime.wall_seconds) || 0;
  graphRow.innerHTML = `<div class="bar-label">kNN graph grouper · n=100,000 <small>exact top-10 neighbour search, CPU</small></div><div class="bar-track"><div class="bar-fill good"></div></div><div class="bar-val">${gSec.toFixed(1)} s</div>`;
  const gf = graphRow.querySelector('.bar-fill');
  requestAnimationFrame(() => gf.style.width = widthFor(gSec) + '%');
  graphRow.addEventListener('mousemove', e => showTip(e, `Proposed kNN graph grouper on all 100,000 faces: ${gSec.toFixed(1)} s for exact top-10 neighbour search (graph construction and components under a second), ${fmtPct(DATA.large.graph_full.same_identity_pair_recall)} same-face pairs kept together, precision ${fmtPct(DATA.large.graph_full.pairwise_precision)}.`));
  graphRow.addEventListener('mouseleave', hideTip);
  el.appendChild(graphRow);
}
buildPills(document.getElementById('scale-pills'), [['linear','Linear scale'],['log','Log scale']], scaleMode, key => { scaleMode = key; renderScaling(); });
renderScaling();

// Structural defect bars
function renderStructural() {
  const el = document.getElementById('structural-bars'); el.innerHTML = '';
  DATA.structural.forEach(item => {
    el.appendChild(barRow(`n=${item.n} · min_cluster_size=${item.min_cluster_size}`, item.small_share, 'bad', `${item.small_identities} of ${item.identities} identities (${fmtPct(item.small_share)}) have fewer than ${item.min_cluster_size} faces; ${item.small_with_noise} of them contain ungrouped faces.`));
  });
  const t = document.getElementById('structural-table');
  t.innerHTML = `<thead><tr><th>Subset</th><th>min_cluster_size</th><th>Identities below minimum</th><th>Faces in those identities</th><th>Identities with noise</th><th>Overall noise</th></tr></thead><tbody>` +
    DATA.structural.map(i => `<tr><td>n=${i.n}</td><td>${i.min_cluster_size}</td><td>${i.small_identities}/${i.identities} (${fmtPct(i.small_share)})</td><td>${i.small_faces}/${i.n} (${fmtPct(i.small_faces_share)})</td><td>${i.small_with_noise}/${i.small_identities}</td><td>${fmtPct(i.noise_rate)}</td></tr>`).join('') + `</tbody>`;
  const a = DATA.structural[0];
  document.getElementById('structural-callout').textContent = `At n=300, ${a.small_identities}/${a.identities} identities (${fmtPct(a.small_share)}) have only 1 or 2 faces, below min_cluster_size=${a.min_cluster_size}. They cover ${a.small_faces}/${a.n} faces and all of them fail. This is a structural failure for small libraries, families and people with few photos, not just bad luck.`;
}
renderStructural();

// Detection coverage bars
function renderDetection() {
  const d = DATA.detection;
  const cov = [
    ['LFW full frame (300)', 296, 300, ''],
    ['LFW tight center crop (300)', d.lfw_crop.embedded, d.lfw_crop.considered, 'bad'],
    ['LFW crop + 64px padding (diagnostic)', d.lfw_pad.embedded, d.lfw_pad.considered, 'good'],
    ['CFP-FP profiles (production)', d.cfp.embedded, d.cfp.considered, 'bad'],
    ['CFP-FP + 64px padding (diagnostic)', d.cfp_pad.embedded, d.cfp_pad.considered, 'good']
  ];
  const el = document.getElementById('coverage-bars'); el.innerHTML = '';
  cov.forEach(([label, got, total, color]) => {
    const share = total ? got / total : null;
    el.appendChild(barRow(label, share, color, `${label}: ${got}/${total} images embedded (${fmtPct(share)}).`));
  });
  document.getElementById('coverage-callout').textContent = `Production gets ${d.cfp.embedded}/${d.cfp.considered} CFP profile images (${fmtPct(d.cfp.embedded/d.cfp.considered)}) and ${d.lfw_crop.embedded}/${d.lfw_crop.considered} tight LFW crops. With diagnostic padding: ${d.cfp_pad.embedded}/${d.cfp_pad.considered} CFP images, ${d.cfp_pad.pairs_scored}/${d.cfp.requested_pairs} pairs scored, AUC ${Number(d.cfp_pad.auc).toFixed(4)}; tight LFW crops ${d.lfw_pad.embedded}/${d.lfw_pad.considered}, Top-1 ${fmtPct(d.lfw_pad.top1)}, AUC ${Number(d.lfw_pad.auc).toFixed(4)}.`;
  const w = DATA.detection.wider;
  const el2 = document.getElementById('wider-bars'); el2.innerHTML = '';
  w.scenarios.slice().sort((a,b) => a[1]-b[1]).forEach(([name, recall]) => {
    el2.appendChild(barRow(name, recall, recall < 0.4 ? 'bad' : (recall < 0.7 ? 'warn' : 'good'), `${name}: ${fmtPct(recall)} of GT faces matched at production threshold 0.5.`));
  });
  document.getElementById('wider-callout').textContent = `Overall WIDER recall at production threshold 0.5 is ${fmtPct(w.overall_recall)} (${fmtPct(w.precision)} precision). Official AP: easy ${w.quality.easy.ap.toFixed(3)} (${w.quality.easy.ap_prod.toFixed(3)} at threshold), medium ${w.quality.medium.ap.toFixed(3)} (${w.quality.medium.ap_prod.toFixed(3)}), hard ${w.quality.hard.ap.toFixed(3)} (${w.quality.hard.ap_prod.toFixed(3)}).`;
}
renderDetection();

// Batch progression bars
function renderBatches() {
  const el = document.getElementById('batch-bars'); el.innerHTML = '';
  DATA.batches.forEach(b => {
    el.appendChild(barRow(`Batch ${b.batch} · ${b.fresh} fresh faces`, b.cumulative_pairwise_recall, b.batch === DATA.batches.length ? 'bad' : 'warn', `After batch ${b.batch}: same-face pair recall ${fmtPct(b.cumulative_pairwise_recall)}, noise ${fmtPct(b.cumulative_noise_rate)}, PHP clusters ${b.php_clusters}, unclustered fresh ${b.unclustered_fresh}/${b.fresh}.`));
    const nrow = document.createElement('div'); nrow.className = 'bar-row';
    nrow.innerHTML = `<div class="bar-label"><small>↳ cumulative noise after batch ${b.batch}</small></div><div class="bar-track"><div class="bar-fill bad" style="width:${(b.cumulative_noise_rate*100).toFixed(1)}%"></div></div><div class="bar-val">${fmtPct(b.cumulative_noise_rate)}</div>`;
    el.appendChild(nrow);
  });
}
renderBatches();

// Proposed kNN graph grouper
function renderSolution() {
  const g = DATA.large.graph_full;
  document.getElementById('solution-cards').innerHTML = `
    <div class="card good"><div class="num">${g.predicted_clusters_excluding_noise.toLocaleString('en-US')}</div><div class="lbl">Groups for ${g.identities.toLocaleString('en-US')} true identities (${Number(g.clusters_per_identity).toFixed(2)} per identity)</div><div class="tiny">Hybrid tuned: 6,692 groups (4.06 per identity); current PHP HDBSCAN: timeout at 100k.</div></div>
    <div class="card good"><div class="num">${fmtPct(g.identities_one_assigned_group_rate)}</div><div class="lbl">Identities with one assigned group (noise allowed)</div><div class="tiny">Fully intact (no noise): ${fmtPct(g.identities_intact_single_group_rate)}. Split into 2+ groups: ${fmtPct(g.identities_split_into_multiple_groups_rate)}.</div></div>
    <div class="card good"><div class="num">${fmtPct(g.pairwise_precision)}</div><div class="lbl">Pairwise precision</div><div class="tiny">${fmtPct(g.same_identity_pair_recall)} of same-face pairs kept; pairwise F1 ${fmtNum(g.pairwise_f1)}.</div></div>
    <div class="card"><div class="num">${fmtPct(g.noise_rate)}</div><div class="lbl">Faces left ungrouped (noise)</div><div class="tiny">${g.false_merge_clusters} mixed-identity clusters (${Number(g.false_merge_faces).toLocaleString('en-US')} faces) remain. Exact top-10 neighbour search took ~${Number((g.runtime||{}).wall_seconds||0).toFixed(0)} s on CPU.</div></div>`;
  document.getElementById('graph-sweep-table').innerHTML = `<thead><tr><th>Threshold</th><th>Groups</th><th>Pairs kept</th><th>Precision</th><th>F1</th><th>One group</th><th>Fully intact</th><th>Split 2+</th><th>Noise</th><th>Mixed clusters</th></tr></thead><tbody>` +
    DATA.large.graph_sweep.map(r => `<tr${Math.abs((r.parameters||{}).threshold - 0.45) < 1e-9 ? ' style="font-weight:650"' : ''}><td>${Number((r.parameters||{}).threshold).toFixed(2)}</td><td>${r.predicted_clusters_excluding_noise.toLocaleString('en-US')}</td><td>${fmtPct(r.same_identity_pair_recall)}</td><td>${fmtPct(r.pairwise_precision)}</td><td>${fmtNum(r.pairwise_f1)}</td><td>${fmtPct(r.identities_one_assigned_group_rate)}</td><td>${fmtPct(r.identities_intact_single_group_rate)}</td><td>${fmtPct(r.identities_split_into_multiple_groups_rate)}</td><td>${fmtPct(r.noise_rate)}</td><td>${r.false_merge_clusters}</td></tr>`).join('') + `</tbody>`;
  document.getElementById('graph-coremin-table').innerHTML = `<thead><tr><th>core_min_size</th><th>Groups</th><th>Pairs kept</th><th>Precision</th><th>One group</th><th>Split 2+</th><th>Noise</th></tr></thead><tbody>` +
    DATA.large.graph_core_min_sweep.map(r => `<tr${(r.parameters||{}).core_min_size === 5 ? ' style="font-weight:650"' : ''}><td>${(r.parameters||{}).core_min_size}</td><td>${r.predicted_clusters_excluding_noise.toLocaleString('en-US')}</td><td>${fmtPct(r.same_identity_pair_recall)}</td><td>${fmtPct(r.pairwise_precision)}</td><td>${fmtPct(r.identities_one_assigned_group_rate)}</td><td>${fmtPct(r.identities_split_into_multiple_groups_rate)}</td><td>${fmtPct(r.noise_rate)}</td></tr>`).join('') + `</tbody>`;
  document.getElementById('solution-callout').textContent = `Experimental kNN graph grouper, not production code. Threshold, k and core_min_size were tuned on this same 100k benchmark (in-sample). core_min_size=5 suits this 100k set; small libraries with few photos per person need a smaller fixed value such as 2–3 (measured above; with core_min_size=5 the n=300/1,000/2,000 subsets leave most faces ungrouped). About 64% of the 4.70% ungrouped faces have no same-identity face among their top-30 neighbours, so many are likely extreme or label-noisy faces. No detection/alignment, batching or Nextcloud end-to-end test is included.`;
}
renderSolution();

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
document.getElementById('hero-callout').textContent = 'In short: the current grouper detects most faces but does not assign them to groups and times out on 100,000 faces. On the same 2,000 images, the hybrid grouper improves “fully intact” from 1.44% to 82.37% and lowers noise from 87.15% to 0%. On 100,000 faces, the hybrid still splits 79.52% of identities, while the proposed kNN graph grouper puts 80.06% of identities in one assigned group (noise allowed) with 99.01% precision and splits 19.70% (experimental, grouping-only).';
</script>
</body>
</html>
"""


def main() -> int:
    data = {
        "large": large_data(),
        "lfw": fair_data(),
        "incremental": incremental_data(),
        "batches": batch_data(),
        "detection": detection_data(),
        "structural": structural_data(),
    }
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
