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


TEMPLATE = r"""<!DOCTYPE html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<!-- SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
<title>Gesichter-Gruppierung: aktuelle Probleme und Verbesserung</title>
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
<span class="badge">Interaktive Daten-Story · Stand Dezember 2026</span>
<h1>Gesichter werden oft falsch gruppiert</h1>
<p>Der aktuelle Recognize-Algorithmus (PHP HDBSCAN) verliert bei 2.000 Gesichtern 87 % der Gesichter in „nicht zugeordnet“. Bei 100.000 Gesichtern läuft ein einzelner Durchlauf in ein Timeout. Die interaktiven Charts zeigen das Problem und den messbaren Verbesserungsweg.</p>
</div></header>
<main class="wrap">

<section id="overview">
<h2>Die Lage in vier Zahlen</h2>
<p class="sub">Datensatz: 100.000 echte CASIA-WebFace-Bilder, 1.650 anonyme Identitäten. Alle Methoden bekommen identische Gesichts-Embeddings. Es geht nur um Gruppierung, nicht um Gesichtserkennung oder Detektion.</p>
<div class="cards">
  <div class="card bad"><div class="num" id="kpi-noise">87,2 %</div><div class="lbl">Gesichter ohne Gruppe (Rauschen) beim aktuellen PHP-HDBSCAN auf n=2.000</div><div class="tiny">1.743 von 2.000 Gesichtern bleiben einzeln.</div></div>
  <div class="card bad"><div class="num" id="kpi-intact">1,44 %</div><div class="lbl">Identitäten bleiben in genau einer Gruppe (13 von 902) beim aktuellen n=2.000</div><div class="tiny">Fast alle anderen haben ungruppierte Gesichter.</div></div>
  <div class="card bad"><div class="num" id="kpi-pairs">30,1 %</div><div class="lbl">Gleiche-Gesicht-Paare werden in dieselbe Gruppe gelegt (aktuell, n=2.000)</div><div class="tiny">69,9 % der Paare derselben Person werden getrennt.</div></div>
  <div class="card bad"><div class="num">Timeout</div><div class="lbl">Aktuelles PHP-HDBSCAN auf allen 100.000 Gesichtern</div><div class="tiny">Abbruch nach ~167 s (Limit 120 s).</div></div>
</div>
<div class="callout" id="hero-callout"></div>
</section>

<section id="compare">
<h2>Gleiche 2.000 Gesichter, verschiedene Gruppierer</h2>
<p class="sub">Wähle eine Kennzahl. Die ersten drei Balken sind exakt dieselben 2.000 Bilder. Die letzten zwei zeigen das Verhalten auf allen 100.000 Bildern.</p>
<div class="pillbar" id="metric-pills"></div>
<div class="bars" id="metric-bars"></div>
<div class="legend">
  <span><i class="dot" style="background:#c93b3b"></i>Aktuell (PHP HDBSCAN)</span>
  <span><i class="dot" style="background:#235b8a"></i>Hybrid aktiv (0,37 / 0,05)</span>
  <span><i class="dot" style="background:#16856b"></i>Hybrid getunt (0,45 / 0,05)</span>
</div>
<p class="callout" id="metric-callout"></p>
</section>

<section id="waffle">
<h2>Was passiert mit 100 Identitäten?</h2>
<p class="sub">Jedes Kästchen steht für ungefähr 1 % der Identitäten. Grün = alle Gesichter in einer Gruppe. Orange = auf mehrere Gruppen verteilt. Rot = enthält ungruppierte Gesichter. Mit den Buttons wechselst du die Methode.</p>
<div class="pillbar" id="waffle-pills"></div>
<div class="waffle-wrap">
  <div class="waffle" id="waffle-grid" aria-label="Waffle-Diagramm der Identitäten"></div>
  <div class="waffle-legend" id="waffle-legend"></div>
</div>
</section>

<section id="scaling">
<h2>Skalierung: Der aktuelle Algorithmus bricht bei 100.000 ab</h2>
<p class="sub">Laufzeit des aktuellen PHP-HDBSCAN (echte PHP-Ausführung) auf wachsenden Teilmengen und der versuchte Lauf auf allen 100.000 Gesichtern. Der Hybrid-Gruppierer braucht auf 100.000 Bildern nur ~8–11 Sekunden.</p>
<div class="bars" id="scale-bars"></div>
<p class="callout">Die 2.000-Gesichter-Teilmenge braucht bereits ~17 Sekunden. Bei 100.000 endet der Versuch nach ~167 Sekunden im Timeout. Auch das ist ein Qualitätsproblem: Die Produktion arbeitet in Batches, und genau das verstärkt die Zersplitterung von Identitäten.</p>
</section>

<section id="lfw">
<h2>Auf kleinen LFW-Stichproben wirkt es besser – aber nicht gut genug</h2>
<p class="sub">LFW, 300 Bilder, 62 Identitäten, identische Bilder für beide Systeme. Wähle eine Kennzahl für den direkten Vergleich.</p>
<div class="pillbar" id="lfw-pills"></div>
<div class="bars" id="lfw-bars"></div>
<div class="callout" id="lfw-callout"></div>
</section>

<section id="problems">
<h2>Was genau ist das Problem?</h2>
<div class="grid2">
  <div>
    <h3>Aktueller Recognize-Algorithmus</h3>
    <div class="step"><div class="n">1</div><div><b>Zu viel Rauschen</b><span>Auf den 2.000-Gesichter-Teilmengen bleiben 87,15 % der Gesichter ungruppiert. Auf den 300 Bildern sind es 100 % (0 von 258 Identitäten behalten eine Gruppe).</span></div></div>
    <div class="step"><div class="n">2</div><div><b>Gleiche Person wird getrennt</b><span>Nur 30,06 % der Paare desselben Gesichts landen in derselben Gruppe. Fast 70 % werden getrennt.</span></div></div>
    <div class="step"><div class="n">3</div><div><b>Kaum eine Identität bleibt ganz</b><span>Nur 13 von 902 Identitäten (1,44 %) bleiben in genau einer Gruppe; 889 von 902 enthalten ungruppierte Gesichter.</span></div></div>
    <div class="step"><div class="n">4</div><div><b>Keine Skalierung auf 100.000</b><span>Ein einzelner Durchlauf des echten PHP-HDBSCAN braucht bei 100.000 Gesichtern über 120 Sekunden und bricht ab. Schon 2.000 Gesichter brauchen ~17 Sekunden.</span></div></div>
  </div>
  <div>
    <h3>Wie man es deutlich verbessern kann</h3>
    <div class="step"><div class="n">1</div><div><b>Hybrid-Gruppierer statt PHP-HDBSCAN</b><span>Auf denselben 2.000 Bildern steigt „gleiche Gesichter zusammen“ von 30,06 % auf 89,65 %, Rauschen fällt von 87,15 % auf 0 %, und 89,02 % der Identitäten bleiben intakt (statt 1,44 %).</span></div></div>
    <div class="step"><div class="n">2</div><div><b>Schwelle kalibrieren</b><span>Der aktive Hybrid-Schwellwert 0,37 erzeugt auf 100.000 Bildern viele Fehlzusammenführungen (Precision 76,58 %). Mit 0,45 steigt die Precision auf 99,29 %, F1 auf 0,9463 – bei weiterhin 90,39 % zusammengehaltenen Gleiche-Gesicht-Paaren.</span></div></div>
    <div class="step"><div class="n">3</div><div><b>Restliche Splits weiter verkleinern</b><span>Auch mit 0,45 bleiben auf 100.000 Bildern 79,52 % der Identitäten auf mehrere Gruppen verteilt. Der nächste Schritt ist eine bessere Zusammenführung von Teilgruppen, ohne Identitäten zu vermischen.</span></div></div>
    <div class="step"><div class="n">4</div><div><b>Kennzahlen dauerhaft messen</b><span>Die Evaluation zählt jetzt genau das, was zählt: Gleiche-Gesicht-Paare zusammen, Identitäten intakt, Splits und ungruppierte Gesichter – anonymisiert und reproduzierbar.</span></div></div>
  </div>
</div>
</section>

<section id="table">
<h2>Alle Kernzahlen im Überblick</h2>
<table class="table">
<thead><tr><th>Methode</th><th>Gleiche-Gesicht-Paare zusammen</th><th>Identitäten intakt</th><th>Auf 2+ Gruppen verteilt</th><th>Ungruppiert</th><th>Precision</th><th>F1</th></tr></thead>
<tbody id="summary-table"></tbody>
</table>
<p class="note">Ehrlicher Hinweis: Der 100k-Benchmark nutzt bereits ausgerichtete 112×112-Gesichter; Detektion und Ausrichtung sind ausgeklammert. Die CASIA-WebFace-Labels sind gesammelte Web-Labels und können Fehler enthalten. Die Zahlen sind deshalb keine Garantie für Produktionsgenauigkeit, zeigen aber deutlich den relativen Unterschied zwischen den Gruppierern. Alle Identitäten sind anonymisiert (`subject_XXXX`).</p>
</section>

<footer>Quellen: <code>evaluation/results/large_face_grouping_100k/REPORT.md</code>, <code>evaluation/results/lfw_fair_comparison_redo2026/REPORT.md</code>. Interaktiv und ohne externe Abhängigkeiten erzeugt mit <code>scripts/build_grouping_story.py</code>.</footer>
</main>
<div class="tip" id="tip"></div>
<script>
const DATA = __DATA__;

const fmtPct = v => (v === null || v === undefined) ? 'n/a' : (v * 100).toFixed(1).replace('.', ',') + ' %';
const fmtNum = v => (v === null || v === undefined) ? 'n/a' : Number(v).toFixed(4).replace('.', ',');
const labels = {
  current: 'Aktuell: PHP HDBSCAN',
  activeSame: 'Hybrid aktiv (gleiche n=2.000)',
  tunedSame: 'Hybrid getunt (gleiche n=2.000)',
  activeFull: 'Hybrid aktiv (100.000)',
  tunedFull: 'Hybrid getunt (100.000)'
};
const tips = {
  current: 'Aktueller Recognize-Produktionsalgorithmus (PHP HDBSCAN, min_cluster_separation=0,7, max_edge_length=1,0) auf einer zufälligen, festen Teilmenge von 2.000 Gesichtern.',
  activeSame: 'SchBenedikt/face-Hybrid-Gruppierer mit den aktuellen lokalen Einstellungen 0,37 / 0,05 auf exakt denselben 2.000 Gesichtern.',
  tunedSame: 'Hybrid-Gruppierer mit getunter Schwelle 0,45 / 0,05 auf exakt denselben 2.000 Gesichtern.',
  activeFull: 'Hybrid aktiv 0,37 / 0,05 auf allen 100.000 Gesichtern. Wenig Rauschen, aber Fehlzusammenführungen (Precision 76,58 %).',
  tunedFull: 'Hybrid getunt 0,45 / 0,05 auf allen 100.000 Gesichtern. Deutlich weniger Fehlzusammenführungen (Precision 99,29 %).'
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
  recall: {label:'Gleiche-Gesicht-Paare zusammen', key:'same_identity_pair_recall', better:'higher', desc:'Anteil aller Paare aus zwei Bildern derselben Person, die in derselben Gruppe landen.'},
  intact: {label:'Identitäten in genau einer Gruppe', key:'identities_intact_single_group_rate', better:'higher', desc:'Anteil der Personen, deren alle Gesichter in genau einer Gruppe sind.'},
  noise: {label:'Gesichter ungruppiert (Rauschen)', key:'noise_rate', better:'lower', desc:'Anteil der Gesichter, die der Algorithmus keiner Gruppe zuordnet.'},
  precision: {label:'Pairwise Precision', key:'pairwise_precision', better:'higher', desc:'Anteil der zusammengelegten Paare, die wirklich dieselbe Person sind.'},
  f1: {label:'Pairwise F1', key:'pairwise_f1', better:'higher', desc:'Kombination aus Precision und Recall für die Gruppierung.'},
  split: {label:'Identitäten auf 2+ Gruppen verteilt', key:'identities_split_into_multiple_groups_rate', better:'lower', desc:'Anteil der Personen, die auf mehrere Gruppen aufgeteilt werden.'}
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
  const diff = (curV === null || bestV === null) ? 'n/a' : ((bestV - curV) * 100).toFixed(1).replace('.', ',') + ' Prozentpunkte';
  const verb = m.better === 'higher' ? 'höher ist besser' : 'niedriger ist besser';
  document.getElementById('metric-callout').textContent = `${m.label}: ${verb}. Differenz zwischen aktuell (n=2.000) und Hybrid getunt auf denselben 2.000 Bildern: ${diff}. Auf allen 100.000 Bildern bleibt der aktuelle Algorithmus im Timeout.`;
}

buildPills(document.getElementById('metric-pills'),
  Object.entries(metrics).map(([k,v]) => [k, v.label]),
  activeMetric,
  key => { activeMetric = key; renderMetric(); });
renderMetric();

// Waffle: each square = ~1% identities for n=2000 (902 identities)
const waffleSets = {
  current: {title:'Aktuell: PHP HDBSCAN (n=2.000)', row: cur},
  activeSame: {title:'Hybrid aktiv 0,37 (gleiche n=2.000)', row: cur.hybrid_active_same_subset},
  tunedSame: {title:'Hybrid getunt 0,45 (gleiche n=2.000)', row: cur.hybrid_tuned_same_subset}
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
    d.title = kind === 'intact' ? 'Identität bleibt in einer Gruppe' : kind === 'split' ? 'Identität ist auf mehrere Gruppen verteilt' : kind === 'ungrouped' ? 'Enthält ungruppierte Gesichter' : 'Teilweise ungruppiert';
    grid.appendChild(d);
  });
  document.getElementById('waffle-legend').innerHTML = `
    <div class="big-number">${fmtPct(intact/total)}</div>
    <p><b>${intact} von ${total}</b> Identitäten bleiben in genau einer Gruppe.</p>
    <p><span class="dot" style="background:#16856b"></span> Intakt: ${intact}</p>
    <p><span class="dot" style="background:#e08a1e"></span> Auf 2+ Gruppen verteilt: ${split}</p>
    <p><span class="dot" style="background:#d84343"></span> Enthält ungruppierte Gesichter: ${ungrouped} (davon alle Gesichter ungruppiert: ${allUngrouped})</p>
    <p style="color:#5a6b7f;font-size:.8rem">Jedes Kästchen entspricht etwa 1 % der ${total} Identitäten.</p>`;
}
buildPills(document.getElementById('waffle-pills'),
  Object.entries(waffleSets).map(([k,v]) => [k, v.title]),
  activeWaffle,
  key => { activeWaffle = key; renderWaffle(); });
renderWaffle();

// Scaling bars: use CSS width relative to 180s cap
function renderScaling() {
  const el = document.getElementById('scale-bars');
  el.innerHTML = '';
  const maxSec = 180;
  DATA.large.current_subsets.forEach(r => {
    const sec = r.runtime && r.runtime.wall_seconds ? r.runtime.wall_seconds : 0;
    const row = document.createElement('div'); row.className = 'bar-row';
    row.innerHTML = `<div class="bar-label">Aktuell · n=${r.points.toLocaleString('de-DE')}</div><div class="bar-track"><div class="bar-fill bad"></div></div><div class="bar-val">${sec.toFixed(1).replace('.', ',')} s</div>`;
    const fill = row.querySelector('.bar-fill');
    requestAnimationFrame(() => fill.style.width = Math.min(100, sec / maxSec * 100) + '%');
    row.addEventListener('mousemove', e => showTip(e, `PHP HDBSCAN auf ${r.points.toLocaleString('de-DE')} Gesichtern: ${sec.toFixed(2)} s, ${fmtPct(r.same_identity_pair_recall)} Gleiche-Gesicht-Paare zusammen, ${fmtPct(r.noise_rate)} ungruppiert.`));
    row.addEventListener('mouseleave', hideTip);
    el.appendChild(row);
  });
  const timeoutRow = document.createElement('div'); timeoutRow.className = 'bar-row';
  timeoutRow.innerHTML = `<div class="bar-label">Aktuell · n=100.000 <small>Timeout (Limit 120 s)</small></div><div class="bar-track"><div class="bar-fill bad"></div></div><div class="bar-val">~167 s</div>`;
  const tf = timeoutRow.querySelector('.bar-fill');
  requestAnimationFrame(() => tf.style.width = '100%');
  timeoutRow.addEventListener('mousemove', e => showTip(e, 'Der aktuelle PHP-HDBSCAN bricht bei 100.000 Gesichtern nach ~167 s mit Timeout ab (Limit 120 s).'));
  timeoutRow.addEventListener('mouseleave', hideTip);
  el.appendChild(timeoutRow);
  const hybridRow = document.createElement('div'); hybridRow.className = 'bar-row';
  const hSec = (DATA.large.hybrid_tuned_full.runtime && DATA.large.hybrid_tuned_full.runtime.wall_seconds) || 0;
  hybridRow.innerHTML = `<div class="bar-label">Hybrid getunt · n=100.000</div><div class="bar-track"><div class="bar-fill good"></div></div><div class="bar-val">${hSec.toFixed(1).replace('.', ',')} s</div>`;
  const hf = hybridRow.querySelector('.bar-fill');
  requestAnimationFrame(() => hf.style.width = Math.min(100, hSec / maxSec * 100) + '%');
  hybridRow.addEventListener('mousemove', e => showTip(e, `Hybrid-Gruppierer auf allen 100.000 Gesichtern: ${hSec.toFixed(1)} s, ${fmtPct(DATA.large.hybrid_tuned_full.same_identity_pair_recall)} Gleiche-Gesicht-Paare zusammen, Precision ${fmtPct(DATA.large.hybrid_tuned_full.pairwise_precision)}.`));
  hybridRow.addEventListener('mouseleave', hideTip);
  el.appendChild(hybridRow);
}
renderScaling();

// LFW fair comparison
const lfwVariant = DATA.lfw.variants.find(v => v.key === 'lfw_full');
const lfwMap = {
  current: lfwVariant.rows.find(r => r.name.includes('recognize_backend current (PHP')),
  hybridOnly: lfwVariant.rows.find(r => r.name.includes('recognize_backend embeddings + SchBenedikt')),
  fullNew: lfwVariant.rows.find(r => r.name.includes('SchBenedikt/face current (hybrid'))
};
const lfwMetrics = {
  f1: {label:'Pairwise F1', key:'pairwise_f1'},
  recall: {label:'Gleiche-Gesicht-Paare zusammen', key:'pairwise_recall'},
  noise: {label:'Ungruppiertes Rauschen', key:'noise_rate'}
};
let activeLfw = 'f1';
function renderLfw() {
  const m = lfwMetrics[activeLfw];
  const el = document.getElementById('lfw-bars'); el.innerHTML = '';
  [['current', lfwMap.current, 'Aktuell: Recognize + PHP HDBSCAN', 'bad'],
   ['hybridOnly', lfwMap.hybridOnly, 'Hybrid-Gruppierer auf Recognize-Embeddings', 'good'],
   ['fullNew', lfwMap.fullNew, 'SchBenedikt/face aktuell (Hybrid)', 'good']].forEach(([k,r,label,color]) => {
    const v = r ? r[m.key] : null;
    el.appendChild(barRow(label, v, color, `${label}: ${fmtPct(v)}`));
  });
  const curRow = lfwMap.current;
  const hyRow = lfwMap.hybridOnly;
  document.getElementById('lfw-callout').textContent = `LFW 300 Bilder: Aktuell ${curRow.intact}/${curRow.identities} Identitäten intakt, ${fmtPct(curRow.noise_rate)} Rauschen, F1 ${fmtNum(curRow.pairwise_f1)}. Mit Hybrid auf denselben Recognize-Embeddings: ${hyRow.intact}/${hyRow.identities} intakt, ${fmtPct(hyRow.noise_rate)} Rauschen, F1 ${fmtNum(hyRow.pairwise_f1)}.`;
}
buildPills(document.getElementById('lfw-pills'),
  Object.entries(lfwMetrics).map(([k,v]) => [k,v.label]), activeLfw,
  key => { activeLfw = key; renderLfw(); });
renderLfw();

// Summary table
const summaryRows = [
  ['Aktuell · PHP HDBSCAN · n=300', cur, true],
  ['Aktuell · PHP HDBSCAN · n=1.000', DATA.large.current_subsets.find(r=>r.points===1000)],
  ['Aktuell · PHP HDBSCAN · n=2.000', cur],
  ['Hybrid aktiv · 0,37 · n=2.000', cur.hybrid_active_same_subset],
  ['Hybrid getunt · 0,45 · n=2.000', cur.hybrid_tuned_same_subset],
  ['Hybrid aktiv · 0,37 · n=100.000', DATA.large.hybrid_active_full],
  ['Hybrid getunt · 0,45 · n=100.000', DATA.large.hybrid_tuned_full]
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
document.getElementById('hero-callout').textContent = 'Kurz gesagt: Der aktuelle Gruppierer erkennt die meisten Gesichter, ordnet sie aber nicht zu. Auf denselben 2.000 Bildern verbessert der Hybrid-Gruppierer „in einer Gruppe“ von 1,44 % auf 89,02 % und senkt Rauschen von 87,15 % auf 0 %.';
</script>
</body>
</html>
"""


def main() -> int:
    data = {"large": large_data(), "lfw": fair_data()}
    html = TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html)
    print(f"wrote {OUT} ({len(html):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
