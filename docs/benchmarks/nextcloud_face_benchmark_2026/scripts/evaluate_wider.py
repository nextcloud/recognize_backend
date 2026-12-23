#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""
Evaluate WIDER multi-face detection snapshot against normalized annotations.
Requires --manifest (wider_manifest.json with boxes per file) and snapshot CSV.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ax2, ay2 = ax + aw, ay + ah
    bx2, by2 = bx + bw, by + bh
    ix1, iy1 = max(ax, bx), max(ay, by)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_boxes(gt_boxes, det_boxes, threshold=0.5):
    pairs = []
    for gi, g in enumerate(gt_boxes):
        for di, d in enumerate(det_boxes):
            v = iou(g, d)
            if v >= threshold:
                pairs.append((v, gi, di))
    pairs.sort(reverse=True)
    used_g, used_d = set(), set()
    matches = []
    for v, gi, di in pairs:
        if gi in used_g or di in used_d:
            continue
        used_g.add(gi)
        used_d.add(di)
        matches.append((gi, di, v))
    return matches, used_g, used_d


def load_snapshot(path: Path):
    by_file = collections.defaultdict(list)
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("file") or "").rsplit("/", 1)[-1]
            cid = (row.get("cluster_id") or "").strip()
            try:
                cid = int(cid) if cid not in ("", "NULL", "null") else -1
            except ValueError:
                cid = -1
            by_file[name].append({
                "detection_id": row.get("detection_id"),
                "cluster_id": cid,
                "bbox": (
                    float(row.get("x") or 0), float(row.get("y") or 0),
                    float(row.get("width") or 0), float(row.get("height") or 0),
                ),
            })
    return by_file


def evaluate(snapshot_rows, manifest, threshold=0.5):
    gt = {f["file"]: f for f in manifest["files"]}
    totals = {
        "images": len(gt),
        "gt_faces": 0,
        "gt_faces_eligible": 0,
        "detections": 0,
        "tp": 0, "fp": 0, "fn": 0,
        "tp_eligible": 0, "fn_eligible": 0,
        "images_without_detection": 0,
        "images_with_detection": 0,
        "detections_on_unknown_files": 0,
    }
    per_image = []
    for fname, item in sorted(gt.items()):
        dets = snapshot_rows.get(fname, [])
        totals["detections"] += len(dets)
        if dets:
            totals["images_with_detection"] += 1
        else:
            totals["images_without_detection"] += 1
        gboxes = [(b["x"], b["y"], b["width"], b["height"]) for b in item["boxes"]]
        dboxes = [d["bbox"] for d in dets]
        matches, used_g, used_d = match_boxes(gboxes, dboxes, threshold)
        tp = len(matches)
        fp = len(dboxes) - len(used_d)
        fn = len(gboxes) - len(used_g)
        eligible = [
            i for i, (x, y, w, h) in enumerate(gboxes)
            if w >= 0.03 and h >= 0.03
        ]
        tp_e = sum(1 for gi, di, v in matches if gi in set(eligible))
        fn_e = len(eligible) - tp_e
        totals["gt_faces"] += len(gboxes)
        totals["gt_faces_eligible"] += len(eligible)
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["tp_eligible"] += tp_e
        totals["fn_eligible"] += fn_e
        per_image.append({
            "file": fname, "gt_faces": len(gboxes),
            "gt_faces_eligible": len(eligible),
            "detections": len(dboxes), "tp": tp, "fp": fp, "fn": fn,
            "tp_eligible": tp_e, "fn_eligible": fn_e,
            "detection_scores_available": False,
            "detections_assigned": sum(1 for d in dets if d["cluster_id"] > 0),
        })
    for fname, rows in snapshot_rows.items():
        if fname not in gt:
            totals["detections_on_unknown_files"] += len(rows)

    def prf(tp, fp, fn):
        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = None
        if precision is not None and recall is not None:
            f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)
        return {
            "precision": round(precision, 6) if precision is not None else None,
            "recall": round(recall, 6) if recall is not None else None,
            "f1": round(f1, 6) if f1 is not None else None,
        }

    eligible_fp = totals["fp"]  # detections are not split by eligible/not; report separately
    report = {
        "benchmark": manifest["benchmark"],
        "images": totals["images"],
        "gt_faces": totals["gt_faces"],
        "gt_faces_eligible_min_3pct": totals["gt_faces_eligible"],
        "detections": totals["detections"],
        "matched_tp_all_gt": totals["tp"],
        "unmatched_detections_fp": totals["fp"],
        "unmatched_gt_fn_all_gt": totals["fn"],
        "precision_all_gt": prf(totals["tp"], totals["fp"], totals["fn"]),
        "matched_tp_eligible_gt": totals["tp_eligible"],
        "unmatched_gt_fn_eligible_gt": totals["fn_eligible"],
        "recall_eligible_gt": round(totals["tp_eligible"] / totals["gt_faces_eligible"], 6)
        if totals["gt_faces_eligible"] else None,
        "images_with_detection": totals["images_with_detection"],
        "images_without_detection": totals["images_without_detection"],
        "detections_on_unknown_files": totals["detections_on_unknown_files"],
        "detections_assigned_to_clusters": sum(x["detections_assigned"] for x in per_image),
        "per_image": per_image,
    }
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot_csv", type=Path)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--json-out", type=Path)
    args = ap.parse_args()
    manifest = json.loads(args.manifest.read_text())
    rows = load_snapshot(args.snapshot_csv)
    report = evaluate(rows, manifest)
    text = json.dumps(report, indent=1)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n")


if __name__ == "__main__":
    main()
