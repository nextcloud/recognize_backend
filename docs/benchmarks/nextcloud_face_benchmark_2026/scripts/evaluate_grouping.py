#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Evaluate Nextcloud Recognize face grouping against this benchmark's ground truth.

Usage:
  python3 evaluate_grouping.py snapshot.csv [--manifest manifest.json]
      [--json-out result.json] [--outcomes-csv outcomes.csv]

snapshot.csv has one row per stored face detection:
  file,cluster_id,detection_id,x,y,width,height
cluster_id > 0 = assigned group; NULL/empty/0/-1 = ungrouped/noise.
Create it with export_snapshot.sh.

Conventions match the repository evaluation suite (evaluation/metrics/clustering.py):
- primary pairwise metrics treat ungrouped detections as singletons
  (noise lowers recall, never precision),
- clustered_pairwise_* metrics use assigned detections only.
If a file has several detections, the detection with the largest IoU against the
expected main-face box is labelled; extra detections are counted separately and
excluded from the labelled grouping metrics.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "data"
DEFAULT_MANIFEST = BENCH / "manifest.json"


def comb2(n: int) -> int:
    return n * (n - 1) // 2


def bbox_iou(a, b):
    ax1, ay1, aw, ah = a
    bx1, by1, bw, bh = b
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx2, by2 = bx1 + bw, by1 + bh
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def identity_bucket(n_images: int) -> str:
    """Map identity size to the report buckets (1, 2, 3, 4-8, 9-15, 16+)."""
    if n_images <= 3:
        return str(n_images)
    if n_images <= 8:
        return "4-8"
    if n_images <= 15:
        return "9-15"
    return "16+"


def load_ground_truth(manifest_path=None):
    path = Path(manifest_path) if manifest_path else DEFAULT_MANIFEST
    manifest = json.loads(path.read_text())
    gt = {f["file"]: f for f in manifest["files"]}
    return manifest, gt


def load_snapshot(path: Path):
    rows = []
    with path.open(newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("file") or "").rsplit("/", 1)[-1]
            cid_raw = (row.get("cluster_id") or "").strip()
            try:
                cid = int(cid_raw) if cid_raw not in ("", "NULL", "null") else -1
            except ValueError:
                cid = -1
            def fnum(key):
                try:
                    return float(row.get(key) or 0.0)
                except ValueError:
                    return 0.0
            rows.append({
                "file": name,
                "cluster_id": cid,
                "detection_id": row.get("detection_id"),
                "bbox": (fnum("x"), fnum("y"), fnum("width"), fnum("height")),
            })
    return rows


def pairwise_block(detections, include_noise: bool):
    """detections: list of (subject, cluster_id)."""
    items = [(s, c) for s, c in detections if include_noise or c > 0]
    true_counts = collections.Counter(s for s, _ in items)
    clustered = [(s, c) for s, c in items if c > 0]
    pred_counts = collections.Counter(c for _, c in clustered)
    joint_counts = collections.Counter((s, c) for s, c in clustered)
    tp = sum(comb2(v) for v in joint_counts.values())
    true_pairs = sum(comb2(v) for v in true_counts.values())
    pred_pairs = sum(comb2(v) for v in pred_counts.values())
    fp = pred_pairs - tp
    fn = true_pairs - tp
    precision = tp / pred_pairs if pred_pairs else None
    recall = tp / true_pairs if true_pairs else None
    if precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {
        "tp_pairs": tp, "fp_pairs": fp, "fn_pairs": fn,
        "true_same_identity_pairs": true_pairs,
        "predicted_same_identity_pairs": pred_pairs,
        "pairwise_precision": round(precision, 6) if precision is not None else None,
        "pairwise_recall": round(recall, 6) if recall is not None else None,
        "pairwise_f1": round(f1, 6) if f1 is not None else None,
    }


def evaluate(snapshot_rows, manifest, gt):
    by_file = collections.defaultdict(list)
    unknown_files = set()
    for r in snapshot_rows:
        if r["file"] in gt:
            by_file[r["file"]].append(r)
        else:
            unknown_files.add(r["file"])

    multi_files = 0
    extra_unlabeled = []
    detections = []  # (subject, file, cluster_id, detection_id)
    for fname, g in gt.items():
        drs = by_file.get(fname, [])
        if not drs:
            continue
        if len(drs) == 1:
            chosen = drs[0]
        else:
            multi_files += 1
            expected = (g["expected_face_x"], g["expected_face_y"],
                        g["expected_face_width"], g["expected_face_height"])
            scored = sorted(drs, key=lambda r: bbox_iou(r["bbox"], expected), reverse=True)
            chosen = scored[0]
            for extra in scored[1:]:
                extra_unlabeled.append({"file": fname, "cluster_id": extra["cluster_id"],
                                        "detection_id": extra["detection_id"]})
        detections.append((g["subject"], fname, chosen["cluster_id"], chosen["detection_id"]))

    total = len(detections)
    assigned = [d for d in detections if d[2] > 0]
    ungrouped = total - len(assigned)
    clusters = collections.defaultdict(list)
    for subject, fname, cid, did in assigned:
        clusters[cid].append(subject)

    standard = pairwise_block([(s, c) for s, _, c, _ in detections], include_noise=True)
    clustered = pairwise_block([(s, c) for s, _, c, _ in detections], include_noise=False)

    subjects_in_gt = sorted({g["subject"] for g in gt.values()})
    det_by_subject = collections.defaultdict(list)
    for subject, fname, cid, did in detections:
        det_by_subject[subject].append(cid)

    outcomes = []
    counts = collections.Counter()
    bucket_stats = collections.defaultdict(lambda: collections.Counter())
    bucket_faces = collections.Counter()
    for subject in subjects_in_gt:
        n_images = sum(1 for g in gt.values() if g["subject"] == subject)
        cids = det_by_subject.get(subject, [])
        assigned_cids = [c for c in cids if c > 0]
        noise = len(cids) - len(assigned_cids)
        if not cids:
            outcome = "no_detection"
        elif not assigned_cids:
            outcome = "all_noise"
        elif len(set(assigned_cids)) == 1:
            outcome = "fully_intact" if noise == 0 else "one_group_with_noise"
        else:
            outcome = "split"
        counts[outcome] += 1
        bucket = identity_bucket(n_images)
        bucket_stats[bucket][outcome] += 1
        bucket_stats[bucket]["identities"] += 1
        bucket_faces[bucket] += n_images
        bucket_stats[bucket]["detections"] += len(cids)
        bucket_stats[bucket]["assigned"] += len(assigned_cids)
        bucket_stats[bucket]["noise"] += noise
        outcomes.append({
            "subject": subject, "images": n_images, "detections": len(cids),
            "assigned": len(assigned_cids), "clusters": len(set(assigned_cids)),
            "noise": noise, "outcome": outcome,
        })

    fully_intact = counts["fully_intact"]
    one_group_with_noise = counts["one_group_with_noise"]
    one_assigned_group = fully_intact + one_group_with_noise
    split = counts["split"]
    all_noise = counts["all_noise"]
    no_detection = counts["no_detection"]
    identities_detected = sum(1 for s in subjects_in_gt if det_by_subject.get(s))
    denom = identities_detected

    mixed_clusters = []
    for cid, subjects in clusters.items():
        cnt = collections.Counter(subjects)
        if len(cnt) > 1:
            majority, majority_count = cnt.most_common(1)[0]
            mixed_clusters.append({
                "cluster_id": cid, "faces": len(subjects), "identities": len(cnt),
                "majority_subject": majority, "majority_count": majority_count,
                "majority_share": round(majority_count / len(subjects), 4),
            })
    mixed_clusters.sort(key=lambda x: (-x["faces"], x["cluster_id"]))
    mixed_face_count = sum(x["faces"] for x in mixed_clusters)

    def rate(value, base):
        return round(value / base, 6) if base else None

    by_bucket = {}
    for bucket in ("1", "2", "3", "4-8", "9-15", "16+"):
        if bucket not in bucket_stats or not bucket_stats[bucket]["identities"]:
            continue
        bs = bucket_stats[bucket]
        ident = bs["identities"]
        intact = bs["fully_intact"]
        onegrp = bs["fully_intact"] + bs["one_group_with_noise"]
        by_bucket[bucket] = {
            "identities": ident, "faces": bucket_faces[bucket],
            "fully_intact": intact, "fully_intact_rate": rate(intact, ident),
            "one_assigned_group_noise_allowed": onegrp, "one_assigned_group_rate": rate(onegrp, ident),
            "split": bs["split"], "all_noise": bs["all_noise"], "no_detection": bs["no_detection"],
            "detections": bs["detections"], "assigned": bs["assigned"], "ungrouped": bs["noise"],
            "ungrouped_rate": rate(bs["noise"], bs["detections"]),
        }

    report = {
        "benchmark": manifest["benchmark"],
        "source_images": len(manifest["files"]),
        "source_identities": manifest["selection"]["identity_count"],
        "detections_total": len(snapshot_rows),
        "labelled_detections": total,
        "extra_unlabelled_detections": len(extra_unlabeled),
        "images_with_detections": len(by_file),
        "images_without_detection": len(gt) - len(by_file),
        "unexpected_files": sorted(unknown_files)[:20],
        "files_with_multiple_detections": multi_files,
        "assigned_detections": len(assigned),
        "ungrouped_detections": ungrouped,
        "ungrouped_rate": rate(ungrouped, total),
        "clusters_created": len(clusters),
        "identities_detected": identities_detected,
        "identities_fully_intact": fully_intact,
        "identities_fully_intact_rate": rate(fully_intact, denom),
        "identities_one_assigned_group_noise_allowed": one_assigned_group,
        "identities_one_assigned_group_rate": rate(one_assigned_group, denom),
        "identities_one_group_with_noise": one_group_with_noise,
        "identities_split": split,
        "identities_split_rate": rate(split, denom),
        "identities_all_noise": all_noise,
        "identities_all_noise_rate": rate(all_noise, denom),
        "identities_no_detection": no_detection,
        "pairwise_noise_as_singletons": standard,
        "pairwise_assigned_only": clustered,
        "pairwise_precision": standard["pairwise_precision"],
        "pairwise_recall": standard["pairwise_recall"],
        "pairwise_f1": standard["pairwise_f1"],
        "clustered_pairwise_precision": clustered["pairwise_precision"],
        "clustered_pairwise_recall": clustered["pairwise_recall"],
        "clustered_pairwise_f1": clustered["pairwise_f1"],
        "by_identity_size": by_bucket,
        "mixed_clusters": len(mixed_clusters),
        "mixed_cluster_faces": mixed_face_count,
        "mixed_cluster_fraction_of_assigned_faces": rate(mixed_face_count, len(assigned)),
        "mixed_clusters_detail": mixed_clusters[:30],
        "cluster_size_distribution": {str(k): v for k, v in sorted(collections.Counter(len(v) for v in clusters.values()).items())},
    }
    return report, outcomes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("snapshot_csv", type=Path)
    ap.add_argument("--manifest", type=Path, help="alternative manifest.json (default: benchmark data/manifest.json)")
    ap.add_argument("--json-out", type=Path)
    ap.add_argument("--outcomes-csv", type=Path)
    args = ap.parse_args()
    manifest, gt = load_ground_truth(args.manifest)
    rows = load_snapshot(args.snapshot_csv)
    report, outcomes = evaluate(rows, manifest, gt)
    text = json.dumps(report, indent=1)
    print(text)
    if args.json_out:
        args.json_out.write_text(text + "\n")
    if args.outcomes_csv:
        with args.outcomes_csv.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(outcomes[0].keys()))
            w.writeheader()
            w.writerows(outcomes)


if __name__ == "__main__":
    main()
