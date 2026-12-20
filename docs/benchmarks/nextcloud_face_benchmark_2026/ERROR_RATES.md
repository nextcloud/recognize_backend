<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Error rates: old PHP HDBSCAN vs smart-face-recognition

Status: 2026-12-20 · Benchmark: 1,383 images, 475 anonymized identities.

The old system stored 1,390 detections (1,383 main faces + 7 extra faces on 3
images). The new run uses the same 1,383 images and ground truth with the PyPI
package `smart-face-recognition` 1.5.0 and stores 1,410 detections (1,383 main
faces + 27 extra faces on 20 images). Grouping metrics use the main face per
image (matched to the expected box by IoU); extra detections are counted
separately.

Sources: `data/baseline_old_hdbscan.json` (old single pass),
`data/baseline_old_hdbscan_incremental.json` (old automatic upload) and
`data/baseline_smartface_package.json` (new run). Full tables, charts and
methodology: [`README.md`](README.md).

## Summary: how wrong are the results?

| Question | Old PHP HDBSCAN single pass | Old PHP HDBSCAN automatic upload | New smart-face-recognition |
|---|---:|---:|---:|
| Wrongly merged image pairs (1 − precision) | 0.0 % | 0.0 % | 0.0 % |
| Faces without a group | 82.9 % (1,147/1,383) | 80.3 % (1,111/1,383) | **0.0 % (0/1,383)** |
| Faces correctly assigned | 17.1 % (236/1,383) | 19.7 % (272/1,383) | **100.0 % (1,383/1,383)** |
| Identities completely without a group | 91.4 % (434/475) | 89.5 % (425/475) | **0.0 % (0/475)** |
| Identities fully correctly grouped | 8.6 % (41/475) | 10.5 % (50/475) | **98.1 % (466/475)** |
| Identities split over more than one group | 0.0 % (0/475) | 0.0 % (0/475) | 1.9 % (9/475) |
| Same-identity image pairs lost (1 − recall) | 64.1 % | 60.7 % | **3.3 %** |
| Same-identity image pairs correct (recall) | 35.9 % | 39.3 % | **96.7 %** |
| Pairwise F1 | 52.9 % | 56.4 % | **98.3 %** |
| Mixed groups (more than one identity in a group) | 0 (0 %) | 0 (0 %) | **0 (0 %)** |
| Groups with benchmark main faces | 41 for 475 identities | 50 for 475 identities | **484** for 475 identities |

Important:

- The old system makes 0 % wrong merges (no wrong person in a group). It is
  extremely conservative and leaves most faces and identities ungrouped
  instead.
- The new system also makes 0 % wrong merges (pairwise precision 1.000, zero
  mixed clusters). It groups all main faces and keeps 466 of 475 identities
  intact. The remaining 9 identities (all 4–8-photo identities) are split into
  two or more groups, which costs 53 of 1,620 same-identity pairs (pairwise
  recall 96.7 %).
- The new database has 486 clusters: 484 contain benchmark main faces, and 2
  contain only extra/unlabelled faces detected by the package. The 27 extra
  detections come from 20 images where the package found an additional face
  besides the expected main face; the grouping bridge filters boxes smaller
  than 3 % in width or height, and the evaluator excludes extra detections
  from the labelled identity metrics.

## Error rates by identity size

Old single pass / old automatic upload:

| Identities with ... photos | Identities | Faces | Faces without a group | Identities fully correct | Identities completely without a group |
|---|---:|---:|---:|---:|---:|
| 2 | 200 | 400 | 100.0 % / 100.0 % | 0.0 % / 0.0 % | 100.0 % / 100.0 % |
| 3 | 190 | 570 | 100.0 % / 100.0 % | 0.0 % / 0.0 % | 100.0 % / 100.0 % |
| 4–8 | 85 | 413 | 42.9 % / 34.1 % | 48.2 % / 58.8 % | 51.8 % / 41.2 % |

Old specifics:

- Identities with 2 photos: **200/200 = 100 % without a group** (both runs).
- Identities with 3 photos: **190/190 = 100 % without a group** (both runs).
- Identities with 4–8 photos: single pass **51.8 % without a group**, **48.2 %
  fully correct**; automatic upload **41.2 % without a group**, **58.8 % fully
  correct**.

New smart-face-recognition:

| Identities with ... photos | Identities | Faces | Assigned faces | Ungrouped faces | Fully intact | Split into 2+ groups | All noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 200 | 400 | 400 (100.0 %) | 0 (0.0 %) | 200 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 3 | 190 | 570 | 570 (100.0 %) | 0 (0.0 %) | 190 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 4–8 | 85 | 413 | 413 (100.0 %) | 0 (0.0 %) | 76 (89.4 %) | 9 (10.6 %) | 0 (0.0 %) |
| **Total** | **475** | **1,383** | **1,383 (100.0 %)** | **0 (0.0 %)** | **466 (98.1 %)** | **9 (1.9 %)** | **0 (0.0 %)** |

## Where the numbers come from

- `scripts/evaluate_grouping.py`, `data/ground_truth.csv`, `data/manifest.json`
- `data/baseline_old_hdbscan.json` / `data/snapshot_old_hdbscan.csv` — old
  single-pass state
- `data/baseline_old_hdbscan_incremental.json` /
  `data/snapshot_old_hdbscan_incremental.csv` — old automatic-upload state
- `data/baseline_smartface_package.json` /
  `data/snapshot_smartface_package.csv` /
  `data/baseline_smartface_package_outcomes.csv` — new smart-face-recognition
  run
- `data/baseline_smartface_package_run.json` — task IDs, completion state and
  database/grouping summary from the run watcher
- Faces without a group: `cluster_id` is -1 or NULL; wrongly merged: precision
  below 1; lost pairs: 1 − recall (project convention: ungrouped faces count
  as singletons).
