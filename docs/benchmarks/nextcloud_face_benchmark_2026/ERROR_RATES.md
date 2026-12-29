<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Error rates: old PHP HDBSCAN vs smart-face-recognition

## Package 1.8.0 re-run (SCRFD + core/minFaces kNN + bounded refinement) — 2026-12-22

Offline re-run of the production filter with `smart-face-recognition` 1.8.0
(SCRFD primary, `min_confidence=0.60` as the historical 1.8.0 setting;
package 1.9.0 now uses 0.65 with a five-point geometry guard, see the
production note in [`README.md`](README.md); tiling/secondary off; grouping core
threshold 0.45, weak-edge threshold 0.36, `core_min_size=3`, margin 0.05,
bounded singleton-to-core attachment refinement `attach_tolerance=0.015` with
an ambiguity guard) on the 1,383-image original benchmark and the 1,726-image
extension grouping benchmark. Detection outputs and timings are the cached
1.7.0 SCRFD results; grouping, evaluation and the incremental holdout were
re-run with package 1.8.0. Artifacts: `data/improvements/`; full detail:
[`README.md`](README.md).

| Error question | Original 1.5.1 | Original 1.8.0 | Extension 1.5.1 | Extension 1.8.0 |
|---|---:|---:|---:|---:|
| Wrongly merged pairs (1 − pairwise precision) | 0.000 % | **0.000 %** | 1.512 % | **0.521 %** |
| Mixed clusters (faces) | 0 (0) | **0 (0)** | 4 (21) | **4 (22)** |
| Faces without a group (ungrouped or undetected) | 3 / 1,383 (0.22 %) | **1 / 1,383 (0.07 %)** (0 ungrouped, 1 undetected) | 278 undetected + 82 ungrouped of 1,726 images | **11 undetected + 43 ungrouped of 1,715 detected main faces** |
| Faces correctly assigned | 1,380 / 1,383 (99.78 %) | **1,382 / 1,383 (99.93 %)** | 1,366 / 1,448 detected (94.3 %) | **1,672 / 1,715 detected (97.5 %)** |
| Identities fully correctly grouped | 465 / 475 (97.9 %) | **475 / 475 (100.0 %)** | 640 / 708 detected (90.4 %) | **684 / 712 detected (96.1 %)** |
| Identities all noise | 1 / 475 (0.2 %) | **0 / 475 (0.0 %)** | 29 / 708 detected (4.1 %) | **11 / 712 detected (1.5 %)** |
| Identities split over more than one group | 9 / 475 (1.9 %) | **0 / 475 (0.0 %)** | 19 / 708 detected (2.7 %) | **0 / 712 detected (0.0 %)** |
| Same-identity pairs lost (1 − recall) | 3.28 % | **0.00 %** | 14.40 % | **3.18 %** |
| Pairwise F1 | 98.33 % | **100.00 %** | 91.59 % | **98.13 %** |
| Extra unlabelled detections | 23 offline / 25 live | **5** | 69 | **4** |
| Images with any detection | 1,381 / 1,383 | **1,382 / 1,383** | 1,448 / 1,726 (83.9 %) | **1,715 / 1,726 (99.4 %)** |

Important:

- Original benchmark: SCRFD + Immich-inspired core/minFaces kNN assigns all
  1,382 detected main faces correctly across all 475 identities (0 splits, 0
  ungrouped, 0 mixed clusters, pairwise F1 1.000). One face (`face_0806`, score
  0.5967 at min 0.50) remains undetected at the 1.8.0 production floor 0.60; it
  belongs to an identity with other detected images, so every identity is still
  fully intact. At 0.50 the face is recovered but 3 extra boxes appear, so the
  1.8.0 floor stayed 0.60. Package 1.9.0 now requires 0.65 and adds the
  geometry guard; 1,381 of 1,383 main faces remain above that floor.
- Extension: the remaining 0.5% strict precision loss comes from 4
  cross-dataset mixed clusters (22 faces) between CASIA and
  CelebA-remaining/LFW; all 6 combined original+extension mixed clusters (55
  faces) are cross-dataset links of the same pattern previously visually
  identified as public figures under different anonymized subject IDs. No
  within-dataset mixed cluster remains in CASIA, CFP, LFW or CelebA-remaining;
  the strict evaluator must count cross-dataset links as mixed because no
  cross-dataset identity labels exist.
- Grouping (package 1.8.0): bounded singleton-to-core attachment refinement
  (default attach tolerance 0.015, strongest-neighbour ambiguity guard)
  improves CASIA from 74 to 75 of 100 intact identities (ungrouped 39 → 38,
  pairwise F1 0.949 → 0.952) and the combined extension from 683 to 684 of 712
  intact (ungrouped 44 → 43, pairwise F1 0.980769 → 0.981321, splits 0, all-noise
  11, mixed clusters 4 / 22 faces unchanged). Combined original+extension rises
  from 770 to 771 of 799 intact identities (F1 0.980578 → 0.980895, mixed
  6 / 55 faces unchanged). Original stays 475/475 intact, F1 1.000. The 1.7.0
  weak-edge core/minFaces semantics still account for most of the gain versus
  1.5.1/1.6.0: ungrouped main faces fell from 89 to 44 (now 43), all-noise
  identities from 22 to 11 and splits from 1 to 0.
- Detection: expected-box IoU misses in CASIA/CFP are box-definition artefacts
  (nominal aligned/fiducial boxes are tighter than SCRFD crop boxes); images
  with any detection are the primary detection coverage metric and rise to
  400/400 (CASIA) and 269/280 (CFP, old 63/280). WIDER precision rises from
  0.972 to 0.992 with false positives 8 → 2, but eligible recall drops from
  0.957 to 0.919 (small-face recall trade-off).
- The 45-image non-face validation set was not re-run in this offline 1.8.0
  benchmark; it belongs to the archived 1.5.1 configuration. Extra detections
  on the original benchmark fell from 23 to 5 and WIDER false positives from 8
  to 2, but a fresh non-face validation run is still useful before a live
  deployment.

## Baseline package 1.5.1 (RetinaFace) — 2026-12-20

Status: 2026-12-20 · Benchmark: 1,383 images, 475 anonymized identities.

The old system stored 1,390 detections (1,383 main faces + 7 extra faces on 3
images). The new run uses the same 1,383 images and ground truth with the PyPI
package `smart-face-recognition` 1.5.1 (RetinaFace only, minimum score 0.60,
backend + confidence filter) and stores the detections listed in the tables
below (main faces plus extra unlabelled detections). Grouping metrics use the
main face per image (matched to the expected box by IoU); extra detections are
counted separately.

Sources: `data/baseline_old_hdbscan.json` (old single pass),
`data/baseline_old_hdbscan_incremental.json` (old automatic upload) and
`data/baseline_smartface_package.json` (new run). Full tables, charts and
methodology: [`README.md`](README.md).

## Summary: how wrong are the results?

| Question | Old PHP HDBSCAN single pass | Old PHP HDBSCAN automatic upload | New smart-face-recognition |
|---|---:|---:|---:|
| Wrongly merged image pairs (1 − precision) | 0.0 % | 0.0 % | 0.0 % |
| Faces without a group | 82.9 % (1,147/1,383) | 80.3 % (1,111/1,383) | **0.2 % (3/1,383)** (1 ungrouped + 2 undetected) |
| Faces correctly assigned | 17.1 % (236/1,383) | 19.7 % (272/1,383) | **99.8 % (1,380/1,383)** |
| Identities completely without a group | 91.4 % (434/475) | 89.5 % (425/475) | **0.2 % (1/475)** |
| Identities fully correctly grouped | 8.6 % (41/475) | 10.5 % (50/475) | **97.9 % (465/475)** |
| Identities split over more than one group | 0.0 % (0/475) | 0.0 % (0/475) | 1.9 % (9/475) |
| Same-identity image pairs lost (1 − recall) | 64.1 % | 60.7 % | **3.3 %** |
| Same-identity image pairs correct (recall) | 35.9 % | 39.3 % | **96.7 %** |
| Pairwise F1 | 52.9 % | 56.4 % | **98.3 %** |
| Mixed groups (more than one identity in a group) | 0 (0 %) | 0 (0 %) | **0 (0 %)** |
| Groups with benchmark main faces | 41 for 475 identities | 50 for 475 identities | **483** for 475 identities |

Important:

- The old system makes 0 % wrong merges (no wrong person in a group). It is
  extremely conservative and leaves most faces and identities ungrouped
  instead.
- The new system also makes 0 % wrong merges (pairwise precision 1.000, zero
  mixed clusters). It groups 1,380 of 1,383 main faces (99.8 %) and keeps 465 of
  475 identities intact. The remaining 9 identities (all 4–8-photo identities)
  are split into two or more groups, which costs 53 of 1,617 detected
  same-identity pairs (pairwise recall 96.7 %).
- Two extreme close-ups have no detection at `min_score=0.60` (`face_0660`:
  RetinaFace confidence 0.503; `face_0806`: no RetinaFace hit). One belongs to
  the 2-photo identity `subject_119`, whose remaining face is ungrouped (the
  single all-noise identity); the other belongs to a 3-photo identity that
  still clusters. The old automatic fallback chain detected both, but the
  RetinaFace-only 0.60 configuration removes all 9 false boxes on the 45-image
  non-face validation set; lowering to 0.50 would recover the 0.503 face but
  reintroduce a logo false positive (0.538).
- The new database has 484 clusters: 483 contain benchmark main faces, and 1
  contains only extra/unlabelled faces detected by the package. The 25 extra
  detections come from 19 images where the package found an additional face
  besides the expected main face; the grouping bridge filters boxes smaller
  than 3 % in width or height, and the evaluator excludes extra detections
  from the labelled identity metrics.
- A local visual audit of all 25 extra detections
  (`data/extra_detections_audit.json`) classified 10 as additional real faces,
  9 as depicted faces (book cover, painting, poster, T-shirt print, blurred
  background wall), 1 as a duplicate detection of the main face and 5 as
  non-face regions (2 border/back-of-head candidates with all landmarks
  outside the image, 2 tiny logo/watermark boxes, 1 ear/hair/earring false
  positive). The two border candidates are rejected by the landmark filter
  added to the Recognize Backend integration (verified on 120 benchmark
  border/multi-detection images: 2 extra rejected, 0 main faces rejected); the
  snapshot still contains them. The duplicate and ear/hair false positive
  formed the extra-only cluster 4504.

## False positives on non-face images

The grouping benchmark images all contain a real main face. A separate local
validation set of 45 non-face images (maps, charts/statistics, logos, icons,
screenshots, book/document pages, a poster and a menu) measured false face
detections:

| Configuration | False boxes | Notes |
|---|---:|---|
| Old production config (auto + uncalibrated fallbacks, min 0.5) | **9** | 3 of 45 images: 2 coat of arms, 3 map, 4 statistics |
| OpenCV Haar only | 9 | uncalibrated confidence 0.94–0.98 |
| MTCNN only | 1 | coat-of-arms graphic, score 0.98 |
| RetinaFace only, min 0.45 | 1 | small logo, score 0.538 |
| **New RetinaFace only, min 0.60 + backend/confidence filter** | **0** | 0 of 45 images |

The 9 old false boxes were 2 on a coat of arms, 3 on a map and 4 on a
statistics screenshot. The new configuration removes all of them without
losing benchmark main faces (RetinaFace main-face scores >0.99). Chart and
methodology: [`README.md`](README.md#false-positive-guard-on-non-face-images),
[`charts/06_false_positives.png`](charts/06_false_positives.png) and
[`data/false_positive_validation.json`](data/false_positive_validation.json).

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
| 2 | 200 | 400 | 398 (99.5 %) | 2 (0.5 %) | 199 (99.5 %) | 0 (0.0 %) | 1 (0.5 %) |
| 3 | 190 | 570 | 569 (99.8 %) | 1 (0.2 %) | 190 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 4–8 | 85 | 413 | 413 (100.0 %) | 0 (0.0 %) | 76 (89.4 %) | 9 (10.6 %) | 0 (0.0 %) |
| **Total** | **475** | **1,383** | **1,380 (99.8 %)** | **3 (0.2 %)** | **465 (97.9 %)** | **9 (1.9 %)** | **1 (0.2 %)** |

## Extension benchmark error rates (2026-12-21)

The original 1,383-image rows above are unchanged. A larger live-library
extension added 1,726 grouping images in four anonymized datasets (712
identities) plus 80 WIDER multi-face images for detection only. The same
production ExApp and grouping bridge processed the extension; the original
files were not re-detected. Full composition, detection analysis, mixed-cluster
details and reproduction commands: [`README.md`](README.md#extension-benchmark-1806-additional-images-and-four-new-datasets).

| Benchmark | Images / identities | Main faces without group | Identities fully intact | One group + noise | Split | All noise | No detection | Wrongly merged pairs (1 − precision) | Mixed clusters (faces) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CelebA-ITW remaining | 502 / 407 | 0 (0.0 %) | 403 (99.0 %) | 0 | 4 | 0 | 0 | 0.0 % | 0 (0) |
| LFW subset | 544 / 185 | 2 (0.4 %) | 177 (95.7 %) | 0 | 7 | 1 | 0 | 0.0 % | 0 (0) |
| CASIA aligned | 400 / 100 | 121 (30.3 %) | 57 (57.0 %) | 13 | 6 | 22 | 2 | 0.0 % | 0 (0) |
| CFP pose stress | 280 / 20 | 237 (84.6 %) | 3 (15.0 %) | 7 | 2 | 6 | 2 | 8.8 % | 1 (5) |
| **Combined extension** | **1,726 / 712** | **360 (20.9 %)** | **640 (89.9 %)** | **20** | **19** | **29** | **4** | **1.5 %** | **4 (21)** |
| Extended CelebA | 1,885 / 494 | 2 (0.1 %) | 459 (92.9 %) | 0 | 35 | 0 | 0 | 0.0 % | 0 (0) |
| Original benchmark, post-extension | 1,383 / 475 | 2 (0.1 %) | 444 (93.5 %) | 0 | 31 | 0 | 0 | 0.0 % | 0 (0) |

Notes:

- Main faces without group includes ungrouped detections and images without
  detection: CASIA 60 + 61, CFP 20 + 217, combined extension 82 + 278,
  extended CelebA 2 + 0 and original post-extension 2 + 0. Fully-intact rates
  in this table use all identities; detected-only rates are in `README.md`
  (CASIA 57/98 = 58.2 %, CFP 3/18 = 16.7 %, combined 640/708 = 90.4 %).
- CFP's 8.8 % wrongly merged pair rate comes from one mixed cluster (9485)
  containing 5 of 43 assigned CFP main faces from 4 identities. In the combined
  extension, 4 mixed clusters contain 21 of 1,366 assigned main faces (1.5 %);
  three of them pair a CASIA identity with one CelebA-remaining face and may be
  genuine cross-dataset public-figure overlaps or false merges (no cross-dataset
  ground truth). CASIA, LFW and CelebA-remaining alone have zero mixed clusters.
- Low-quality/extreme detections can cluster together: cluster 9485 has 38
  detections in the live database (6 labelled main faces + 32 extra detections
  across CASIA, LFW, CFP, CelebA, original extras and WIDER), showing the
  grouping bridge's box-size filter does not filter low-quality detections.
- The original benchmark post-extension snapshot shows grouping drift when the
  library grows: 444/475 original identities fully intact vs 465/475 in the
  saved baseline, 31 splits vs 9; 24 previously intact identities split, 2
  resolved, `subject_119` went from all-noise to intact and `subject_250` went
  from 2 to 3 clusters. Precision stayed 1.000. The archived original baseline
  and its artifacts are unchanged.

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
- `data/false_positive_validation.json` — 45-image non-face validation summary
- `data/extra_detections_audit.json` — visual audit of the 25 extra detections
  (categories, scores, boxes, cluster IDs, landmark-filter status)
- `data/detection_filter_benchmark.json` and
  `data/offline_post_filter_snapshot.csv` — offline post-filter benchmark on
  the same 1,383 images: 1,404 accepted detections (1,381 main + 23 extras),
  2 rejected border candidates (`all_landmarks_outside_image`), unchanged
  labelled metrics (465 intact identities, pairwise precision 1.000, F1
  0.983, 0 mixed clusters). The 21 hard-case images were re-checked at min
  0.50: `face_0660` is recovered (score 0.5031), but 1 extra detection appears
  on `face_0925` (score 0.5989), `face_0806` is still missed and the small
  logo false positive (score 0.538) would pass the floor; the production
  floor stays 0.60. See
  [`README.md`](README.md#post-filter-detection-and-grouping-benchmark).
- `data/extension/` — extension manifests, ground truth, result JSONs,
  snapshots, outcomes, `detection_analysis.json`, `findings.json`,
  `run_summary.json` and `original_post_changes.csv` for the 1,806-image
  extension (1,726 grouping images + 80 WIDER detection-only images). See
  [`README.md`](README.md#extension-benchmark-1806-additional-images-and-four-new-datasets).
- Faces without a group: `cluster_id` is -1 or NULL; wrongly merged: precision
  below 1; lost pairs: 1 − recall (project convention: ungrouped faces count
  as singletons).
