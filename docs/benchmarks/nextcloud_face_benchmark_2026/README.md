<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Nextcloud face-grouping benchmark 2026

## Improved pipeline (package 1.8.0, SCRFD, Immich-inspired core/minFaces kNN + bounded refinement) — 2026-12-22

Offline re-run of the production detection/filter/grouping path with
`smart-face-recognition` **1.8.0** and the **PR #24** integration. The cached
SCRFD detections from the 1.7.0 run are unchanged; grouping, evaluation and
the incremental holdout simulation were re-run with package 1.8.0.

> **Production note (package 1.9.0):** PR #24 now requires
> `smart-face-recognition>=1.9.0`, which raises the production detection
> confidence floor from 0.60 to 0.65 and adds a five-point landmark geometry
> guard (see `docs/SMART_FACE.md`). The benchmark results below were produced
> with package 1.8.0 at `min_confidence=0.60`. Embeddings and grouping are
> unchanged, but the 0.65 floor keeps 1,381 of 1,383 main faces (one further
> low-confidence close-up is dropped) in exchange for lower false-positive
> risk. A full 1.9.0 detection/geometry rerun is not part of this historical
> benchmark.

- **Detection:** SCRFD `det_10g.onnx` primary detector (RetinaFace fallback),
  `Buffalo_L`, `maximum_accuracy` profile, `min_confidence=0.60` (historical
  1.8.0 benchmark setting; package 1.9.0 uses 0.65), tiling and
  secondary detectors disabled, production backend/landmark filter in
  `lib/classifiers/smart_face.py`.
- **Grouping:** Immich-inspired core-point / `minFaces` mutual-kNN graph
  (`group_embeddings_staged`), core/strong threshold **0.45**, weak-edge
  threshold **0.36** (`threshold - 0.09`), margin **0.05**,
  `core_min_size=3`, `k_neighbors=20`, minimum cluster size 2, minimum box
  size 0.03. Only strong cores of at least 3 faces absorb weak singleton
  attachments; exclusive 2-photo pairs stay valid when their strong edges are
  mutual; bridges between cores are rejected. Package 1.8.0 adds bounded
  singleton-to-core attachment refinement (default `attach_tolerance=0.015`
  with a strongest-neighbour ambiguity guard, no splits of multi-face
  clusters). The bridge applies the same semantics to new detections and the
  periodic attach-only ungrouped rematch.
- **Data:** all 1,383 original benchmark images, 1,726 extension grouping
  images and 80 WIDER multi-face images (3,189 images total) processed on CPU
  with 6 workers × 2 threads; no images or embeddings are committed, no
  Nextcloud database or live ExApp state was modified by this offline run.
- **Reproduce:** `scripts/improvements_benchmark.py` (artifacts in
  [`data/improvements/`](data/improvements/)).

![After improvements: package 1.8.0, SCRFD, Immich-inspired core/minFaces kNN and bounded refinement](charts/10_improvements_1_8.png)

### Original benchmark: 1.5.1 → 1.8.0

| Metric | Package 1.5.1 (RetinaFace, old grouping) | Package 1.8.0 (SCRFD, core/minFaces kNN + bounded refinement) |
|---|---:|---:|
| Accepted / stored detections | 1,404 offline (1,406 live) | **1,387** (1,382 main matches + 5 extra on 3 images) |
| Main faces detected (IoU ≥ 0.5) | 1,381 / 1,383 (99.8 %) | **1,382 / 1,383 (99.9 %)** |
| Main face not detected | 2 extreme close-ups | **1** (`face_0806`; score 0.5967 at min 0.50) |
| Main faces assigned | 1,380 (99.8 %) | **1,382 (99.9 % of all images; 100 % of detected)** |
| Ungrouped main faces | 1 | **0** |
| Groups with main faces | 483 (+ 1 extra-only cluster) | **475** |
| Identities fully intact | 465 / 475 (97.9 %) | **475 / 475 (100.0 %)** |
| Identities split into 2+ groups | 9 | **0** |
| Identities all noise | 1 | **0** |
| Pairwise precision (noise as singletons) | 1.000 | **1.000** |
| Pairwise recall (noise as singletons) | 0.967 | **1.000** |
| Pairwise F1 | 0.983 | **1.000** |
| Mixed clusters (faces) | 0 (0) | **0 (0)** |

Key points:

- The SCRFD detector finds 1,382 of 1,383 main faces (old RetinaFace: 1,381)
  and returns only 5 extra detections on 3 images instead of 23 offline / 25
  live extra detections on 19 images. The remaining miss `face_0806` belongs to
  an identity whose other faces still cluster; it is recovered at
  `min_confidence=0.50` (score 0.5967) along with 3 extra boxes (`face_0115`
  0.5322, `face_1030` 0.5864, plus another hard-case extra), so the 1.8.0
  production floor stayed 0.60 (see
  [`data/improvements/threshold_check.json`](data/improvements/threshold_check.json);
  package 1.9.0 now uses 0.65 as described in the production note above).
- The core/minFaces grouper with bounded refinement assigns all 1,382 detected
  main faces correctly across all 475 identities: 0 splits, 0 ungrouped faces,
  0 mixed clusters, pairwise precision/recall/F1 1.000 (unchanged from 1.7.0).
- On the combined 3,109-image original+extension library, package 1.8.0 raises
  intact identities from 770 to **771 of 799** (F1 0.980578 → **0.980895**; 43
  ungrouped faces, 6 mixed clusters / 55 faces) and the extension from 683 to
  **684 of 712** intact (F1 0.980769 → **0.981321**, 43 ungrouped faces, 0
  splits, 4 mixed clusters / 22 faces). Original stays at 475/475 intact and
  F1 1.000.
- Detection wall time on the original 1,383 images was 262.6 s with 6 workers ×
  2 threads (5.27 img/s; per-image mean 1.14 s, p50 1.08 s, p95 1.61 s) versus
  1,063.0 s with 4 workers × 2 threads for RetinaFace in the 1.5.1 run. Worker
  counts differ, so this is not a normalized speedup; it documents the run.

### Extension benchmark (1,726 grouping + 80 WIDER images)

![Efficiency, incremental assignment and extension detection coverage](charts/11_improvements_incremental.png)

| Benchmark | Images / identities | Accepted detections (labelled + extra) | Assigned main faces | Identities fully intact | One group + noise | Split | All noise | No detection | Pairwise P / R / F1 | Mixed clusters (faces) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CelebA-ITW remaining | 502 / 407 | 502 (502 + 0) | 502 (100.0 %) | 407 / 407 (100.0 %) | 0 | 0 | 0 | 0 | **1.000 / 1.000 / 1.000** (old 1.000 / 0.908 / 0.952) | 0 (0) |
| LFW subset | 544 / 185 | 546 (544 + 2) | 542 (99.6 %) | 184 / 185 (99.5 %) | 0 | 0 | 1 | 0 | **1.000 / 0.999 / 0.999** (old 1.000 / 0.958 / 0.979) | 0 (0) |
| CASIA aligned | 400 / 100 | 401 (400 + 1) | 362 (90.5 %) | 75 / 100 (75.0 %) | 15 | 0 | 10 | 0 | **1.000 / 0.908 / 0.952** (old 1.000 / 0.743 / 0.852) | 0 (0) |
| CFP pose stress | 280 / 20 | 270 (269 + 1) | 266 (95.0 %) | 18 / 20 (90.0 %) | 2 | 0 | 0 | 0 | **1.000 / 0.977 / 0.989** (old 0.912 / 0.650 / 0.759) | 0 (0) |
| **Combined extension** | **1,726 / 712** | **1,719 (1,715 + 4)** | **1,672 (97.5 %)** | **684 / 712 (96.1 %)** | **17** | **0** | **11** | **0** | **0.995 / 0.968 / 0.981** (old 0.985 / 0.856 / 0.916) | **4 (22)** |
| Extended CelebA (original + remaining) | 1,885 / 494 | 1,889 (1,884 + 5) | 1,884 (99.9 %) | 494 / 494 (100.0 %) | 0 | 0 | 0 | 0 | **1.000 / 1.000 / 1.000** (old 1.000 / 0.936 / 0.967) | 0 (0) |

Extension notes:

- SCRFD detects a face in **1,715 of 1,726 extension images (99.4 %)** versus
  1,448 (83.9 %) with the 1.5.1 live run: CelebA-remaining 502/502 and LFW
  544/544 (100 %), CASIA **400/400 (100 %, old 339 = 84.8 %)**, CFP **269/280
  (96.1 %, old 63 = 22.5 %)**. All 712 extension identities are detected
  (old 708).
- Grouping labels one detection per image with any detection (1,715 labelled
  detections; 4 extra detections beyond that), following the existing
  evaluator convention. CASIA nominal aligned boxes and CFP fiducial boxes are
  tighter than SCRFD crop boxes: only 377/400 CASIA and 83/280 CFP detections
  meet IoU ≥ 0.5 against those expected boxes (old 326 and 27), even though
  nearly all CFP images now contain a detected face. Extra detections in the
  detection evaluation (213: LFW 2, CASIA 24, CFP 187) are mostly this expected-
  box mismatch, not additional people, except the 4 extra detections beyond
  one face per image.
- The largest gains are in the hard datasets: CFP pairwise F1 rises from 0.759
  to **0.989** (precision 0.912 → **1.000**, splits 2 → 0, all-noise 6 → 0),
  CASIA F1 from 0.852 to **0.949** (splits 6 → 0, all-noise 22 → 10), LFW F1
  from 0.979 to **0.999** (splits 7 → 0), CelebA-remaining from 0.952 to
  **1.000** (splits 4 → 0), and the combined extension from 0.916 to **0.981**
  (splits 19 → 0, all-noise 29 → 11, ungrouped 89 → 43).
- Compared with package 1.7.0, bounded core-attachment refinement leaves the
  original benchmark unchanged and improves CASIA from 74 to **75 of 100**
  intact identities (ungrouped 39 → 38, pairwise F1 0.949 → **0.952**),
  extension F1 0.980769 → **0.981321** and combined F1 0.980578 → **0.980895**
  (combined intact 770 → **771**, mixed clusters unchanged at 6 / 55 faces).
- Compared with the earlier package 1.6.0 two-tier run, the Immich-inspired
  core/minFaces weak-edge semantics raise extension F1 from 0.955 to **0.981**,
  cut all-noise identities from 22 to 11 and splits from 1 to 0, and leave the
  original benchmark at 475/475 intact identities and pairwise F1 1.000. LFW
  all-noise identities drop from 5 to 1 because exclusive 2-photo pairs with a
  strong mutual edge are valid even below the old core-size gate.

**Mixed clusters (extension and combined):** Strict identity evaluation counts
4 mixed clusters / 22 faces in the extension (same 4 clusters as 1.5.1, all
cross-dataset links between CASIA and CelebA-remaining/LFW; no within-dataset
mixed cluster remains in CASIA, CFP, LFW or CelebA-remaining). The combined
original+extension evaluation counts 6 mixed clusters / 55 faces: all six are
cross-dataset links (CASIA/CFP ↔ CelebA original/remaining or LFW):

| Cluster | Faces | Composition |
|---|---:|---|
| 510 | 18 | CFP `cfp_subject_005` (4 main + 10 extra detections) + original `subject_162` (4) |
| 45 | 14 | CASIA `casia_subject_006` (9 main + 1 extra detection) + original `subject_403` (4) |
| 25 | 7 | CASIA `casia_subject_063` (5) + original `subject_318` (2) |
| 38 | 6 | CASIA `casia_subject_092` (3) + original `subject_376` (3) |
| 43 | 6 | CASIA `casia_subject_046` (2) + original `subject_100` (4) |
| 64 | 4 | CASIA `casia_subject_016` (2) + LFW `lfw_subject_018` (2) |

An earlier visual audit of the 1.5.1 mixed clusters found the same pattern:
public figures that appear independently in CASIA/CFP and CelebA/LFW under
different anonymized subject IDs (for example Beyoncé). Without cross-dataset
identity ground truth the evaluator must count them as mixed; no within-dataset
false merge was found. Strict pairwise precision is 0.9948 (extension) and
0.9803 (combined with original); clustered precision is the same (0.9948 /
0.9803), while clustered recall reaches 1.000 in both snapshots because no
identity is split across groups.

### Detection coverage and WIDER trade-off

| Dataset | Images | Images with ≥1 detection | Main matched expected box (IoU ≥ 0.5) | Accepted detections |
|---|---:|---:|---:|---:|
| CelebA-ITW remaining | 502 | 502 (100.0 %; old 502) | 502 (old 502) | 502 (old 509) |
| LFW subset | 544 | 544 (100.0 %; old 544) | 544 (old 544) | 546 (old 578) |
| CASIA aligned | 400 | 400 (100.0 %; old 339 = 84.8 %) | 377 (old 326) | 401 (old 364) |
| CFP pose stress | 280 | 269 (96.1 %; old 63 = 22.5 %) | 83 (old 27) | 270 (old 66) |
| Combined extension | 1,726 | 1,715 (99.4 %; old 1,448 = 83.9 %) | 1,506 (old 1,399) | 1,719 (old 1,517) |

**WIDER FACE validation subset (80 images, 318 annotated faces, detection only):**
SCRFD at `min_confidence=0.60` returns 249 detections (old RetinaFace: 287):
247 true positives, **2 unmatched detections** (old 8), 71 missed annotated
faces (old 39); precision **0.992** (old 0.972), all-face recall 0.777 (old
0.877), F1 0.871 (old 0.922), eligible ≥3 % face recall 0.919 (old 0.957),
74/80 images with at least one detection (old 79/80). The higher precision /
fewer false positives come with a recall cost on tiny WIDER faces; the 3 %
box filter also excludes 84 of the 318 annotated faces. WIDER has no identity
labels and is excluded from grouping metrics. The snapshot has no live
grouping assignments (`cluster_id=-1`), so `detections_assigned_to_clusters`
is 0 in [`data/improvements/wider.json`](data/improvements/wider.json).

### Grouping speed and incremental holdout simulation

The offline grouping run combines original + extension detections (3,109 images,
3,106 accepted detections, 3,101 eligible after the 3 % box filter):

- **Batch grouping:** 0.381 s wall (0.380 s package time) single-process CPU
  for 3,101 unit 512-d vectors (0.044 s input/validation prep + 0.300 s
  kNN/MST graph + 0.015 s bounded core-attachment refinement); final **829
  clusters** (one singleton attached to a core, 0 splits), 6,278 mutual edges
  (5,839 strong ≥ 0.45, 439 weak ≥ 0.36), 28 weak singleton attachments, 0
  articulation bridges removed.
- **Incremental holdout simulation:** 782 existing clusters, 15 % of faces
  (667) held out from clusters with ≥ 3 labelled faces (seed 42), existing
  ungrouped labelled faces (43) offered as candidates, multi-vote `min_votes=2`,
  threshold 0.45, weak threshold 0.36, `core_min_size=3`, margin 0.05. Result
  with package 1.8.0 trust-aware prototypes: **651 / 667 attached to an
  existing cluster (97.6 % coverage) in 0.094 s**, 649 with the correct
  majority subject (**99.69 % assignment precision**), 2 attached to a
  different majority subject (both target pre-existing mixed clusters), 7 more
  correct-subject attachments extended pre-existing mixed clusters (existing
  clusters are preserved, never split or renamed), 16 stayed ungrouped, 0 new
  groups created. This matches the bridge design in PR #24:
  existing cluster IDs/titles stay untouched, new/ungrouped faces are only
  added by multi-vote + margin shortlist, and ungrouped faces are stored as
  ungrouped (`NULL`).

### Improved artifacts and reproduction

New committed artifacts (old 1.5.1 files above stay unchanged):

- [`data/improvements/run_summary.json`](data/improvements/run_summary.json) —
  config, timings, headline metrics.
- [`data/improvements/original_grouping.json`](data/improvements/original_grouping.json),
  [`extension_grouping.json`](data/improvements/extension_grouping.json),
  [`combined_grouping.json`](data/improvements/combined_grouping.json) and
  per-dataset `casia.json`, `lfw.json`, `cfp.json`, `celeb.json`,
  `celeb_extended.json` — evaluator reports, with outcome CSVs.
- [`data/improvements/snapshot_original.csv`](data/improvements/snapshot_original.csv),
  `snapshot_extension.csv`, `snapshot_combined.csv`, `wider_snapshot.csv` —
  anonymized per-detection snapshots (no vectors).
- [`data/improvements/detection_filter_benchmark.json`](data/improvements/detection_filter_benchmark.json),
  [`extension_detection.json`](data/improvements/extension_detection.json),
  [`wider.json`](data/improvements/wider.json),
  [`threshold_check.json`](data/improvements/threshold_check.json) — detection
  and filter results.
- [`data/improvements/grouping_summary.json`](data/improvements/grouping_summary.json),
  [`incremental_holdout.json`](data/improvements/incremental_holdout.json) —
  grouping diagnostics and incremental simulation.
- `charts/10_improvements_1_8.png` and `charts/11_improvements_incremental.png` —
  new charts, regenerated by `charts/build_charts.py`.

```bash
# full run (run inside the backend virtual environment with smart-face-recognition 1.8.0;
# raw vectors go only to /tmp cache, never to git)
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/improvements_benchmark.py \
  --images-original /path/to/original/images \
  --images-extension /path/to/extension/images \
  --workers 6 --worker-threads 2

# regenerate charts
python3 docs/benchmarks/nextcloud_face_benchmark_2026/charts/build_charts.py
```

Limitations of this re-run: it is an offline CPU-only reproduction of the
production filter with package 1.8.0; detection outputs and timings are reused
from the cached 1.7.0 SCRFD run (detection and embedding code did not change),
while grouping, evaluation and the incremental holdout were re-run with 1.8.0.
No live database, Docker or GPU test was run;
worker counts differ from the old detection timing; CASIA/CFP expected boxes are
conservative against detector crop boxes; and no cross-dataset identity labels
exist for CASIA/CFP/LFW/CelebA overlaps. The previous 1.5.1 production run and
its original artifacts remain the reference for the pre-improvement baseline.

---

## Baseline benchmark (package 1.5.1, RetinaFace) — archived

> The sections below document the 2026-12-20/21 baseline run with package
> 1.5.1 (RetinaFace only, threshold 0.37, old grouping) and the live extension
> run. Their committed artifacts (`data/baseline_*.json`, old snapshots,
> `data/extension/*`, `data/detection_filter_benchmark.json`) are unchanged and
> remain reproducible as the historical baseline; new 1.8.0 results are above.

Local Nextcloud benchmark comparing the old Recognize PHP HDBSCAN grouping with
the `smart-face-recognition` production integration (package 1.5.1, model
`Buffalo_L`, RetinaFace only with minimum score 0.60, active
`maximum_accuracy` profile, tiling and fallback/secondary detectors disabled).

**Benchmark:** 1,383 high-resolution images, 475 anonymized identities
(`subject_001` ... `subject_475`), 1,620 true same-identity image pairs.

**Result:** ungrouped main faces dropped from 82.9 % to 0.2 % (1,380 of 1,383
main faces assigned; 2 extreme close-ups were not detected), identities fully
intact rose from 8.6 % to 97.9 %, and pairwise F1 rose from 0.529 to 0.983 with
pairwise precision 1.000 and 0 mixed clusters. On a separate 45-image non-face
validation set, false boxes dropped from 9 to 0.

![Headline improvement: old PHP HDBSCAN vs smart-face-recognition](charts/01_headline_improvement.png)

**Extension (2026-12-21, baseline 1.5.1):** the local library was expanded by
1,806 images (1,726 grouping images in four new datasets plus 80 WIDER
multi-face images). The original 1,383-image artifacts in this directory are
unchanged; baseline results are in
[Extension benchmark](#extension-benchmark-1806-additional-images-and-four-new-datasets).

## Benchmark design

The benchmark is a local, anonymized in-the-wild face set for the Nextcloud
Recognize test instance:

- 1,383 JPEG images (`face_0001.jpg` ... `face_1383.jpg`) in one flat folder
  with no identity hints; original high-resolution photos (short side >= 1,025
  px, median about 1,600 x 2,000 px; 568,420,627 bytes total).
- 475 anonymized identities: 200 with 2 images, 190 with 3 images, and 85 with
  4–8 images (390 small identities, 82 % of the benchmark).
- All images are single-face pre-screened with the production InsightFace
  pipeline (`buffalo_l` SCRFD, score >= 0.5, normalized box >= 0.03) so the main
  face is unambiguous. 1,443 candidates were screened: 1,397 single-face kept,
  46 multi-face rejected, 0 zero-face; 14 identities with only one passing image
  were dropped.
- Ground truth is per image (`file -> subject`): all images of one subject must
  be in one group. No ground truth is visible to Nextcloud during processing.

The mix deliberately tests small groups. The old Recognize PHP HDBSCAN raises
its minimum cluster size with library size (3 at n≈300, 4 at n≈1,000, 5 at
n≈2,000), so 2-photo and 3-photo identities cannot form a cluster and become
ungrouped ("noise"). The 4–8-photo bucket checks splits and precision.

Ground truth and source metadata are in [`data/manifest.json`](data/manifest.json),
[`data/ground_truth.csv`](data/ground_truth.csv) and
[`data/subjects.csv`](data/subjects.csv).

## Systems compared

| System | Detection / embeddings | Grouping |
|---|---|---|
| Old PHP HDBSCAN — single pass | Historical production InsightFace `buffalo_l` | Recognize PHP HDBSCAN on the final library |
| Old PHP HDBSCAN — automatic upload | Historical production InsightFace `buffalo_l` | Recognize PHP HDBSCAN during automatic upload batches |
| New `smart-face-recognition` | Package 1.5.1, `FaceService.detect_faces_detailed`, RetinaFace only, minimum score 0.60, backend + confidence filter, `maximum_accuracy`, `tiling="off"` | Package `group_embeddings_staged`, threshold 0.37, margin 0.05, `core_min_size=3`, `min_cluster_size=2`, minimum box size 0.03 |

The old snapshots are the saved reference states of the old PHP HDBSCAN system
(`data/snapshot_old_hdbscan.csv` and
`data/snapshot_old_hdbscan_incremental.csv`). For the new run the live Nextcloud
state was reset and requeued through Recognize (`data/baseline_smartface_package_run.json`:
new tasks 72–77 finished, face queue 0); the grouping bridge wrote the clusters
directly into the Recognize tables. The old Recognize PHP clustering entry
points are patched to no-ops so they cannot overwrite the new groups (see
[`docs/SMART_FACE.md`](../../SMART_FACE.md)).

## Overall comparison

| Metric | Old HDBSCAN single pass | Old HDBSCAN automatic upload | New smart-face-recognition |
|---|---:|---:|---:|
| Images / identities | 1,383 / 475 | 1,383 / 475 | 1,383 / 475 |
| Stored detections | 1,390 (1,383 main + 7 extra) | 1,390 (1,383 main + 7 extra) | 1,406 (1,381 main + 25 extra) |
| Groups with benchmark main faces | 41 | 50 | **483** |
| Assigned main faces | 236 / 1,383 (17.1 %) | 272 / 1,383 (19.7 %) | **1,380 / 1,383 (99.8 %)** |
| Ungrouped or undetected main faces | **1,147 / 1,383 (82.9 %)** | **1,111 / 1,383 (80.3 %)** | **3 / 1,383 (0.2 %)** (1 ungrouped + 2 undetected) |
| Identities fully intact | **41 / 475 (8.6 %)** | **50 / 475 (10.5 %)** | **465 / 475 (97.9 %)** |
| Identities all noise | **434 / 475 (91.4 %)** | **425 / 475 (89.5 %)** | **1 / 475 (0.2 %)** |
| Identities split into 2+ groups | 0 / 475 (0.0 %) | 0 / 475 (0.0 %) | 9 / 475 (1.9 %) |
| Pairwise precision (noise as singletons) | 1.000 | 1.000 | **1.000** |
| Pairwise recall (noise as singletons) | **0.359** | **0.393** | **0.967** |
| Pairwise F1 | **0.529** | **0.564** | **0.983** |
| Mixed clusters (faces) | 0 (0) | 0 (0) | **0 (0)** |

Key points:

- The old system has perfect precision (no wrong merges) but is extremely
  conservative: it leaves 82.9 % of main faces and 91.4 % of identities
  ungrouped in the single-pass reference.
- The new system assigns 1,380 of 1,383 main faces (99.8 %) and keeps 465 of
  475 identities intact, with 0 false merges and 0 mixed clusters.
- Two extreme close-up images have no detection at `min_score=0.60`: one has
  RetinaFace confidence 0.503 (below the floor), the other has no RetinaFace
  hit. One belongs to a 2-photo identity whose remaining face is ungrouped
  (the single all-noise identity); the other belongs to a 3-photo identity
  whose other faces still cluster. The old automatic fallback chain detected
  both, but RetinaFace-only at 0.60 removes all 9 false boxes on the 45-image
  non-face validation set; lowering to 0.50 would recover the 0.503 face but
  reintroduce a logo false positive (score 0.538).
- The 9 split identities are all in the 4–8-photo bucket; 76 of 85 identities
  there are still fully intact and all 413 faces in that bucket are assigned.
- The new run found 25 extra unlabelled detections on 19 images (old: 7 on 3
  images); a local visual audit classified them as 10 additional real faces,
  9 depicted faces, 1 duplicate of the main face and 5 non-face regions (see
  [Audit of the 25 extra detections](#audit-of-the-25-extra-detections)). Extra
  detections are matched separately and excluded from the labelled identity
  metrics; the bridge filters boxes below 3 % normalized width or height. The
  live database has 484 clusters: 483 with benchmark main faces plus 1
  extra-only cluster.
- The new run took about 23 minutes across six face tasks (task durations 289,
  258, 249, 235, 250 and 112 s). The old system's grouping runtime is not
  directly comparable because its clustering runs in a separate PHP job.

Full error-rate percentages are in [`ERROR_RATES.md`](ERROR_RATES.md).

## False-positive guard on non-face images

![False face detections on non-face images](charts/06_false_positives.png)

A separate local validation set of 45 non-face images (maps,
charts/statistics, logos, icons, screenshots, book/document pages, a poster and
a menu) measured false face detections:

| Configuration | False boxes | Notes |
|---|---:|---|
| Old production config (auto + uncalibrated fallbacks, min 0.5) | **9** on 3 of 45 images | 2 coat of arms, 3 map, 4 statistics |
| OpenCV Haar only | 9 | uncalibrated confidence; false boxes scored 0.94–0.98, real faces lower |
| MTCNN only | 1 | coat-of-arms graphic, score 0.98 |
| RetinaFace only, min 0.45 | 1 | small logo (`mark-128.png`, score 0.538) |
| New RetinaFace only, min 0.60 + backend/confidence filter | **0** on 0 of 45 images | production configuration of this benchmark |

Root causes were the automatic MTCNN/OpenCV Haar fallback after a RetinaFace
miss, the always-on dlib/Haar last-resort fallbacks, missing fallback
confidence being mapped to `1.0`, and an unavailable SCRFD secondary detector
silently substituting MTCNN/OpenCV. The fix has two layers:

* `lib/classifiers/smart_face.py` configures RetinaFace only with
  `min_confidence=0.6`, secondary mode off and tiling off, and additionally
  filters every package result to `detector_backend == "retinaface"` with
  `detection_confidence >= 0.6` (also safe with package 1.5.0).
* Package 1.5.1 (`SchBenedikt/face`) makes RetinaFace the only auto backend,
  makes MTCNN/OpenCV and dlib/Haar fallbacks opt-in, requires both eye
  landmarks for OpenCV detections, reports fallback confidence 0.0 and never
  substitutes another detector when SCRFD is unavailable.

The full 1,383-image benchmark confirms the trade-off: 1,381 of 1,383 main
faces (99.9 %) are still detected at 0.60. The two misses are extreme
close-ups (RetinaFace confidence 0.503 and no RetinaFace hit). Lowering the
floor to 0.50 would recover the 0.503 face but also let the small logo false
positive (0.538) through, so the production configuration keeps 0.60. The
validation image files and logo paths stay outside git; the anonymized summary
is in [`data/false_positive_validation.json`](data/false_positive_validation.json).

## Outcomes by identity size

![Grouping outcomes by identity size](charts/02_identity_size_outcomes.png)

| Identity size | System | Identities | Faces | Assigned faces | Fully intact | Split into 2+ groups | All noise |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 images | Old single pass | 200 | 400 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 200 (100.0 %) |
| 2 images | Old automatic | 200 | 400 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 200 (100.0 %) |
| 2 images | New smart-face | 200 | 400 | 398 (99.5 %) | 199 (99.5 %) | 0 (0.0 %) | 1 (0.5 %) |
| 3 images | Old single pass | 190 | 570 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 190 (100.0 %) |
| 3 images | Old automatic | 190 | 570 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 190 (100.0 %) |
| 3 images | New smart-face | 190 | 570 | 569 (99.8 %) | 190 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 4–8 images | Old single pass | 85 | 413 | 236 (57.1 %) | 41 (48.2 %) | 0 (0.0 %) | 44 (51.8 %) |
| 4–8 images | Old automatic | 85 | 413 | 272 (65.9 %) | 50 (58.8 %) | 0 (0.0 %) | 35 (41.2 %) |
| 4–8 images | New smart-face | 85 | 413 | 413 (100.0 %) | 76 (89.4 %) | 9 (10.6 %) | 0 (0.0 %) |
| **Total** | **Old single pass** | **475** | **1,383** | **236 (17.1 %)** | **41 (8.6 %)** | **0 (0.0 %)** | **434 (91.4 %)** |
| **Total** | **Old automatic** | **475** | **1,383** | **272 (19.7 %)** | **50 (10.5 %)** | **0 (0.0 %)** | **425 (89.5 %)** |
| **Total** | **New smart-face** | **475** | **1,383** | **1,380 (99.8 %)** | **465 (97.9 %)** | **9 (1.9 %)** | **1 (0.2 %)** |

Old cluster sizes: single pass has only 5 faces × 23, 6 × 9, 7 × 5, 8 × 4;
automatic upload has 4 faces × 9, 5 × 23, 6 × 9, 7 × 5, 8 × 4. The new run
produces cluster sizes 2 faces × 213, 3 × 193, 4 × 38, 5 × 22, 6 × 9, 7 × 5,
8 × 3 (`data/baseline_smartface_package.json`).

## Pairwise quality

![Pairwise grouping quality](charts/03_pairwise_quality.png)

The full library has 1,620 true same-identity pairs. The new run detects 1,381
of 1,383 main faces, so 1,617 pairs have both faces detected. The old single
pass keeps 582 pairs and loses 1,038; the old automatic upload keeps 636 and
loses 984; the new pipeline keeps 1,564 and loses 53. All three runs have 0
false-positive pairs (wrongly merged different-identity pairs), so pairwise
precision is 1.000 in every case. The 53 lost pairs come from the 9 split
identities; the 3 pairs involving the two undetected extreme close-ups are not
in the new pairwise denominator.

## Cluster sizes

![Cluster size distribution](charts/04_cluster_size_distribution.png)

The old HDBSCAN cannot form clusters smaller than 4–5 faces on this library
size. The new grouping creates 213 two-face clusters and 193 three-face
clusters (one two-photo identity loses a face to the undetected extreme
close-up).

## Detections and clusters

![Stored detections and clusters](charts/05_detections_and_clusters.png)

The package detected 1,381 of 1,383 main faces (99.8 %); 2 extreme close-ups
had no detection at `min_score=0.60` (one RetinaFace confidence 0.503, one no
RetinaFace hit). It also returned 25 extra unlabelled detections on 19 images
(old pipeline: 7 extra on 3 images). The grouping bridge stores 1,406
detections, 1,396 eligible after the 3 % box-size filter, 484 clusters (483
with benchmark main faces plus 1 extra-only), 1,382 assigned detections and 24
ungrouped detections (1 labelled main face, 13 eligible extra boxes and 10
tiny extra boxes filtered by the 3 % rule). Benchmark metrics are computed on
the detected main faces matched to the expected box by IoU.

## Source and license

- Source dataset: CelebA in-the-wild identities, Hugging Face
  `Aleksandar/Celeba-Identity-ITW` (3,542 images, 515 identities).
- License: CelebA is for non-commercial research use. The supplied benchmark
  data is anonymized (`subject_XXX`, `face_XXXX.jpg`); real names are not
  included.
- Sampling seed 2026 for identity/image selection; seed 20261220 for filename
  order and anonymized subject mapping. Target mix: 200 identities with 2
  images, 200 with 3 images, 90 with 4–8 images before the face pre-screen.
- Metadata pre-filter: face at least 5 % of image width and height, face area
  ratio 0.01–0.5, centeredness 0.002–2, not marked `Blurry`.

## Artifacts and reproduction

Committed artifacts in this directory:

- `data/manifest.json`, `data/ground_truth.csv`, `data/subjects.csv` — benchmark
  definition and per-file ground truth.
- `data/baseline_old_hdbscan.json`, `data/baseline_old_hdbscan_incremental.json`
  and their `*_outcomes.csv` — old PHP HDBSCAN reference results.
- `data/baseline_smartface_package.json`,
  `data/baseline_smartface_package_outcomes.csv` and
  `data/baseline_smartface_package_run.json` — new package results and run
  metadata (new task IDs 72–77, queue 0, detections/clusters as above).
- `data/false_positive_validation.json` — summary of the 45-image non-face
  false-positive validation (old vs new detector configuration).
- `data/detection_filter_benchmark.json` — offline post-filter detection,
  rejection-reason, timing and offline grouping benchmark on all 1,383 images
  (production integration filter, package 1.5.1).
- `data/offline_post_filter_snapshot.csv` — offline post-filter snapshot with
  1,404 accepted detections and local cluster IDs from the package grouper,
  used to reproduce the post-filter grouping metrics.
- `data/snapshot_old_hdbscan.csv`, `data/snapshot_old_hdbscan_incremental.csv`,
  `data/snapshot_smartface_package.csv` — per-detection snapshots used to
  compute the metrics.
- `charts/*.png` — the charts in this report; `charts/build_charts.py`
  regenerates them from the JSON summaries.
- `scripts/evaluate_grouping.py` — metric computation for the snapshots
  (pairwise precision/recall/F1 with noise as singletons, identity outcomes,
  mixed clusters, extra detection handling).
- `scripts/detection_filter_benchmark.py` — offline reproduction of the
  production detection filter (model-free `--self-test`, `--limit` quick run).
- `scripts/evaluate_wider.py` — WIDER multi-face detection evaluation script.
- `data/extension/` — anonymized extension manifests, ground truth, snapshots,
  outcome CSVs, result JSONs, detection analysis and findings (see
  [Extension benchmark](#extension-benchmark-1806-additional-images-and-four-new-datasets)).
- `charts/08_extension_grouping.png` and `charts/09_extension_detection.png` —
  extension grouping and detection charts, regenerated by `build_charts.py`.

Verify the reported metrics from the included artifacts:

```bash
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_grouping.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/snapshot_smartface_package.csv \
  --json-out /tmp/smartface_result.json \
  --outcomes-csv /tmp/smartface_outcomes.csv
```

The evaluator reads `data/manifest.json` and `data/ground_truth.csv` relative to
its own directory. Compare `/tmp/smartface_result.json` with
`data/baseline_smartface_package.json`.

Run the offline post-filter detection benchmark (needs the local benchmark
images and the package model weights, not the Nextcloud database):

```bash
RECOGNIZE_SMART_FACE_DATA_DIR=~/.local/share/recognize_backend/smart_face \
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/detection_filter_benchmark.py \
  --images /path/to/benchmark/images
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/detection_filter_benchmark.py --self-test
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_grouping.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/offline_post_filter_snapshot.csv \
  --json-out /tmp/post_filter_result.json
```

Regenerate the charts (requires `matplotlib`):

```bash
python3 docs/benchmarks/nextcloud_face_benchmark_2026/charts/build_charts.py
```

Integration, detection settings, grouping bridge configuration and local
restart steps are documented in [`docs/SMART_FACE.md`](../../SMART_FACE.md).
The benchmark images, model weights and original Nextcloud dataset folders stay
outside git.

## Audit of the 25 extra detections

The 1,406 stored detections contain 1,381 main-face matches plus 25 detections
on 19 images that do not match the expected main face (IoU < 0.5). All 25 were
reviewed locally against the benchmark images; no images or embeddings are
published. Per-detection boxes, scores and categories are in
[`data/extra_detections_audit.json`](data/extra_detections_audit.json).

| Category | Count | Notes |
|---|---:|---|
| Additional real faces | 10 | Background people, partial faces at image borders, tiny store-background faces and blurred background faces |
| Depicted faces | 9 | 5 printed faces on a book cover, 1 painting, 1 poster/billboard, 1 T-shirt print, 1 blurry background portrait wall (score 0.618) |
| Duplicate of the main face | 1 | Lower face/neck box overlapping the main face (IoU 0.173, score 0.690) |
| Non-face regions | 5 | 2 border/back-of-head candidates with all five landmarks outside the image, 2 tiny logo/watermark boxes, 1 ear/hair/earring candidate (score 0.881) |

Consequences and open issues:

- Most extras are actual additional human faces or faces depicted in media, not
detector hallucinations on face-free images. Whether printed, painted or
poster faces should become people in Nextcloud is a product-policy decision;
the current pipeline stores them.
- The two non-face border candidates (`face_0352`, `face_0508`) have all five
RetinaFace landmarks outside the decoded image and are rejected by the
landmark-visibility filter added in PR #24. Re-checking all 102 benchmark
border-face images plus the 19 multi-detection images rejected these 2 extra
detections and 0 of the 102 main faces. The snapshot above predates the filter;
the [post-filter offline benchmark](#post-filter-detection-and-grouping-benchmark)
stores 1,404 detections (23 extras) and reproduces the same labelled grouping
metrics.
- The duplicate lower-face box (`face_0438`, detection 3252) and the
ear/hair/earring candidate (`face_0925`, detection 3741) have similar
embeddings and formed extra-only cluster 4504. They did not join any labelled
identity, so labelled pairwise precision and mixed-cluster metrics stay
1.000, but the extra-only cluster is still an unwanted person in the overview.
- 10 of the 25 extras are below the 3 % box-size grouping filter and stay
ungrouped; of the 15 eligible extras, 13 stay ungrouped and 2 form cluster
4504.
- The audit is a single-reviewer visual classification. The background
photo-wall candidate (`face_0109`, score 0.618) is ambiguous between a blurry
real face and a depicted face and is counted under depicted faces.

## Post-filter detection and grouping benchmark

![Post-filter detection and grouping benchmark](charts/07_post_filter_benchmark.png)

An offline rerun of the production pipeline on the same 1,383 images
reproduces the post-filter state without touching the Nextcloud database
(`scripts/detection_filter_benchmark.py`, package 1.5.1, RetinaFace only,
minimum score 0.60, backend/confidence filter, landmark-visibility filter and
box clamping). It runs the images through `lib/classifiers/smart_face.py` and
groups the accepted detections with the package grouper (threshold 0.37,
margin 0.05, `core_min_size=3`, `min_cluster_size=2`, minimum 3 % box size):

| Detection stage | Count |
|---|---:|
| Benchmark images | 1,383 |
| Raw RetinaFace candidates at min 0.60 | 1,406 |
| Rejected by integration filter | 2 (`all_landmarks_outside_image`: `face_0352`, `face_0508`) |
| Accepted detections | 1,404 |
| Main faces matched (IoU >= 0.5) | 1,381 / 1,383 (99.86 %) |
| Missed main faces | 2 (`face_0660`, `face_0806`) |
| Extra detections (unmatched accepted) | 23 on 17 images |
| Images without detection | 2 |
| Boxes clamped / outside `[0, 1]` | 0 / 0 |

Grouping on the 1,404 accepted detections (1,394 eligible after the 3 % box
filter) reproduces the live-snapshot grouping results with 2 fewer extra
detections: 483 clusters with benchmark main faces, 1,380 assigned main
detections, 1 ungrouped, 465 of 475 identities fully intact, 9 split, 1 all
noise, pairwise precision 1.000, recall 0.967, F1 0.983 and 0 mixed clusters.
Labelled identity metrics are identical to the pre-filter snapshot
(`data/baseline_smartface_package.json`); the database total drops from 1,406
to 1,404 detections (25 to 23 extras; the offline snapshot has 484 local
clusters including the extra-only cluster). The offline snapshot
(`data/offline_post_filter_snapshot.csv`) reproduces the same metrics with
`evaluate_grouping.py`.

Timing on this CPU-only host: 1,063 s wall for all 1,383 images with 4 workers
x 2 ONNX Runtime/OpenCV threads (1.30 images/s, mean 3.07 s/image, p50 3.06 s,
p95 3.75 s); grouping itself took 0.10 s. The production ExApp runs in one
process with default thread pools, so this is a reproducible offline reference,
not a latency promise for another machine.

Threshold check on the 21 hard-case images (17 images with extra detections,
2 landmark-rejected border images and the 2 missed main faces): at min 0.60
the subset detects 19/21 main faces and 23 extra detections; at min 0.50 it
detects 20/21 main faces (recovers `face_0660`, score 0.5031) and 24 extra
detections (an additional background candidate on `face_0925`, score 0.5989).
The landmark filter still rejects `face_0352` and `face_0508` at 0.50
(`all_landmarks_outside_image` = 2 at both thresholds), and `face_0806` has no
RetinaFace hit at either threshold. Together with the small-logo false positive
at 0.538 on the non-face validation set, this keeps the production floor at
0.60.

## Extension benchmark: 1,806 additional images and four new datasets

On 2026-12-21 the local Nextcloud library was extended with 1,806 images
(218,998,311 bytes) in the separate folder `Photos/FaceBenchmark-2026-Ext/`.
The original 1,383-image benchmark (`Photos/FaceBenchmark-2026/`), its
manifest, snapshots and baseline results were not modified and remain
reproducible from the artifacts above. The extension has 1,726 grouping
images in four anonymized datasets (712 identities) plus 80 WIDER FACE
multi-face images for detection-only evaluation. All extension images were
processed by the live production ExApp with the PR #24 landmark-visibility
filter (`lib/classifiers/smart_face.py`) and the production grouping bridge,
without resetting the original detections or clusters.

![Extension grouping benchmark](charts/08_extension_grouping.png)

### Dataset composition and protocol

| Dataset | Images | Identities | Size mix | Screening / expected box |
|---|---:|---:|---|---|
| CelebA-ITW remaining | 502 | 407 | 388 existing benchmark identities get 1 extra image each; 19 new identities with 114 images (2–15 images each; 14 singleton new identities dropped) | Historical production InsightFace FacePipeline screen: 1,736 metadata-passing candidates → 1,631 single-face, 105 multi-face rejected, 0 zero-face; score ≥ 0.5, normalized box ≥ 0.03 |
| LFW funneled subset | 544 | 185 | 2: 105 IDs, 3: 49, 4–8: 26, 9–15: 5 | Pool 233 IDs / 724 images → 587 single-face, 135 multi-face rejected, 2 zero-face; kept identities with ≥ 2 passing images; real names replaced by `lfw_subject_XXX` |
| CASIA-WebFace aligned | 400 | 100 | 30 × 2, 30 × 3, 30 × 5, 10 × 10; 112 × 112 PNG | No pre-screen; nominal aligned expected box `(0.185, 0.180, 0.600, 0.795)`, expected score not applicable |
| CFP pose stress | 280 | 20 | 10 frontal + 4 profile images per identity; 2 duplicate file pairs within the same subject in the source | No pre-screen; expected box from 30 fiducials; expected score not applicable |
| WIDER FACE val multi-face | 80 | — (detection only) | 318 annotated faces, 2–8 faces per image (1,256 candidate images available) | Official WIDER val boxes normalized to image size; no identity labels |

The original CelebA and LFW selections used the historical InsightFace screen
(one face passing score ≥ 0.5 and normalized box ≥ 0.03) so the extension
matches the original benchmark's single-main-face protocol. CASIA and CFP were
deliberately not pre-screened: they are pose/resolution stress tests for the
current detector and grouping. WIDER is detection-only because it has no
identity labels. Anonymized manifests, ground truth, selection summary and
snapshots are in [`data/extension/`](data/extension/); the images, embeddings,
real names, dataset build/upload/requeue scripts and original dataset sources
stay local outside git.

### Grouping results

| Benchmark | Images / identities | Detections (main + extra) | Assigned main faces | Identities fully intact | One group + noise | Split | All noise | No detection | Pairwise P / R / F1 | Mixed clusters (faces) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CelebA-ITW remaining | 502 / 407 | 509 (502 + 7) | 502 (100.0 %) | 403 (99.0 %) | 0 | 4 | 0 | 0 | 1.000 / 0.908 / 0.952 | 0 (0) |
| LFW subset | 544 / 185 | 578 (544 + 34) | 542 (99.6 %) | 177 (95.7 %) | 0 | 7 | 1 | 0 | 1.000 / 0.958 / 0.979 | 0 (0) |
| CASIA aligned | 400 / 100 | 364 (339 + 25) | 279 (69.8 %) | 57 (58.2 %) | 13 | 6 | 22 | 2 | 1.000 / 0.743 / 0.852 | 0 (0) |
| CFP pose stress | 280 / 20 | 66 (63 + 3) | 43 (15.4 %) | 3 (16.7 %) | 7 | 2 | 6 | 2 | 0.912 / 0.650 / 0.759 | 1 (5) |
| **Combined extension** | **1,726 / 712** | **1,517 (1,448 + 69)** | **1,366 (79.1 %)** | **640 (90.4 %)** | **20** | **19** | **29** | **4** | **0.985 / 0.856 / 0.916** | **4 (21)** |
| Extended CelebA (original + remaining) | 1,885 / 494 | 1,915 (1,883 + 32) | 1,883 (99.9 %) | 459 (92.9 %) | 0 | 35 | 0 | 0 | 1.000 / 0.936 / 0.967 | 0 (0) |
| Original benchmark, post-extension snapshot | 1,383 / 475 | 1,406 (1,381 + 25) | 1,381 (99.9 %) | 444 (93.5 %) | 0 | 31 | 0 | 0 | 1.000 / 0.938 / 0.968 | 0 (0) |

Conventions (same evaluator as the original benchmark):

- **Assigned main faces** is assigned main detections / all images in that
  benchmark (chart convention); among detected main faces it is 279/339 =
  82.3 % for CASIA, 43/63 = 68.3 % for CFP and 1,366/1,448 = 94.3 % for the
  combined extension. Extra detections are excluded from labelled metrics.
- **Fully intact / one group + noise / split / all noise** rates use detected
  identities as denominator (`identities_detected`); over all identities the
  fully-intact rates are 57/100 = 57.0 % (CASIA), 3/20 = 15.0 % (CFP) and
  640/712 = 89.9 % (combined extension). "One group + noise" means all assigned
  detected faces of an identity are in one cluster, but at least one detected
  face is ungrouped/noise.
- **Original benchmark, post-extension snapshot** filters the live post-run
  snapshot to the original 1,383 files; those files were not re-detected with
  the PR #24 filter, so their 1,406 stored detections are unchanged. See
  [Extended library behavior](#extended-library-behavior-and-mixed-clusters)
  for the comparison with the 2026-12-20 baseline.
- For the original 2 extreme close-ups with no detection, `images_without_detection`
  is 2 in both the extended CelebA and original post-extension rows; all 494
  and 475 identities respectively still have at least one detected image.

Key findings:

- **CelebA remaining** is clean: 502/502 main faces and all 407 identities
  detected, 403/407 identities (99.0 %) fully intact, 4 split, 0 ungrouped, 0
  mixed clusters, pairwise precision 1.000. All 388 single-image extras of
  existing identities joined their cluster intact; the 4 splits are all in
  the new 4–8-image bucket (`celeb_subject_476`, `_477`, `_479`, `_483`).
- **LFW subset** is also clean (pairwise F1 0.979, 0 mixed clusters) with 7
  splits in the 4–8 bucket and 1 all-noise identity (`lfw_subject_014`, 2
  images; both its detections are the 2 ungrouped detections). RetinaFace
  stored 34 extra detections on 30 LFW images despite the single-face
  pre-screen.
- **CASIA aligned** is the main grouping stress test: only 57 of 98 detected
  identities are fully intact (58.2 %), 13 have one group plus noise, 6 split
  (`casia_subject_018`, `_041`, `_050`, `_069`, `_073`, `_085`), 22 are all
  noise and 2 have no detection (`casia_subject_019`, `_099`); 60 of 339
  detected main faces stay ungrouped. Precision stays 1.000 (0 mixed
  clusters); recall is 0.743. The low-resolution 112 × 112 aligned crops are
  much harder for both detection and clustering than the high-resolution
  original benchmark.
- **CFP pose stress** exposes both detection and grouping limits: only 63 of
  280 images have a main-face detection, 2 identities have no detection and
  6 are all noise; 3 of 18 detected identities are fully intact and 7 have
  one group plus noise. Pairwise recall is 0.650 and precision 0.912 because
  of one mixed cluster (see below).
- **Combined extension** reaches pairwise precision 0.985, recall 0.856 and
  F1 0.916; 640 of 708 detected identities are fully intact (90.4 %), 19
  split, 29 all noise, 4 no detection. All 4 mixed clusters (21 main faces)
  involve CFP/CASIA, not LFW or CelebA-remaining alone.

### Detection and WIDER multi-face results

![Extension detection and WIDER stress test](charts/09_extension_detection.png)

| Dataset | Images | Main face matched (IoU ≥ 0.5) | Images without detection | Extra detections | Mean best IoU | Detector notes |
|---|---:|---:|---:|---:|---:|---|
| CelebA-ITW remaining | 502 | 502 (100.0 %) | 0 | 7 | 0.931 | Extra detections on 6 images; expected boxes match production screen |
| LFW subset | 544 | 544 (100.0 %) | 0 | 34 | 0.923 | Extra detections on 30 images (background/second faces despite screen) |
| CASIA-WebFace aligned | 400 | 326 (81.5 %) | 61 (15.3 %) | 38 | 0.791 | 339 images have detection; 13 detected images have best box below 0.5 vs nominal box; miss `casia_subject_019`/`_099` entirely |
| CFP pose stress | 280 | 27 (9.6 %) | 217 (77.5 %) | 39 | 0.644 | Fiducial box is tighter than detector crops, so IoU ≥ 0.5 is conservative; frontal any-detection 31/200 = 15.5 %, profile 32/80 = 40.0 %; frontal IoU ≥ 0.5 5/200 = 2.5 %, profile 22/80 = 27.5 % |
| Combined extension | 1,726 | 1,399 (81.1 %) | 278 (16.1 %) | 118 | 0.890 | Main-face misses concentrated in CFP (217) and CASIA (61); 0 boxes outside `[0, 1]` |

**WIDER FACE validation subset (detection only):** 80 images, 318 annotated
faces (2–8 per image), 287 stored detections. Matching at IoU ≥ 0.5 gives 279
true positives, 8 unmatched detections and 39 missed annotated faces:
precision 0.972, all-face recall 0.877, F1 0.922. The grouping bridge ignores
boxes below 3 % normalized width/height; among the 234 annotated faces at or
above 3 %, 224 are matched (recall 0.957) and 10 are missed (the other 29
missed faces are below 3 %). 79/80 images have at least one detection. 19
WIDER detections were assigned to clusters: 10 joined the low-quality mixed
cluster 9485, 1 joined a cluster that also contains four labelled main faces
(identity correctness unknown), and 8 form three WIDER-only clusters. WIDER
has no identity labels, so it is excluded from grouping metrics.

**CFP frontal vs profile detail:** the 280 CFP images comprise 200 frontal and
80 profile images. Frontal: 32 detections on 31 images (15.5 % any detection),
5 main faces matched to fiducial box (2.5 %), 169 images without detection.
Profile: 34 detections on 32 images (40.0 % any detection), 22 main faces
matched (27.5 %), 48 images without detection. Expected fiducial boxes cover
the face landmarks/contour and are smaller than RetinaFace's crop boxes, so
many detected faces miss the 0.5 IoU threshold against that box; this makes
the fiducial IoU recall conservative, but the overall low detection rate
still shows pose-hard CFP images are a real miss source.

### Outcomes by identity size (extension)

| Benchmark / bucket | Identities | Fully intact | One group + noise | Split | All noise | No detection |
|---|---:|---:|---:|---:|---:|---:|
| CelebA remaining, 1 (existing-identity extras) | 388 | 388 | 0 | 0 | 0 | 0 |
| CelebA remaining, new 2–3 | 5 | 5 | 0 | 0 | 0 | 0 |
| CelebA remaining, new 4–8 | 10 | 6 | 0 | 4 | 0 | 0 |
| CelebA remaining, new 9–15 | 4 | 4 | 0 | 0 | 0 | 0 |
| LFW, 2 | 105 | 104 | 0 | 0 | 1 | 0 |
| LFW, 3 | 49 | 49 | 0 | 0 | 0 | 0 |
| LFW, 4–8 | 26 | 19 | 0 | 7 | 0 | 0 |
| LFW, 9–15 | 5 | 5 | 0 | 0 | 0 | 0 |
| CASIA, 2 | 30 | 12 | 0 | 0 | 16 | 2 |
| CASIA, 3 | 30 | 23 | 2 | 0 | 5 | 0 |
| CASIA, 4–8 | 30 | 18 | 9 | 2 | 1 | 0 |
| CASIA, 9–15 | 10 | 4 | 2 | 4 | 0 | 0 |
| CFP, 9–15 (all 20 IDs have 14 images) | 20 | 3 | 7 | 2 | 6 | 2 |
| Extended CelebA, 2 | 22 | 22 | 0 | 0 | 0 | 0 |
| Extended CelebA, 3 | 207 | 207 | 0 | 0 | 0 | 0 |
| Extended CelebA, 4–8 | 258 | 224 | 0 | 34 | 0 | 0 |
| Extended CelebA, 9–15 | 7 | 6 | 0 | 1 | 0 | 0 |
| Original post-extension, 2 | 200 | 200 | 0 | 0 | 0 | 0 |
| Original post-extension, 3 | 190 | 169 | 0 | 21 | 0 | 0 |
| Original post-extension, 4–8 | 85 | 75 | 0 | 10 | 0 | 0 |

Combined extension buckets (712 identities, 20 one-group-plus-noise): size 1
(388, 388 intact), size 2 (137: 118 intact, 17 all noise, 2 no detection), size
3 (82: 75 intact, 2 one group + noise, 5 all noise), size 4–8 (66: 43 intact,
9 one group + noise, 13 split, 1 all noise), size 9–15 (39: 16 intact, 9 one
group + noise, 6 split, 6 all noise, 2 no detection).

### Extended library behavior and mixed clusters

Expanding the original library by 502 CelebA images changed grouping on the
original 1,383 files even though their stored detections did not change. The
live post-extension snapshot has 444/475 original identities fully intact
(93.5 %) versus 465/475 (97.9 %) in the saved 2026-12-20 baseline; split
identities rose from 9 to 31, pairwise F1 on the original subset moved from
0.983 to 0.968, and pairwise precision stayed 1.000 with 0 mixed clusters.
28 original identities changed outcome (`data/extension/original_post_changes.csv`):
24 previously intact identities became split, 2 previously split identities
became intact (`subject_204`, `subject_361`), `subject_119` went from
all-noise to intact, and `subject_250` stayed split with 2 → 3 clusters. The
main shift is in the 3-image bucket (21 splits vs 0 in the baseline), because
388 existing identities received one additional image and the grouping bridge
runs on the full admin library. This is an observed library-growth drift, not
a change to the archived original baseline; it is worth following up with a
grouping-stability/incremental test.

The 4 mixed clusters in the combined extension benchmark are:

| Cluster | Labelled main faces | Identities | Composition / interpretation |
|---|---:|---:|---|
| 9485 | 6 | 5 | Low-quality/extra-detection cluster: 5 CFP main faces from 4 CFP identities + 1 CASIA main face (`casia_subject_072`). In the full admin library it has 38 detections: these 6 labelled main faces + 32 extra/unlabelled detections from CASIA (7), LFW (10), CFP (2), CelebA-remaining (1), original benchmark extras (2) and WIDER (10). Causes CFP's only mixed cluster (5 of 43 assigned CFP faces = 11.6 %) and contributes 6 faces to extension mixed clusters. |
| 9490 | 8 | 2 | `casia_subject_006` (7 faces) + one CelebA-remaining face (`subject_403`) |
| 9545 | 4 | 2 | `casia_subject_092` (3 faces) + one CelebA-remaining face (`subject_376`) |
| 9543 | 3 | 2 | `casia_subject_046` (2 faces) + one CelebA-remaining face (`subject_100`) |

Cluster 9485 shows that low-quality/extreme detections can form a mixed
"garbage" cluster that pulls in a few labelled main faces; the grouping bridge
currently has a box-size filter (≥ 3 %) but no detection-quality/confidence
filter for grouping. The other three mixed clusters pair a CASIA identity with
a single CelebA-remaining image. Because CASIA-WebFace and CelebA-ITW both
contain public figures and the anonymized identity namespaces are independent,
these three clusters could be the same real person in two datasets or wrong
merges; no cross-dataset ground truth exists to decide. Within each dataset
alone, precision is 1.000 for CASIA, LFW and both CelebA evaluations; only CFP
has a within-dataset mixed cluster (9485).

### Run, database state and reproduction

Upload, requeue and snapshot export were local scripts outside git. All 1,806
images uploaded via WebDAV (0 failures; 32.2 s); the filecache confirmed 1,806
extension files (218,998,311 bytes). Only the extension files were requeued as
face tasks (`ClassifyFacesJob`); existing original detections and clusters were
not reset, and extension image-classification tasks were removed to avoid CPU
contention. Eight face tasks (IDs 78, 79, 82–87) finished with status 3 and no
error; queue 0; wall time 2,203.3 s (~36.7 min; task durations 285, 469, 343,
433, 275, 165, 174 and 14 s). One transient grouping bridge DB poll conflict
(`Record has changed since last read ...`) was logged and recovered on retry.
Final live database state after the run: 3,210 stored detections (1,406
original + 1,804 extension), 2,793 assigned (`cluster_id > 0`), 417 ungrouped
(`cluster_id = -1`), 813 clusters, 0 pending face queue rows; `Photos/FaceBenchmark-2026/`
has 1,383 files and `Photos/FaceBenchmark-2026-Ext/` has 1,806 files.

Verify the extension metrics from the committed artifacts:

```bash
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_grouping.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/snapshots/celeb.csv \
  --manifest docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/celeb_manifest.json \
  --json-out /tmp/ext_celeb.json
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_grouping.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/snapshots/ext_grouping.csv \
  --manifest docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/manifest.json \
  --json-out /tmp/ext_grouping.json
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_grouping.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/snapshots/celeb_extended.csv \
  --manifest docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/celeb_combined_manifest.json \
  --json-out /tmp/ext_celeb_extended.json
python3 docs/benchmarks/nextcloud_face_benchmark_2026/scripts/evaluate_wider.py \
  docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/snapshots/wider.csv \
  --manifest docs/benchmarks/nextcloud_face_benchmark_2026/data/extension/wider_manifest.json \
  --json-out /tmp/ext_wider.json
```

Use the same pattern for `lfw.csv`/`lfw_manifest.json`,
`casia.csv`/`casia_manifest.json`, `cfp.csv`/`cfp_manifest.json` and
`original_post.csv` with the original `data/manifest.json`. Committed
extension artifacts: manifests and ground truth at the top of
`data/extension/`, results (`celeb.json`, `lfw.json`, `casia.json`, `cfp.json`,
`ext_grouping.json`, `celeb_extended.json`, `original_post.json`, `wider.json`),
`detection_analysis.json`, `findings.json`, `run_summary.json`,
`selection_summary.json`, per-detection snapshots under `snapshots/`,
per-subject outcomes under `outcomes/`, and `original_post_changes.csv`.

Extension limitations:

- The images are local research datasets (CelebA-ITW, LFW funneled, CASIA-WebFace
aligned and CFP); only anonymized files, manifests and aggregate results are
published. The original benchmark's 45-image non-face validation and Docker/GPU
checks were not repeated for the extension.
- No cross-dataset identity labels exist. Public-figure overlap between CASIA and
CelebA-remaining cannot be verified; three mixed clusters may be genuine
same-person links rather than errors.
- CASIA uses a nominal aligned box estimated from a small local sample (not
per-image ground truth) and 112 × 112 crops; 13 detected images have best IoU
below 0.5 against that box, and missing detections dominate the lower recall.
- CFP expected boxes come from 30 fiducials and are tighter than detector crop
boxes, so IoU ≥ 0.5 undercounts matching detections; even so, frontal/profile
any-detection rates of 15.5 % / 40.0 % show pose-hard misses. Two image pairs
are duplicate files within the same CFP subject in the source dataset
(`cfp_0059`/`cfp_0141`, `cfp_0140`/`cfp_0162`).
- WIDER has no identity ground truth; its 19 cluster-assigned detections are
not identity-verified. The extension run is CPU-only on 2026-12-21; Docker and
GPU validation were not part of this benchmark.

## Fair comparison notes and limitations

- The extension results (2026-12-21) are a separate, larger live-library benchmark; the archived original 1,383-image snapshots and metrics in this document stay unchanged. See [Extension benchmark](#extension-benchmark-1806-additional-images-and-four-new-datasets).
- The same 1,383 images and `ground_truth.csv` are used for old and new runs.
  Metrics follow the project convention in `evaluation/metrics/clustering.py`:
  ungrouped faces count as singletons, so noise lowers recall but not precision.
- The new run changes both detection/embeddings and grouping, so this is an
  end-to-end system comparison, not a grouping-only ablation. The old and new
  pipelines use different models (`InsightFace` production pipeline vs package
  `Buffalo_L` via DeepFace) and the new system adds the package grouping bridge.
- The benchmark is pre-screened for one main face per image and is not an
  official LFW/CFP protocol. It is designed to measure small-group completeness,
  splits and false merges on a realistic local library.
- The new run's 25 extra detections on 19 images are stored in Nextcloud but
  excluded from labelled identity metrics; one extra-only cluster exists in the
  live database (484 total vs 483 main-face clusters). The audit above
  classifies them as 10 additional real faces, 9 depicted faces, 1 duplicate
  of the main face and 5 non-face regions; the 2 border non-face candidates
  are rejected by the PR #24 landmark filter. The run misses 2 of
  1,383 main faces at `min_score=0.60` (extreme close-ups); the old fallback
  chain detected them but caused the non-face false positives documented above.
- Values in this report are from the local CPU-only run on 2026-12-20. The
  Docker image build and a GPU run were not part of this benchmark.
