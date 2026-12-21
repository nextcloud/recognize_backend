<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Nextcloud face-grouping benchmark 2026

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

## Fair comparison notes and limitations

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
