<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Nextcloud face-grouping benchmark 2026

Local Nextcloud benchmark comparing the old Recognize PHP HDBSCAN grouping with
the `smart-face-recognition` production integration (package 1.5.0, model
`Buffalo_L`, active `maximum_accuracy` profile, tiling disabled).

**Benchmark:** 1,383 high-resolution images, 475 anonymized identities
(`subject_001` ... `subject_475`), 1,620 true same-identity image pairs.

**Result:** ungrouped main faces dropped from 82.9 % to 0.0 %, identities fully
intact rose from 8.6 % to 98.1 %, and pairwise F1 rose from 0.529 to 0.983 with
pairwise precision 1.000 and 0 mixed clusters.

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
| New `smart-face-recognition` | Package 1.5.0, `FaceService`, `Buffalo_L`, `maximum_accuracy`, `tiling="off"` | Package `group_embeddings_staged`, threshold 0.37, margin 0.05, `core_min_size=3`, `min_cluster_size=2`, minimum box size 0.03 |

The old snapshots are the saved reference states of the old PHP HDBSCAN system
(`data/snapshot_old_hdbscan.csv` and
`data/snapshot_old_hdbscan_incremental.csv`). For the new run the live Nextcloud
state was reset and requeued through Recognize (`data/baseline_smartface_package_run.json`:
tasks 66–71 finished, face queue 0); the grouping bridge wrote the clusters
directly into the Recognize tables. The old Recognize PHP clustering entry
points are patched to no-ops so they cannot overwrite the new groups (see
[`docs/SMART_FACE.md`](../../SMART_FACE.md)).

## Overall comparison

| Metric | Old HDBSCAN single pass | Old HDBSCAN automatic upload | New smart-face-recognition |
|---|---:|---:|---:|
| Images / identities | 1,383 / 475 | 1,383 / 475 | 1,383 / 475 |
| Stored detections | 1,390 (1,383 main + 7 extra) | 1,390 (1,383 main + 7 extra) | 1,410 (1,383 main + 27 extra) |
| Groups with benchmark main faces | 41 | 50 | **484** |
| Assigned main faces | 236 / 1,383 (17.1 %) | 272 / 1,383 (19.7 %) | **1,383 / 1,383 (100.0 %)** |
| Ungrouped main faces | **1,147 / 1,383 (82.9 %)** | **1,111 / 1,383 (80.3 %)** | **0 / 1,383 (0.0 %)** |
| Identities fully intact | **41 / 475 (8.6 %)** | **50 / 475 (10.5 %)** | **466 / 475 (98.1 %)** |
| Identities all noise | **434 / 475 (91.4 %)** | **425 / 475 (89.5 %)** | **0 / 475 (0.0 %)** |
| Identities split into 2+ groups | 0 / 475 (0.0 %) | 0 / 475 (0.0 %) | 9 / 475 (1.9 %) |
| Pairwise precision (noise as singletons) | 1.000 | 1.000 | **1.000** |
| Pairwise recall (noise as singletons) | **0.359** | **0.393** | **0.967** |
| Pairwise F1 | **0.529** | **0.564** | **0.983** |
| Mixed clusters (faces) | 0 (0) | 0 (0) | **0 (0)** |

Key points:

- The old system has perfect precision (no wrong merges) but is extremely
  conservative: it leaves 82.9 % of main faces and 91.4 % of identities
  ungrouped in the single-pass reference.
- The new system assigns every benchmark main face and keeps 466 of 475
  identities intact, with 0 false merges and 0 mixed clusters.
- The 9 split identities are all in the 4–8-photo bucket; 76 of 85 identities
  there are still fully intact and all 413 faces in that bucket are assigned.
- The new run found 27 extra unlabelled detections on 20 images (old: 7 on 3
  images). Extra detections are matched separately and excluded from the
  labelled identity metrics; the bridge filters boxes below 3 % normalized
  width or height. The live database has 486 clusters: 484 with benchmark main
  faces plus 2 extra-only clusters.
- The new run took about 31 minutes of CPU time across six face tasks (task
  durations 397, 305, 290, 422, 354 and 116 s). The old system's grouping
  runtime is not directly comparable because its clustering runs in a separate
  PHP job.

Full error-rate percentages are in [`ERROR_RATES.md`](ERROR_RATES.md).

## Outcomes by identity size

![Grouping outcomes by identity size](charts/02_identity_size_outcomes.png)

| Identity size | System | Identities | Faces | Assigned faces | Fully intact | Split into 2+ groups | All noise |
|---|---|---:|---:|---:|---:|---:|---:|
| 2 images | Old single pass | 200 | 400 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 200 (100.0 %) |
| 2 images | Old automatic | 200 | 400 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 200 (100.0 %) |
| 2 images | New smart-face | 200 | 400 | 400 (100.0 %) | 200 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 3 images | Old single pass | 190 | 570 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 190 (100.0 %) |
| 3 images | Old automatic | 190 | 570 | 0 (0.0 %) | 0 (0.0 %) | 0 (0.0 %) | 190 (100.0 %) |
| 3 images | New smart-face | 190 | 570 | 570 (100.0 %) | 190 (100.0 %) | 0 (0.0 %) | 0 (0.0 %) |
| 4–8 images | Old single pass | 85 | 413 | 236 (57.1 %) | 41 (48.2 %) | 0 (0.0 %) | 44 (51.8 %) |
| 4–8 images | Old automatic | 85 | 413 | 272 (65.9 %) | 50 (58.8 %) | 0 (0.0 %) | 35 (41.2 %) |
| 4–8 images | New smart-face | 85 | 413 | 413 (100.0 %) | 76 (89.4 %) | 9 (10.6 %) | 0 (0.0 %) |
| **Total** | **Old single pass** | **475** | **1,383** | **236 (17.1 %)** | **41 (8.6 %)** | **0 (0.0 %)** | **434 (91.4 %)** |
| **Total** | **Old automatic** | **475** | **1,383** | **272 (19.7 %)** | **50 (10.5 %)** | **0 (0.0 %)** | **425 (89.5 %)** |
| **Total** | **New smart-face** | **475** | **1,383** | **1,383 (100.0 %)** | **466 (98.1 %)** | **9 (1.9 %)** | **0 (0.0 %)** |

Old cluster sizes: single pass has only 5 faces × 23, 6 × 9, 7 × 5, 8 × 4;
automatic upload has 4 faces × 9, 5 × 23, 6 × 9, 7 × 5, 8 × 4. The new run
produces cluster sizes 2 faces × 213, 3 × 194, 4 × 38, 5 × 22, 6 × 9, 7 × 5,
8 × 3 (`data/baseline_smartface_package.json`).

## Pairwise quality

![Pairwise grouping quality](charts/03_pairwise_quality.png)

There are 1,620 true same-identity pairs. The old single pass keeps 582 pairs
and loses 1,038; the old automatic upload keeps 636 and loses 984; the new
pipeline keeps 1,567 and loses 53. All three runs have 0 false-positive pairs
(wrongly merged different-identity pairs), so pairwise precision is 1.000 in
every case. The 53 lost pairs come from the 9 split identities.

## Cluster sizes

![Cluster size distribution](charts/04_cluster_size_distribution.png)

The old HDBSCAN cannot form clusters smaller than 4–5 faces on this library
size. The new grouping creates 213 two-face clusters and 194 three-face
clusters, matching the 200 two-photo and 190 three-photo identities.

## Detections and clusters

![Stored detections and clusters](charts/05_detections_and_clusters.png)

The package detected all 1,383 main faces. It also returned 27 extra unlabelled
detections on 20 images (old pipeline: 7 extra on 3 images). The grouping
bridge stores 1,410 detections, 1,400 eligible after the 3 % box-size filter,
486 clusters, 1,387 assigned detections and 23 ungrouped detections (10 tiny
boxes filtered plus 13 eligible detections not clustered). Benchmark metrics are
computed on the 1,383 main faces matched to the expected box by IoU.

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
  metadata (task IDs 66–71, queue 0, 1,410 detections, 486 clusters).
- `data/snapshot_old_hdbscan.csv`, `data/snapshot_old_hdbscan_incremental.csv`,
  `data/snapshot_smartface_package.csv` — per-detection snapshots used to
  compute the metrics.
- `charts/*.png` — the five charts in this report; `charts/build_charts.py`
  regenerates them from the JSON summaries.
- `scripts/evaluate_grouping.py` — metric computation for the snapshots
  (pairwise precision/recall/F1 with noise as singletons, identity outcomes,
  mixed clusters, extra detection handling).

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

Regenerate the charts (requires `matplotlib`):

```bash
python3 docs/benchmarks/nextcloud_face_benchmark_2026/charts/build_charts.py
```

Integration, detection settings, grouping bridge configuration and local
restart steps are documented in [`docs/SMART_FACE.md`](../../SMART_FACE.md).
The benchmark images, model weights and original Nextcloud dataset folders stay
outside git.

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
- The new run's 27 extra detections on 20 images are stored in Nextcloud but
  excluded from labelled identity metrics; two extra-only clusters exist in the
  live database (486 total vs 484 main-face clusters).
- Values in this report are from the local CPU-only run on 2026-12-20. The
  Docker image build and a GPU run were not part of this benchmark.
