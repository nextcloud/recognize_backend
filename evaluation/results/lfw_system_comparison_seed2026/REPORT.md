# Head-to-head face system comparison: `lfw_system_comparison_seed2026`

- Generated (UTC): 2026-12-19T18:30:55.990425+00:00
- Dataset: LFW people retrieval sample (full-frame 250x250) (300 images, 62 identities, seed 2026)
- Threshold for TAR/FAR: 0.4
- Scope: diagnostic on the same 300-image sample; not a guarantee for other collections.

## Executive summary

- **Detection / embedding:** `recognize_backend` embeds 296/300 images (98.7%), `SchBenedikt/face` embeds 300/300 (100.0%).
- **Retrieval Top-1:** current 98.99% vs. new 98.00%; verification AUC 0.9914 vs. 0.9844; EER 1.95% vs. 3.62%.
- **Grouping (end-to-end):** current keeps 54/62 identities in exactly one group (no ungrouped faces); new keeps 56/62.
- **Unclustered / noise:** current has 15 faces (5.07%); new has 0 (0.00%).
- **False-merge clusters:** current 1, new 1.
- **Grouping-only change (current embeddings + SchBenedikt/face hybrid grouper):** pairwise F1 0.9560 → 0.9857, intact identities 54 → 59, noise 15 → 0.

## 1. Exact detection and embedding comparison

### 1.1 End-to-end on the same 300-image sample

| System | Images embedded | Coverage | No face | Multiple faces | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER-Threshold | TAR@0.4 | FAR@0.4 | TAR@FAR1% | TAR@FAR0.1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296/300 | 98.7% | 4 | 46 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 0.1318 | 97.87% | 0.012% | 98.05% | 98.05% |
| SchBenedikt/face | 300/300 | 100.0% | 0 | 56 | 98.00% | 98.33% | 0.9823 | 0.9632 | 0.9844 | 0.9614 | 3.62% | 0.1160 | 85.17% | 0.005% | 96.21% | 95.69% |

### 1.2 Common embedded images only (isolates embedding quality)

Both systems embedded the same 296 images together (564 same-identity pairs, 43096 different-identity pairs).

| System | Images | Retrieval Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | TAR@0.4 | FAR@0.4 | TAR@FAR1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 97.87% | 0.012% | 98.05% |
| SchBenedikt/face | 296 | 97.97% | 98.31% | 0.9820 | 0.9627 | 0.9845 | 0.9620 | 3.55% | 85.64% | 0.005% | 96.28% |

Charts:

![System metric comparison](system_metric_comparison.png)

![Verification comparison](verification_comparison.png)

## 2. Grouping: current groups vs. new groups

Current = `recognize_backend` embeddings + PHP HDBSCAN from Nextcloud Recognize (min_cluster_separation=0.7, max_edge_length=1.0). New = `SchBenedikt/face` embeddings + hybrid grouper (threshold=0.35, margin=0.04, core_min_size=3). The two cross-combinations and the common image subset are also listed.

| Configuration | Scope | Points | Clusters | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intact identities | Clean intact (no false merge) | Split into 2+ groups | With ungrouped faces | False-merge clusters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend current (PHP HDBSCAN 0.7/1.0) | end_to_end | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face current (Hybrid grouper 0.35/0.04) | end_to_end | 300 | 67 | 0.00% | 0.9911 | 0.9586 | 0.9746 | 0.9810 | 0.9743 | 56/62 | 55/62 | 6 | 0 | 1 |
| recognize_backend embeddings + SchBenedikt/face hybrid grouper | end_to_end | 296 | 64 | 0.00% | 0.9910 | 0.9805 | 0.9857 | 0.9892 | 0.9856 | 59/62 | 58/62 | 3 | 0 | 1 |
| SchBenedikt/face embeddings + PHP HDBSCAN 0.7/1.0 | end_to_end | 300 | 39 | 43.33% | 1.0000 | 0.5052 | 0.6712 | 0.7542 | 0.6684 | 21/62 | 21/62 | 0 | 41 | 0 |
| recognize_backend current (common image subset) | common_subset | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face current (common image subset) | common_subset | 296 | 67 | 0.00% | 0.9908 | 0.9592 | 0.9748 | 0.9810 | 0.9745 | 56/62 | 55/62 | 6 | 0 | 1 |

![Grouping outcomes](grouping_outcome_comparison.png)

![Clustering metric comparison](clustering_metric_comparison.png)

## 3. Failure case: same person → multiple groups / ungrouped faces

The following tables and charts name the exact identities where one person was spread across multiple detected groups or not grouped at all (noise). Columns: `groups` = number of groups excluding noise; `grouping` = group sizes plus `noise:n`; `intact` = all faces in exactly one group and no noise.

| Identity | Faces | current: groups | current: noise | current: grouping | new: groups | new: noise | new: grouping | current intact? | new intact? |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Jennifer Capriati | 5 | 0 | 5 | noise:5 | 1 | 0 | 5 | no | yes |
| George W Bush | 5 | 2 | 0 | 4 + 1 | 1 | 0 | 5 | no | yes |
| Arnold Schwarzenegger | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Jeremy Greenstock | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Serena Williams | 5 | 1 | 1 | 4 + noise:1 | 1 | 0 | 5 | no | yes |
| Winona Ryder | 5 | 0 | 4 | noise:4 | 2 | 0 | 4 + 1 | no | no |
| Jennifer Aniston | 5 | 1 | 2 | 3 + noise:2 | 2 | 0 | 4 + 1 | no | no |
| Mahmoud Abbas | 5 | 1 | 1 | 4 + noise:1 | 2 | 0 | 4 + 1 | no | no |
| Colin Powell | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |
| David Beckham | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |
| Megawati Sukarnoputri | 5 | 1 | 0 | 5 | 2 | 0 | 4 + 1 | yes | no |

![Worst identity grouping examples](identity_grouping_examples.png)

The full per-identity list for all configurations is in `per_identity_grouping_diagnostics.csv`.

## 4. Threshold sensitivity of the hybrid grouper

Exploratory (not intended for tuning on this sample): variants of the SchBenedikt/face hybrid grouper at different `threshold` values on both embedding sets. Shows whether the improvement depends on one single threshold.

| Embeddings | Threshold | Clusters | Noise | Pairwise F1 | BCubed F1 | ARI | Intact identities | Split into 2+ groups | With ungrouped faces |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend embeddings | 0.25 | 63 | 0.00% | 0.9685 | 0.9817 | 0.9681 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.30 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.35 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.40 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.45 | 64 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.50 | 65 | 0.00% | 0.9821 | 0.9865 | 0.9819 | 58 | 4 | 0 |
| recognize_backend embeddings | 0.55 | 66 | 0.00% | 0.9803 | 0.9848 | 0.9800 | 58 | 4 | 0 |
| SchBenedikt/face embeddings | 0.25 | 65 | 0.00% | 0.9416 | 0.9664 | 0.9408 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.30 | 66 | 0.00% | 0.9578 | 0.9738 | 0.9572 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.35 | 67 | 0.00% | 0.9746 | 0.9810 | 0.9743 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.40 | 71 | 0.00% | 0.9581 | 0.9686 | 0.9576 | 52 | 10 | 0 |
| SchBenedikt/face embeddings | 0.45 | 83 | 0.00% | 0.9289 | 0.9459 | 0.9280 | 47 | 15 | 0 |
| SchBenedikt/face embeddings | 0.50 | 89 | 0.00% | 0.9118 | 0.9326 | 0.9108 | 44 | 18 | 0 |
| SchBenedikt/face embeddings | 0.55 | 116 | 0.00% | 0.8187 | 0.8634 | 0.8168 | 32 | 30 | 0 |

## 4b. Tight crops vs. padding: the largest detection gap

Tight crops (125×94 LFW crops or CFP profile images) almost completely fail SCRFD detection without a border. A 64 px border is not active in production yet, but shows the potential. Rows with `diagnostic_only=yes` are explicitly diagnostic, not a production setting.

| Variant | Images embedded | Coverage | Retrieval Top-1 | AUC | EER | Diagnostic only? |
| --- | --- | --- | --- | --- | --- | --- |
| LFW full frame 250×250 (current, production) | 296/300 | 98.7% | 98.99% | 0.9914 | 1.95% | no |
| LFW tight crop 125×94, no border | 1/300 | 0.3% | n/a | n/a | n/a | no |
| LFW tight crop + 64 px border | 300/300 | 100.0% | 99.67% | 0.9962 | 0.69% | yes |
| CFP-FP profile images, no border | 137/1699 | 8.1% | n/a | n/a | n/a | no |
| CFP-FP profile images + 64 px border | 1620/1699 | 95.4% | n/a | 0.9990 | 0.88% | yes |

![Detection coverage by framing](detection_framing_comparison.png)

## 5. Concrete improvement tips (with measured effect)

### Tip 1: Replace or extend the Nextcloud Recognize grouping algorithm with the hybrid grouper

On the same `recognize_backend` embeddings, the SchBenedikt/face hybrid grouper (0.35/0.04/core_min_size=3) improves pairwise F1 from 0.9560 → 0.9857 and BCubed F1 from 0.9663 → 0.9892; the number of intact identities rises from 54 to 59, while noise falls from 15 to 0. False-merge clusters stay at 1 → 1. In detail, the hybrid grouper clusters all faces without noise, uses a centroid margin against ambiguity and a core-refinement stage against bridge faces. In the app this can be implemented as an alternative grouping implementation with the same review mechanisms; thresholds depend on the model (Buffalo_L 0.35, ArcFace 0.55).

### Tip 2: Evaluate a pipeline/model switch to SchBenedikt/face (or adopt its detector/alignment advantages)

End-to-end, SchBenedikt/face embeds 300/300 images versus 296/300 for `recognize_backend`. Retrieval Top-1: 98.99% vs. 98.00%; verification AUC: 0.9914 vs. 0.9844; EER: 1.95% vs. 3.62%. On the common image subset (296 images) the comparison is fair: AUC 0.9914 vs. 0.9845, EER 1.95% vs. 3.55%. The switch helps a lot with grouping (see above); for embedding quality on LFW the difference is smaller. Therefore the grouping change is the first priority; a detector/alignment switch makes sense when image coverage should also improve.

### Tip 3: Add a neutral border/letterbox before detection for tight image crops

Tight image crops are the largest coverage gap. LFW crop 125×94: without border 1/300 (0.3%), with 64 px border 300/300 (100.0%), with Top-1 99.67% and AUC 0.9962 (border diagnostic only). CFP-FP: without border 137/1699 (8.1%), with 64 px border 1620/1699 (95.4%), AUC 0.9990, EER 0.88%. Tip: check an aspect-preserving letterbox or neutral border before SCRFD for very tightly cropped uploads. Expected effect: nearly complete detection instead of a total failure on tight crops, without changing the model or threshold.

### Tip 4: Do not use incremental/batch grouping as the only quality source

The existing batch/incremental emulation of the Recognize app on the 300-image LFW sample falls over 3 batches from pairwise F1 0.8302 (batch 1) to 0.4571 (batch 3) and noise to 64.5% (final). Cause in the harness: reference sampling/overlap voting keeps only part of the fresh faces in clusters; many fresh faces stay unclustered. Tip: regular full re-clustering with the hybrid grouper or an incremental mode with multi-prototype/centroid checks (as in SchBenedikt/face `incremental_identity`/review suggestions). Expected effect: no collapse of recall/noise values across batches; on the single-batch sample the hybrid grouper shows pairwise F1 0.9746 and 0 noise faces.

### Tip 5: Add manual review suggestions for remaining fragmentation

Even after the improvement, the 62-identity sample still has 6 fragmented identities (6 split into 2+ groups, 0 with ungrouped faces). SchBenedikt/face provides `propose_cluster_merges` and `propose_cluster_splits` (centroid proximity or weakest group member). Tip: show these suggestions in the Nextcloud review UI and apply them only after confirmation; automatic precision stays high while users can quickly fix the remaining errors. Also use `identity_feedback` (same/different) as must/cannot-link constraints; the hybrid grouper already supports them.

### Tip 6: Keep the 0.40 threshold, but calibrate per model

For `recognize_backend` on this sample at threshold 0.40: TAR 97.87% at FAR 0.012%; EER is 1.95% (threshold 0.1318). At 0.30 TAR would be 98.05% at FAR 0.012%. On the 300-image LFW sample, 0.30 gives only a small TAR gain (97.87% → 98.05%, FAR unchanged at 0.0116%); for CFP/profile images the difference is larger. Tip: do not change the threshold globally, but calibrate per embedding model and quality/pose signal; show review for uncertain borderline cases instead of merging automatically.

### Tip 7: Monitor detection coverage and multiple faces separately

On this 300-image sample, `recognize_backend` detects 296/300 images, 46 with multiple faces; SchBenedikt/face detects 300/300 with 56 multi-face images. The current production run picks only the largest face per image in the retrieval/verification protocol; for real photo albums, all faces in an image should enter grouping as separate detections (the production path already does this; this evaluation deliberately uses one embedding per image). Tip: also add an image-based evaluation with all faces and a quality/pose check.

## 6. Reproduction and artifacts

```bash
# 1) recognize_backend embeddings (already available):
.venv/bin/python scripts/evaluate_face_recognition.py --protocol lfw-people --lfw-data-home /home/schaechner/datasets/lfw/sklearn --lfw-image-variant full_frame --max-images 300 --seed 2026 --storage-root /path/to/storage --output-dir evaluation/results --run-name lfw_people_seed2026
# 2) SchBenedikt/face embeddings on the exact same manifest:
FACE_DATA_DIR=/tmp/face-eval-data /path/to/face/.venv/bin/python scripts/extract_schbenedikt_embeddings.py --face-repo /path/to/face --manifest evaluation/results/lfw_people_seed2026/manifest.json --output-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --output-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json
# 3) comparison, tables, charts, report:
.venv/bin/python scripts/compare_face_systems.py --recognize-manifest evaluation/results/lfw_people_seed2026/manifest.json --recognize-summary evaluation/results/lfw_people_seed2026/summary.json --recognize-npz /path/to/cache/lfw_people_full_frame_embeddings.npz --schbenedikt-npz /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings.npz --schbenedikt-status /path/to/cache/schbenedikt_lfw_people_full_frame_embeddings_status.json --recognize-root ../recognize --run-name lfw_system_comparison_seed2026
```

Artifacts in this directory: `REPORT.md`, `clustering_comparison.csv`, `clustering_metric_comparison_algorithm_comparison.png`, `clustering_threshold_sweep.csv`, `detection_framing_comparison.png`, `grouping_outcome_comparison.png`, `identity_grouping_examples.csv`, `identity_grouping_examples.png`, `per_identity_grouping_diagnostics.csv`, `provenance.json`, `summary.json`, `system_comparison.csv`, `system_metric_comparison.png`, `verification_comparison.png`

## Limitations and fairness notes

- The sample covers 300 images of 62 identities (seed 2026). It is a diagnostic subset, not an official certified benchmark.
- Both pipelines use different detectors/alignment (SCRFD-10G + InsightFace vs. DeepFace RetinaFace-first + DeepFace alignment) and slightly different model weights; the common image subset isolates embedding quality, the end-to-end row shows the overall system.
- Clustering metrics treat noise as singletons; `noise_rate` and `identities_with_ungrouped_faces` report noise separately.
- The hybrid grouper evaluation ports the current SchBenedikt/face algorithm without user-feedback constraints (none exist in this evaluation sample).
- All measurements ran on a CPU (no GPU available); timings are a rough guide only.

