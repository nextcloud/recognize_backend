<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Face recognition evaluation and benchmarks

This document describes the reproducible evaluation suite for the face
recognition path of `recognize_backend`, the measurements collected on the
reference host, and the comparison with the historical
[`SchBenedikt/face`](https://github.com/SchBenedikt/face) v1.2.0 diagnostics.

The suite exercises the **real production inference pipeline** exposed by
`lib/classifiers/face.py` (`FacePipeline`: production decoder, InsightFace
SCRFD-10G detector with `det_size=640`, alignment and ArcFace `w600k_r50`
embeddings). It does not re-implement or approximate detection, alignment or
embedding extraction. The production task path emits every detected face;
for one-embedding-per-image retrieval and verification protocols the
evaluation adapter selects the largest detected face from that production
output. Production thresholds, model weights and runtime behaviour are
unchanged.

`recognize_backend` performs **face detection and embedding only**. Face
clustering belongs to the main Nextcloud Recognize app; the clustering suite
invokes the actual PHP `OCA\Recognize\Clustering\HDBSCAN` implementation in a
Recognize checkout and clearly labels everything else as experimental or as an
emulation harness around that PHP core.

All datasets, model weights, embedding caches and detection caches stay
outside git. Result artifacts (JSON/CSV/Markdown/plots, manifests and
provenance) are written below `evaluation/results/`.

## Suite map

| Suite | Script | Main output directory |
|---|---|---|
| Retrieval and verification | `scripts/evaluate_face_recognition.py` | `evaluation/results/<run>/` |
| Detection (WIDER FACE) | `scripts/evaluate_face_detection.py` | `evaluation/results/<run>/` |
| Clustering (Recognize PHP + experimental) | `scripts/evaluate_face_clustering.py` | `evaluation/results/<run>/` |
| Large-scale grouping (PHP HDBSCAN, hybrid, proposed kNN graph grouper) | `scripts/evaluate_large_grouping.py`, `scripts/evaluate_improved_grouping.py` | `evaluation/results/<run>/` |
| Head-to-head system comparison + per-identity grouping diagnostics | `scripts/compare_face_systems.py` | `evaluation/results/<run>/` |
| SchBenedikt/face embedding extraction helper (run with the external checkout's venv) | `scripts/extract_schbenedikt_embeddings.py` | external NPZ + status JSON outside git |
| CPU/GPU performance and scalability | `scripts/benchmark_face_recognition.py` | `evaluation/results/<run>/` |
| Unit tests | `pytest tests` | not applicable |

Evaluation-only Python dependencies are listed in `requirements-eval.txt` and
are not installed in the production Docker image. On this host they live in
`.venv/`:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements-eval.txt
```

### Environment variables

`nc_py_api.ex_app.persistent_storage()` and the production face module read
`APP_ID` and `APP_PERSISTENT_STORAGE` (the directory that contains
`insightface/models/...`). `RECOGNIZE_FACE_MODEL`, `RECOGNIZE_FACE_DET_SIZE`
and `RECOGNIZE_FACE_DECODE_SIZE` select the production model pack and input
sizes and must be set before `classifiers.face` is imported.

Example setup used for the runs in this document:

```bash
export APP_ID=recognize_backend
export APP_PERSISTENT_STORAGE=/path/to/model-storage   # contains insightface/models/buffalo_l
export LFW_HOME=/path/to/lfw-sklearn-cache             # contains lfw_home/
export CFP_ROOT=/path/to/cfp-dataset                   # contains Protocol/ and Data/
export WIDER_ROOT=/path/to/wider/val                   # contains WIDER_val/images
export WIDER_ANNOTATIONS=/path/to/wider_face_split/wider_face_val_bbx_gt.txt
export WIDER_GT=/path/to/wider/eval_tools/eval_tools/ground_truth
export RECOGNIZE_ROOT=/path/to/nextcloud/recognize     # checkout with vendor/autoload.php
```

## Metrics and protocols

### Retrieval and verification

* **Retrieval** (closed-set LFW people sample): each usable embedded image is
  a query against the other usable images of the same sample. Reported metrics
  are Top-1, Top-5, MRR and mAP, plus per-identity recalls and top-1 error
  examples. Images with no detected face, unreadable files or embedding
  errors are excluded and counted. If an image contains multiple faces,
  production embeds all of them; for this one-embedding-per-image protocol
  the evaluation adapter selects the largest detected face and records the
  multiple-face count.
* **Similarity convention**: pair scores are clipped cosine similarities in
  `[0, 1]`, matching the historical SchBenedikt/face v1.2.0 convention. Raw
  cosine values are retained per pair where available. Pair scores with ties
  (notably the zero clip mass) are aggregated into one ROC/PR operating point
  so curves, threshold sweeps and AUC/AP stay consistent.
* **All-pairs verification** (LFW people sample): all unordered pairs of
  usable embedded images. `same_pairs` are pairs from one identity and
  `different_pairs` are cross-identity pairs.
* **Pair-list verification** (CFP-FP/CFP-FF, LFW test pairs, generic
  pair-list): pairs where either side has no usable face are skipped and
  counted with a reason in `skipped_pairs.csv`.
* **Metrics**: full ROC and PR curves (`roc.csv`, `pr.csv`), AUC, average
  precision, EER (with threshold and FPR/FNR at the EER point), TAR at target
  FAR values 1%, 0.1%, 0.01% and 0.001% (target FAR values
  `0.01, 0.001, 0.0001, 0.00001`), and a threshold sweep over cosine thresholds
  0.10 to 0.90 in 0.05 steps. TAR@FAR rows are flagged `supported=false` with
  a caveat when there are fewer than `1 / target_far` negative pairs, because
  the empirical FAR resolution cannot resolve that target.
* **Bootstrap confidence intervals**: deterministic resampling (`seed=42`,
  1000 resamples, 95% CI) of AUC, EER, TAR@0.4 and FAR@0.4. For LFW people the
  resampling unit is the identity-pair group (all pairs between two identities
  are resampled together); for CFP the unit is the official fold. Pair-level
  diagnostics use a documented pair-level caveat.
* **Manifests and provenance**: every run writes a manifest with per-item
  SHA-256 checksums, selection/content hashes, protocol file hashes and pair
  hashes; provenance records git commit/dirty state, pipeline source hash,
  model file hashes, package versions, hardware/GPU state, environment and
  pipeline configuration.
* **Caching**: external NPZ embedding caches are keyed by the exact image
  SHA-256 and a pipeline signature covering model file hashes, code hash,
  configuration and software versions. Optional external NPZ embedding
  artifacts (`--embeddings-artifact`) feed the clustering suite.

### Detection (WIDER FACE validation)

`evaluation/metrics/detection.py` implements the official WIDER FACE MATLAB
protocol:

* official `wider_{easy,medium,hard}_val.mat` ground truth and subset keep
  indices (`keep_index` is MATLAB 1-based and converted to zero-based);
* boxes not saved in a subset act as ignore boxes; predictions best matching
  an ignored ground-truth box are discarded from precision/recall;
* pixel-inclusive IoU (`x1 = x, x2 = x + w - 1`, `+1` areas) at IoU 0.5;
* per-image greedy matching in descending detection score order: the first
  match to each valid ground-truth box is a true positive, duplicates and
  unmatched predictions are false positives; images with no ground-truth boxes
  are skipped;
* global min-max normalisation of raw detector scores across all predictions,
  evaluation at 1000 thresholds `t = 1 - i/1000`, and VOC-style monotonic
  precision-envelope AP (`VOCap.m`).

The production detector's candidate score cutoff is 0.5 (InsightFace default).
For the full recall/precision curve only, the evaluation process temporarily
lowers the SCRFD candidate score cutoff (default 0.02) and restores it
afterwards; model weights, preprocessing, NMS, `det_size` and the production
decoder are unchanged. A second AP is computed after removing detections below
the production 0.5 threshold (`ap_production_filtered`). Scenario diagnostics
break recall down by WIDER attributes (blur, occlusion, pose, illumination,
expression and face-size buckets) at the production threshold using the text
annotations; they are a diagnostic breakdown, not the official AP protocol.

### Clustering

* **Ownership**: clustering is not implemented in `recognize_backend`; face
  clustering runs in the Nextcloud Recognize PHP app
  (`lib/Clustering/HDBSCAN.php`, `lib/Service/FaceClusterAnalyzer.php`).
* **Actual production core**: `evaluation/clustering/recognize_harness.php`
  loads the Recognize checkout's `vendor/autoload.php`, constructs the Rubix
  dataset and calls `OCA\Recognize\Clustering\HDBSCAN::predict()`. Both the
  taskprocessing parameters (`minClusterSeparation=0.7`, `maxEdgeLength=1.0`,
  auto `min_cluster_size`/`min_sample_size` formulas from Recognize) and the
  legacy parameters (`0.35`/`0.5`) are evaluated.
* **Batch/incremental emulation**: `evaluation/clustering/workflow.py`
  reproduces the orchestration around the real PHP core: deterministic
  fresh-detection batches (default size 120, seed 2026), reference sampling
  (production sample-size formulas and batch budget cap), overlap voting
  (keep/rename/create/drop with new=0.1 and existing=0.5 thresholds), and
  cumulative metrics after each batch. Database mappers, the taskprocessing
  queue, user/ACL scoping and the optional per-detection distance threshold are
  **not exercised**. Results are labelled as an emulated integration harness
  around actual PHP HDBSCAN, not an end-to-end server test.
* **Experimental alternatives** (clearly labelled and never used in
  production): a port of the SchBenedikt/face v1.2.0 centroid grouper
  (`threshold=0.35`, `margin=0.04` default), cosine-threshold connected
  components and average-linkage cosine agglomerative clustering, followed by
  threshold sweeps.
* **Metrics**: pairwise precision/recall/F1 (different-identity pairs are the
  negative class), BCubed precision/recall/F1, homogeneity, completeness,
  V-measure/NMI, ARI, noise rate, predicted cluster counts, non-noise purity
  and different-identity false-accept rate. Noise/unclustered points (`-1`) are
  treated as singleton clusters for the standard partition metrics (stated in
  the report and caveats).

### Performance

The benchmark script measures production stages (`decode`, `detect`, `align`,
single-crop `embed`, end-to-end `decode + infer_items`) after warmup with
median/p95/mean/min/max latencies, image batch scaling for `infer_items` and
face batch scaling for `embed_crops`, metric scaling (all-pairs verification +
retrieval), experimental clustering scaling, and actual Recognize PHP HDBSCAN
scaling. GPU availability is reported explicitly: the script records
onnxruntime providers, torch/CUDA availability, active model providers and
whether GPU inference was actually active. On this host there is no GPU; the
CPU baseline was measured and GPU execution is reported as unavailable (the
script is runnable unchanged on a CUDA host).

## Host and reproducibility

Measured on 2026-12-19 UTC on the evaluation host:

| Field | Value |
|---|---|
| Architecture / OS | `aarch64`, Linux 7.3.0-15-generic (glibc 2.44) |
| CPU / RAM | 8 logical CPU cores, 32,496,496,640 bytes (~30.3 GiB) RAM |
| GPU | none visible (`nvidia-smi` absent, torch not installed); onnxruntime providers `AzureExecutionProvider`, `CPUExecutionProvider`; active face models CPU-only |
| Python | 3.12.14 (`.venv/bin/python`) |
| Core packages | numpy 2.5.5, pillow 13.0.0, opencv-python-headless 5.1.0.95, onnxruntime 1.32.0, insightface 0.7.3, scikit-learn 1.10.0, scipy 1.18.1, matplotlib 3.11.2, psutil 7.2.2, nc-py-api 0.22.0, pytest 9.2.0 |
| Repo revision | `recognize_backend` commit `200c48674725e0ad2c2b59a7e80b8c392eb3a271` with uncommitted evaluation/refactor work (`dirty=true` recorded in provenance); `lib/classifiers/face.py` SHA-256 `36fc894a6b8fd89f105de6b23e2c1e91d9fd67d7325db61995ed02608bc725e3` |
| Face model pack | InsightFace `buffalo_l` (SCRFD-10G `det_10g.onnx` SHA-256 `5838f7fe…`; ArcFace `w600k_r50.onnx` SHA-256 `4c06341c…`; all model file hashes are in each run's `provenance.json`) |
| Production face configuration | `det_size=640`, `decode_size=1600`, recognition crop 112, production detector score cutoff 0.5 |
| Recognize app checkout | `/home/schaechner/work/recognize` at commit `8694812d8dacffae6c091d3229b30548c1d6ee76`, PHP 8.5.9; tracked tree clean (an unrelated untracked `todo.md` made git-dirty metadata `true`) |

Dataset locations on this host were external to the repo:
`/home/schaechner/datasets/lfw/...`, `/home/schaechner/datasets/cfp/...`,
`/home/schaechner/datasets/wider/...`, `/home/schaechner/datasets/models/...`.
Embedding/detection caches and embeddings artifacts were stored in
`/home/schaechner/datasets/cache/` and are not part of the repository.

## Datasets and registry

`evaluation/datasets/registry.py` documents implemented and optional datasets.
Datasets are not redistributed in this repository; verify the licence and
terms of each dataset before downloading and use.

| Dataset / protocol | Status | Evaluation protocol and notes |
|---|---|---|
| LFW people | implemented | `sklearn.datasets.fetch_lfw_people(funneled=True, resize=1.0, color=True, min_faces_per_person=20)`; seeded balanced sample (`seed=2026`, `max_images=300`) matching SchBenedikt/face v1.2.0 selection. `--lfw-image-variant crop` exports the exact 125x94 center crop JPEG; `full_frame` maps the same selection to the original 250x250 funneled LFW frames. Not the official 10-fold LFW verification protocol. |
| LFW test pairs | implemented | `pairsDevTest.txt` pairs on original full 250x250 frames, seeded pairs-per-class sample (default 200, seed 42); additional diagnostic. |
| CFP-FP | implemented | CFP ten official frontal-profile folds, 50 same + 50 different pairs per fold sampled with `random.Random(seed + fold*1009 + int(is_same))`, seed 20261123; 1699 unique images, 1000 requested pairs. |
| CFP-FF | implemented | Same CFP protocol loader with `protocol='FF'` (frontal-frontal folds); optional additional diagnostic. |
| WIDER FACE validation | implemented | 3226 validation images; official text annotations and `wider_{easy,medium,hard}_val.mat` ground truth required for official AP; 39,708 annotation boxes, with kept subset boxes easy 7,211 / medium 13,319 / hard 31,958. |
| AgeDB-30, CALFW, CPLFW | generic adapter | Official pair-list text format can be evaluated with `--protocol pair-list --dataset-root ... --pairs-file ...`; dataset layout/licensing must be obtained locally. No numeric results are reported here because these datasets were not downloaded on this host. |
| IJB-B, IJB-C | restricted | NIST-licensed data/template protocols are required and were not available; no loader is shipped and no numeric results are claimed. |

## Measured results

### LFW people: retrieval and all-pairs verification

Run command (production full-frame, primary meaningful measurement):

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/evaluate_face_recognition.py \
  --protocol lfw-people --lfw-data-home "$LFW_HOME" \
  --lfw-image-variant full_frame --max-images 300 --seed 2026 \
  --storage-root "$MODEL_STORAGE" \
  --cache /path/to/external/lfw_full_frame_embedding_cache.npz \
  --embeddings-artifact /path/to/external/lfw_full_frame_embeddings.npz \
  --output-dir evaluation/results --run-name lfw_people_redo2026
```

Result artifacts: `evaluation/results/lfw_people_redo2026/` (summary,
manifest, provenance, retrieval CSVs, `threshold_sweep.csv`,
`tar_at_far.csv`, `roc.csv`, `pr.csv`, `verification_pairs.csv`,
`bootstrap.json`, plots). External embeddings artifact was later used for
clustering (SHA-256 `90f090bd…`).

| Field | Production `recognize_backend` full-frame | Historical SchBenedikt/face v1.2.0 reference (sklearn center crops) |
|---|---|---|
| Sample | 300 selected images, 62 identities, seed 2026; original 250x250 frames | 300 selected images, 62 identities, seed 2026; 125x94 sklearn center crops exported as JPEG q95 |
| Images embedded | **296 / 300** (4 no face; 46 images had multiple detected faces, largest embedded) | 299 / 300 |
| Retrieval queries | 296 | 299 |
| Top-1 / Top-5 | **98.99% (293/296, 3 errors) / 98.99%** | 99.7% (1 error) / 99.7% |
| MRR / mAP | 0.9901 / 0.9807 | not reported |
| All-pairs verification | 43,660 pairs: 564 same + 43,096 different | 44,551 pairs: 576 same + 43,975 different |
| AUC / AP | **0.9914 / 0.9803** | not reported |
| EER (threshold) | **1.95%** (0.1318) | not reported |
| Threshold 0.30 | 553/564 same (98.05%), 5/43,096 different (FAR 0.0116%) | recall 95.5%, 10/43,975 different (0.023%) |
| Threshold 0.40 | 552/564 same (97.87%), 5/43,096 different (FAR 0.0116%) | recall 87.2%, 0/43,975 different |
| Threshold 0.50 | 534/564 same (94.68%), 4/43,096 different (FAR 0.0093%) | not reported |
| Threshold 0.60 | 455/564 same (80.67%), 1/43,096 different (FAR 0.0023%) | not reported |
| Threshold 0.70 | 223/564 same (39.54%), 0 different | not reported |

Top-1 retrieval errors on the production full-frame run: three single-image
confusions (identity names removed; see anonymous error rows in the report
CSV). Most identity recalls are 100%.

TAR at target FAR on the production full-frame all-pairs set:

| Target FAR | TAR | Observed FAR | Threshold | Supported |
|---|---|---|---|---|
| 0.01 | 0.9805 | 0.000116 | 0.3526 | yes |
| 0.001 | 0.9805 | 0.000116 | 0.3526 | yes |
| 0.0001 | 0.9557 | 0.000093 | 0.4867 | yes |
| 0.00001 | 0.5638 | 0.0 | 0.6625 | **no** (only 43,096 negative pairs; resolution 2.32e-5, need 100,000) |

The 1e-5 row is shown for completeness only and is not statistically
resolved. Bootstrap confidence intervals (identity-pair group bootstrap, 1000
resamples, seed 42, 95% CI, group count 1953): AUC [0.9790, 0.99998], EER
[0.000058, 0.0458], TAR@0.4 [0.9531, 0.9981], FAR@0.4 [0.0, 0.000351].
Intervals are wide because the sample contains only 564 same-identity pairs
from 62 identities and pair errors are correlated.

#### LFW center-crop detector-limitation diagnostic

The exact v1.2.0 `lfw-people` input representation (125x94 center crops saved
as JPEG quality 95) was evaluated with the production pipeline using the same
sampling seed and settings:

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/evaluate_face_recognition.py \
  --protocol lfw-people --lfw-data-home "$LFW_HOME" \
  --lfw-image-variant crop --max-images 300 --seed 2026 \
  --storage-root "$MODEL_STORAGE" \
  --output-dir evaluation/results --run-name lfw_people_crop_redo2026 \
  --skip-bootstrap --skip-plots
```

Result: only **1 / 300 images** produced a detected face (299 `no_face`,
0 embedding errors, 0 unreadable); retrieval had 0 usable queries and no
pair metrics could be computed. Artifact:
`evaluation/results/lfw_people_crop_redo2026/`.

This is a real production detector limitation, not an embedding-quality
result: SCRFD with `det_size=640` does not produce a face at the production
0.5 score cutoff when an already tightly cropped 125x94 face fills the entire
frame edge-to-edge. Reproducible probes showed the same images are detected
with high confidence when a neutral border is added (e.g. 32 px padding) and
that the original 250x250 LFW frames detect normally (296/300 embedded). The
full-frame run is therefore the meaningful production retrieval/verification
measurement; the crop run documents the limitation of applying this production
detector to pre-cropped datasets. The historical v1.2.0 reference accepted
these crops because its DeepFace detector/engine path differs (see comparison
section).

### CFP-FP: official ten-fold frontal-profile diagnostic

Requested pairs: 50 same + 50 different per fold from all 10 official folds,
seed 20261123, 1,000 requested pairs over 1,699 unique images. Matched pair
sampling follows SchBenedikt/face v1.2.0
`random.Random(seed + fold*1009 + int(is_same))`.

#### Production-exact run

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/evaluate_face_recognition.py \
  --protocol cfp-fp --cfp-root "$CFP_ROOT" \
  --pairs-per-class 50 --seed 20261123 \
  --storage-root "$MODEL_STORAGE" \
  --cache /path/to/external/cfp_fp_seed20261123_embedding_cache.npz \
  --output-dir evaluation/results --run-name cfp_fp_seed20261123
```

Result (`evaluation/results/cfp_fp_seed20261123/`): **137 / 1,699 images**
embedded (105 identities), **1,562 `no_face`**, 0 unreadable, 0 embedding
errors, 1 image with multiple faces. **0 / 1,000 pairs could be scored**:
1000 skipped (`left_no_face`: 993, `right_no_face`: 7). No AUC, EER or
threshold metrics exist for this run because the production pipeline finds no
face in most tightly cropped CFP images; reporting invented or partial pair
metrics would be misleading.

This is the same framing limitation found on LFW center crops: CFP images are
small crops (typically ~150–400 px) in which the face fills the frame, and the
production SCRFD detector at `det_size=640` rarely emits a detection above the
0.5 cutoff without surrounding context. Historical v1.2.0 CFP reference
(Buffalo_L, DeepFace engine, 995 valid pairs from 1,696 of 1,699 usable
images): AUC 0.796, EER 28.7%; at 0.40, 1/499 same-person pairs accepted and
0/496 different-person pairs accepted. That reference is not directly
comparable to production `recognize_backend` because the preprocessing,
detector and embedding implementation differ; the production-exact finding is
that CFP crops fail detection almost completely.

#### Diagnostic run with neutral border padding (not production)

To isolate whether the embedding model itself can verify CFP pairs when the
production detector can see the face, an explicitly labelled evaluation-only
diagnostic was run with a 64-pixel neutral gray border added to each decoded
image before entering the unchanged production pipeline
(`--image-pad-pixels 64`). This changes only the evaluation input framing; it
is **not** production behaviour and its results must not be cited as the
production-default CFP-FP score.

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/evaluate_face_recognition.py \
  --protocol cfp-fp --cfp-root "$CFP_ROOT" \
  --pairs-per-class 50 --seed 20261123 --image-pad-pixels 64 \
  --storage-root "$MODEL_STORAGE" \
  --cache /path/to/external/cfp_fp_seed20261123_pad64_embedding_cache.npz \
  --output-dir evaluation/results --run-name cfp_fp_seed20261123_pad64_diagnostic
```

Result (`evaluation/results/cfp_fp_seed20261123_pad64_diagnostic/`,
64 px border, 215.660 s CPU):

* Images embedded: **1,620 / 1,699** (483 identities); 79 `no_face`,
  0 unreadable, 0 embedding errors, 4 multiple-face images.
* Pairs scored: **911 / 1,000** (451 same + 460 different); 89 skipped
  (`left_no_face`: 35, `right_no_face`: 54).
* **AUC 0.9990, average precision 0.9992, EER 0.88%** (threshold 0.1551,
  FPR 0.87% / FNR 0.89%).
* Threshold sweep: 0.20 → TAR 98.45% / FAR 0.217% (1/460 different
  accepted); **0.30 → TAR 94.68% / FAR 0.0%** (0/460 different);
  **0.40 → TAR 79.60% / FAR 0.0%** (359/451 same, 0/460 different);
  0.50 → TAR 51.66%, 0 different.
* TAR@FAR: target 1% → TAR 99.11% at observed FAR 0.87% (threshold 0.1551,
  supported); targets 0.1%, 0.01% and 0.001% are **not supported** by 460
  negative pairs (only 0.217% empirical resolution; observed TAR 97.78% at
  FAR 0.0% / threshold 0.2351 is reported for completeness only).
* Fold-level results: 10 folds, 83–95 scored pairs each, fold AUC
  0.9925–1.0000, fold EER 0.0–4.49%. Fold-group bootstrap (seed 42, 1000
  resamples): AUC 95% CI [0.9976, 0.99997], EER [0.0022, 0.0186],
  TAR@0.4 [0.7574, 0.8301], FAR@0.4 [0.0, 0.0].

**Limitations of this diagnostic:** it is not production-exact (evaluation
adds a border before the unchanged production pipeline), 89/1,000 requested
pairs are skipped because one side still has no detected face (so metrics are
conditioned on both sides being detected), only 460 negative pairs exist (FAR
below ~0.2% is unresolved), and the skip pattern can bias the scored subset.
It is useful to show that the production embedding model separates CFP-FP
frontal/profile pairs well once the detector has border context, but it must
be reported alongside, not instead of, the production-exact 0/1,000-scored-pair
result.

### WIDER FACE validation detection

Full official validation run (all 3,226 images, no subset):

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/evaluate_face_detection.py \
  --wider-root "$WIDER_ROOT" --annotations "$WIDER_ANNOTATIONS" \
  --ground-truth-dir "$WIDER_GT" --storage-root "$MODEL_STORAGE" \
  --cache /path/to/external/wider_val_scores002_detection_cache.json \
  --score-threshold 0.02 --production-threshold 0.5 --force-cpu \
  --output-dir evaluation/results --run-name wider_face_val
```

Results in `evaluation/results/wider_face_val/` (official AP computed after
global min-max score normalisation using the official subset keep indices):

| Setting | AP (0.02 candidate range, official protocol) | AP (>= production 0.5 cutoff) | GT faces | Predictions total | Predictions ignored | Predictions evaluated |
|---|---:|---:|---:|---:|---:|---:|
| Easy | **0.9477** | **0.9225** | 7,211 | 848,102 | 23,232 | 824,870 |
| Medium | **0.9340** | **0.8860** | 13,319 | 848,102 | 17,122 | 830,980 |
| Hard | **0.8123** | **0.6223** | 31,958 | 848,102 | 1,756 | 846,346 |

Processing: 3,226/3,226 images decoded/detected, 0 errors, 0 unreadable, 0
missing; 848,102 raw candidate boxes returned (20,864 at the production 0.5
cutoff); 283.092 s wall on CPU (0.0878 s/image, 11.54 images/s). Cache status
on the recorded run was empty (cold run); the external detection cache is
reusable on the same pipeline signature. Manifest with 3,226 image checksums
and official GT mat/annotation hashes is in the run directory.

Scenario diagnostics at production score threshold 0.5 (all 39,123 valid
annotation boxes): overall matched 20,116 (recall 51.42%), diagnostic
precision 96.41% at 20,864 predictions. Key buckets:

| Scenario bucket | GT faces | Matched | Recall |
|---|---:|---:|---:|
| Blur: clear / normal / heavy | 5,369 / 10,381 / 23,373 | 4,798 / 8,430 / 6,888 | 89.36% / 81.21% / 29.47% |
| Occlusion: none / partial / heavy | 23,434 / 7,099 / 8,590 | 16,152 / 2,207 / 1,757 | 68.93% / 31.09% / 20.45% |
| Face size: >=160 / 80–160 / 40–80 / 20–40 / 10–20 / <10 px | 1,014 / 2,035 / 5,189 / 9,391 / 12,236 / 9,258 | 977 / 1,935 / 4,718 / 7,459 / 4,706 / 321 | 96.35% / 95.09% / 90.92% / 79.43% / 38.46% / 3.47% |
| Illumination: extreme / normal | 2,280 / 36,843 | 1,497 / 18,619 | 65.66% / 50.54% |
| Expression: exaggerated / typical | 400 / 38,723 | 346 / 19,770 | 86.50% / 51.05% |
| Pose: atypical / typical | 1,637 / 37,486 | 831 / 19,285 | 50.76% / 51.45% |

Artifacts include `wider_pr_curves.csv`,
`wider_pr_curves_production_filtered.csv`, `scenario_diagnostics.csv`,
`detection_wider_pr.png`, `detection_scenario_recall.png`, `manifest.json`,
`provenance.json`, `summary.json` and `REPORT.md`.

### Clustering: actual Recognize PHP HDBSCAN and experimental alternatives

Input: the 296 usable full-frame LFW embeddings (296 x 512, 62 identities)
from `lfw_people_redo2026`, supplied as an external NPZ artifact. Run command:

```bash
.venv/bin/python scripts/evaluate_face_clustering.py \
  --embeddings-npz /path/to/external/lfw_people_full_frame_embeddings.npz \
  --recognize-root "$RECOGNIZE_ROOT" \
  --output-dir evaluation/results --run-name lfw_full_frame_clustering_redo2026 \
  --seed 2026
```

Results in `evaluation/results/lfw_full_frame_clustering_redo2026/`:

| Algorithm | Category | Clusters | Noise rate | Pairwise precision | Pairwise recall | Pairwise F1 | BCubed F1 | V-measure | ARI | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recognize_hdbscan_taskprocessing` (0.7 / 1.0) | production Recognize PHP integration | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9864 | 0.9554 | 1.558 (PHP 1.127) |
| `recognize_hdbscan_legacy` (0.35 / 0.5) | production Recognize PHP integration | 0 | 100.0% | n/a | 0.0000 | n/a | 0.3464 | 0.8403 | 0.0000 | 1.497 (PHP 1.084) |
| `experimental_reference_centroid_grouper` (0.35 / margin 0.04) | experimental (v1.2.0 port) | 64 | 0.0% | 0.9910 | 0.9805 | 0.9857 | 0.9892 | 0.9959 | 0.9856 | 0.011 |
| `experimental_connected_components` (0.5) | experimental | 65 | 0.0% | 0.9910 | 0.9734 | 0.9821 | 0.9865 | 0.9949 | 0.9819 | 0.024 |
| `experimental_agglomerative_average` (0.5) | experimental | 67 | 0.0% | 0.9908 | 0.9557 | 0.9729 | 0.9796 | 0.9925 | 0.9726 | 0.057 |

Production PHP parameters: taskprocessing `minClusterSeparation=0.7`,
`maxEdgeLength=1.0`; PHP auto `min_cluster_size=3`, `min_sample_size=3`;
legacy `0.35`/`0.5`. The taskprocessing production core correctly recovers 60
clusters with 99.05% pairwise precision and 5.07% noise on this sample; the
legacy parameter combination labels every point as noise on these LFW
embeddings. Experimental alternatives and threshold sweeps (`threshold_sweep.csv`)
are reported for comparison only; the v1.2.0 centroid-grouper port has slightly
better F1 here because it has no noise concept and uses the full similarity
matrix, while the actual PHP core has subprocess serialization overhead
(1.56 s wall vs ~0.01–0.06 s for Python algorithms).

#### Batch/incremental workflow emulation

Deterministic fresh-detection batches of 120 points (seed 2026) around the
actual PHP HDBSCAN core, using production reference sampling and overlap
voting:

| Batch | Fresh | PHP input | PHP clusters | Assigned fresh | Unclustered | New clusters | Linked existing | Cumulative pair P | Cumulative pair R | Cumulative pair F1 | Cumulative noise |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 120 | 120 | 19 | 61 | 59 | 19 | 0 | 0.9565 | 0.7333 | 0.8302 | 49.17% |
| 2 | 120 | 177 | 21 | 44 | 76 | 6 | 15 | 0.9825 | 0.4628 | 0.6292 | 56.25% |
| 3 | 56 | 106 | 0 | 0 | 56 | 0 | 0 | 0.9825 | 0.2979 | 0.4571 | 64.53% |

Final incremental metrics: 25 predicted clusters, 191 noise points (64.53%),
pairwise precision 0.9825, recall 0.2979, F1 0.4571, BCubed F1 0.6165,
V-measure 0.8849, ARI 0.4539; linked-to-existing fresh faces matching the
existing cluster majority identity: 20/20 (100%). The low final recall and
high noise reflect the emulated batching/reference-voting workflow; database
mappers, taskprocessing queue, user/ACL scoping and per-detection distance
thresholds are excluded and this is not a claim about complete Nextcloud
server behaviour.

### CPU performance and scalability

CPU benchmark command (16 full-frame LFW images, warmup 1, 3 repeats, seed
2026, explicit `--device cpu`):

```bash
APP_ID=recognize_backend APP_PERSISTENT_STORAGE="$MODEL_STORAGE" \
.venv/bin/python scripts/benchmark_face_recognition.py \
  --images-root "$LFW_FUNNELED_ROOT" --num-images 16 --warmup 1 --repeats 3 \
  --device cpu --storage-root "$MODEL_STORAGE" \
  --recognize-root "$RECOGNIZE_ROOT" \
  --output-dir evaluation/results --run-name benchmark_cpu
```

Run `evaluation/results/benchmark_cpu/` (model load 2.96 s, 16 images with
detected faces, 17 faces total, mean 1.0625 faces/image, peak process RSS
1,821 MB including Python/ONNX Runtime):

| Stage | Unit | Samples | Median | Mean | P95 |
|---|---|---:|---:|---:|---:|
| decode | image | 48 | 0.224 ms | 0.227 ms | 0.259 ms |
| detect | image | 48 | **53.47 ms** | 55.11 ms | 65.22 ms |
| align | face | 51 | 0.060 ms | 0.076 ms | 0.183 ms |
| embed_single | face | 51 | **31.74 ms** | 34.54 ms | 52.91 ms |
| decode + infer (single image) | image | 48 | **122.39 ms** | 129.34 ms | 178.92 ms |

Batch scaling (median of 3 repeats):

| `infer_items` batch | Images | Faces | Seconds/image | Seconds/face |
|---:|---:|---:|---:|---:|
| 1 | 16 | 17 | 0.1276 | 0.1201 |
| 2 | 16 | 17 | 0.1271 | 0.1196 |
| 4 | 16 | 17 | 0.1145 | 0.1078 |
| 8 | 16 | 17 | **0.0961** | **0.0905** |

| `embed_crops` batch | Faces | Seconds/face |
|---:|---:|---:|
| 1 | 1 | 0.0321 |
| 4 | 4 | 0.0393 |
| 16 | 16 | 0.0309 |
| 32 | 32 | 0.0311 |
| 64 | 64 | 0.0310 |

On this CPU host, detection (~53.5 ms/image) and a single-face embedding
(~31.7 ms/face) dominate the ~122 ms single-image end-to-end median. Batching
8 images improves per-image `infer_items` time by ~25% over batch size 1
(0.0961 vs 0.1276 s/image; ~10.4 vs ~7.8 images/s), while single-call ArcFace
batch-size scaling beyond 1 face is nearly flat on CPU. This also explains why
the measured `production_batch_size_heuristic` was 1 under the host's CPU
configuration; batching images still helps because all faces in the batch are
embedded together. These are short, single-host latency measurements, not a
full production throughput benchmark.

Metric and algorithm scaling on synthetic embeddings:

| Kind | N | Operation | Seconds | Notes |
|---|---:|---|---:|---|
| pair verification metrics | 300 | 44,850 pairs + retrieval | 0.0539 | RSS delta 2.6 MB |
| pair verification metrics | 1,000 | 499,500 pairs + retrieval | 0.4484 | RSS delta 26.2 MB |
| pair verification metrics | 2,000 | 1,999,000 pairs + retrieval | 2.5858 | RSS delta 181.3 MB |
| experimental connected components | 300 / 1,000 / 3,000 | clustering | 0.0016 / 0.0069 / 0.1164 | timing-only synthetic clusters, pairwise F1 1.0 |
| experimental centroid grouper | 300 / 1,000 / 3,000 | clustering | 0.0046 / 0.0181 / 0.0712 | timing-only |
| experimental agglomerative | 300 / 1,000 / 3,000 | clustering | 0.0271 / 0.0112 / 0.2100 | timing-only |

Actual Recognize PHP HDBSCAN scaling (subprocess harness, auto `min_cluster_size`
/`min_sample_size` formulas, 512 dimensions):

| N | min cluster / min sample | Wall s | PHP s | Peak memory MB | Clusters | Noise | Pairwise F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 120 | 3 / 2 | 0.1871 | 0.0674 | 8.00 | 12 | 0.0% | 1.0000 |
| 240 | 3 / 3 | 0.3458 | 0.2511 | 12.46 | 24 | 0.0% | 1.0000 |
| 480 | 4 / 3 | 1.0768 | 0.9275 | 24.93 | 48 | 0.0% | 1.0000 |

PHP wall time includes JSON serialisation/subprocess overhead; PHP time is
measured inside the PHP process. Synthetic scaling embeddings are random
unit-normalized cluster vectors for timing only, so their F1 scores are not
quality measurements.

#### GPU-requested run and CUDA availability

The same script was also run with explicit `--device gpu` on this host
(`--num-images 4 --warmup 0 --repeats 1 --skip-scaling --skip-plots`, run
`evaluation/results/benchmark_gpu_request/`). It completed successfully and
recorded `gpu.status = "gpu_unavailable_cpu_fallback"` with reason:

> CUDAExecutionProvider is not active; torch/torch.cuda or onnxruntime-gpu is
> unavailable, so the production device helper selected CPU.

The active model providers were `CPUExecutionProvider` only and
`nvidia-smi` was absent. The four-image fallback latency was consistent with
the CPU run (detect ~50.6 ms/image, single embedding ~31.7 ms/face). No GPU
timings or speedup claims are made; the script can be run unchanged on a CUDA
host with `onnxruntime-gpu`/CUDA available.

### Fair head-to-head comparison with latest local SchBenedikt/face and per-identity grouping diagnostics

The comparison was redone on the **latest local working tree** of
SchBenedikt/face (`cde03c0` plus the uncommitted detection-policy,
preprocessing and SCRFD changes; dirty file list and tracking diff hash are in
`provenance.json`).  Both systems now receive the **same image files** for every
variant.  The active SchBenedikt/face profile is `maximum_accuracy`
(`Buffalo_L`, RetinaFace-first policy with min_confidence 0.45, min_face_size
14, auto upscaling/tiling and SCRFD secondary fallback) and its active hybrid
grouping defaults are threshold **0.37**, margin **0.05**, core_min_size 3.
The grouping-only cross-combination uses those active defaults too.  The
previous comparison used an older clean-main snapshot and the old 0.35/0.04
defaults, and only fed full frames to `recognize_backend`; this redo corrects
that.  Scripts: `scripts/extract_schbenedikt_embeddings.py` and
`scripts/compare_face_systems.py`; full report, CSVs and charts are in
`evaluation/results/lfw_fair_comparison_redo2026/`.  All identity labels in
this report and its artifacts are anonymized (`subject_XXX`); person names are
removed.

#### Retrieval and verification on the identical 300-image full-frame sample

| System | Embedded | No face | Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER thr. | TAR@0.4 | FAR@0.4 | TAR@FAR 1% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `recognize_backend` (full-frame) | 296/300 (98.7%) | 4 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 0.1318 | 97.87% | 0.012% | 98.05% |
| SchBenedikt/face (latest local, same manifest) | 300/300 (100%) | 0 | 98.00% | 98.33% | 0.9823 | 0.9632 | 0.9844 | 0.9614 | 3.62% | 0.1160 | 85.17% | 0.005% | 96.21% |
| common subset (296 both) – `recognize_backend` | 296 | 0 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 0.1318 | 97.87% | 0.012% | 98.05% |
| common subset (296 both) – SchBenedikt/face | 296 | 0 | 97.97% | 98.31% | 0.9820 | 0.9627 | 0.9845 | 0.9620 | 3.55% | 0.1167 | 85.64% | 0.005% | 96.28% |

On LFW full frames, `recognize_backend`'s InsightFace `w600k_r50` embeddings
remain stronger for retrieval/verification: AUC 0.9914 / EER 1.95% vs
0.9844 / 3.62%, TAR@0.4 97.87% vs 85.17%.  The latest local SchBenedikt/face
detector still embeds 300/300 full frames; its embeddings are slightly weaker
on this sample.  The grouping result is the opposite, and it is much more
important for the "same face must be the same group" requirement:

![System metric comparison](../evaluation/results/lfw_fair_comparison_redo2026/system_metric_comparison_lfw_full.png)

![Verification comparison](../evaluation/results/lfw_fair_comparison_redo2026/verification_comparison_lfw_full.png)

#### Grouping comparison: same face split into two groups or left ungrouped

| Configuration | Points | Clusters | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intact identities | Clean intact | Split 2+ groups | Has ungrouped faces | False-merge clusters |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **current**: `recognize_backend` + PHP HDBSCAN 0.7/1.0 | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| **new full**: SchBenedikt/face + Hybrid 0.37/0.05 | 300 | 68 | 0.00% | 0.9910 | 0.9483 | 0.9692 | 0.9769 | 0.9688 | 55/62 | 54/62 | 7 | 0 | 1 |
| **grouping-only**: `recognize_backend` embeddings + Hybrid 0.37/0.05 | 296 | 64 | 0.00% | 0.9910 | **0.9805** | **0.9857** | **0.9892** | **0.9856** | **59/62** | **58/62** | 3 | **0** | 1 |
| **embedding-only**: SchBenedikt/face embeddings + PHP HDBSCAN 0.7/1.0 | 300 | 39 | 43.33% | 1.0000 | 0.5052 | 0.6712 | 0.7542 | 0.6684 | 21/62 | 21/62 | 0 | 41 | 0 |
| current on common 296 images | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| new on common 296 images | 296 | 68 | 0.00% | 0.9907 | 0.9486 | 0.9692 | 0.9768 | 0.9688 | 55/62 | 54/62 | 7 | 0 | 1 |

**Key result:** current `recognize_backend` grouping keeps only 92.38% of
same-identity face pairs together and leaves 15 faces ungrouped; 8 of 62
identities are not intact (one split plus seven with ungrouped faces).
Replacing only the grouper with the SchBenedikt/face hybrid grouper on the
same embeddings raises same-face pair recall from 0.9238 to **0.9805**,
removes all ungrouped faces (15 -> 0) and leaves **59/62** identities intact.
The full SchBenedikt/face pipeline reaches 55/62 intact at its active
0.37/0.05 threshold (the older 0.35/0.04 threshold gave 56/62); replacing only
the embeddings while keeping PHP HDBSCAN collapses to 43.33% noise and F1
0.6712.  The threshold sweep on the same embeddings shows the hybrid result is
stable from 0.30 to 0.45 (F1 0.9857, 59/62 intact, zero noise).

![Grouping outcomes](../evaluation/results/lfw_fair_comparison_redo2026/grouping_outcome_comparison_lfw_full.png)

![Clustering metric comparison](../evaluation/results/lfw_fair_comparison_redo2026/clustering_metric_comparison_lfw_full_algorithm_comparison.png)

#### Concrete problem cases (anonymous ids)

Worst cases on the 62-identity full-frame sample (full table in
`identity_grouping_examples.csv`; `noise:n` = ungrouped faces):

| Identity | Faces | Current grouping | Current intact? | Grouping-only hybrid | Hybrid intact? |
|---|---:|---|---|---|---|
| subject_062 | 4 | `noise:4` | no | `3 + 1` | no |
| subject_028 | 5 | `noise:5` | no | `5` | yes |
| subject_015 | 5 | `4 + 1` | no | `4 + 1` | no |
| subject_042 | 5 | `4 + noise:1` | no | `4 + 1` | no |
| subject_007 | 5 | `4 + noise:1` | no | `5` | yes |
| subject_027 | 5 | `3 + noise:2` | no | `5` | yes |
| subject_030 | 5 | `4 + noise:1` | no | `5` | yes |
| subject_054 | 5 | `4 + noise:1` | no | `5` | yes |

On the 150-image **15 identities x 10 images** case study
(`lfw_10_per_identity_redo2026` in the same comparison report): current
grouping leaves 13/15 identities intact (12/15 clean), 1 split identity
(`9 + 1`), 1 identity with an ungrouped face (`9 + noise:1`) and 1 false-merge
cluster; the latest full SchBenedikt/face pipeline has 12/15 intact (all
clean), 3 split identities, 0 noise and 0 false merges; the grouping-only
hybrid reaches 14/15 intact, 0 noise, 1 split (`9 + 1`) and 1 false merge.
The 15-identity sample is small; the separate 100,000-image anonymized
benchmark below makes the same-face failure much clearer.

![Worst identity grouping examples](../evaluation/results/lfw_fair_comparison_redo2026/identity_grouping_examples_lfw_full_current_vs_grouping_only.png)

### Large-scale 100,000-image anonymized grouping benchmark

The 300/150-image LFW samples are too small to show how often real
collections are misgrouped.  A separate large benchmark uses **100,000 real
face images from CASIA-WebFace** (aligned 112x112 crops, identity labels
anonymized to `subject_XXXX`; no person names in outputs).  Because the
question is grouping, detection/alignment is excluded and all grouping
methods receive identical production `buffalo_l` ArcFace embeddings
(`scripts/extract_large_face_embeddings.py`).  Grouping is evaluated with
`scripts/evaluate_large_grouping.py`.  Results and charts are in
`evaluation/results/large_face_grouping_100k/`.  Key results are in the
report and artifact index below; the benchmark directly measures **same-face
pair recall** (fraction of same-identity pairs placed in the same group),
**identities in exactly one group**, **identities split into 2+ groups** and
**faces left ungrouped (noise)**.  The production PHP HDBSCAN core is measured
on increasing deterministic subsets and attempted on the full 100,000 with a
timeout; the SchBenedikt/face hybrid grouper is run on the full set.  This
shows both the quality failure (current grouping leaves many same-face pairs
separate or ungrouped) and the scalability failure (current single-pass PHP
HDBSCAN does not finish at 100k).

Measured results (100,000 images, 1,650 anonymized identities, seed 2026):

| Method | Same-face pairs kept | Identities in one group | Split into 2+ groups | Ungrouped faces (noise) | Pairwise precision | Pairwise F1 |
|---|---:|---:|---:|---:|---:|---:|
| Current PHP HDBSCAN, n=300 subset | 0.00% | 0/258 (0.00%) | 0.00% | 100.00% | n/a | n/a |
| Current PHP HDBSCAN, n=1,000 subset | 33.60% | 11/608 (1.81%) | 0.00% | 89.00% | 98.83% | 0.5015 |
| Current PHP HDBSCAN, n=2,000 subset | 30.06% | 13/902 (1.44%) | 0.00% | 87.15% | 99.54% | 0.4617 |
| Current PHP HDBSCAN, full 100,000 | timeout (120 s limit; ~139 s follow-up run, 167 s first run) | n/a | n/a | n/a | n/a | n/a |
| Hybrid grouper active 0.37/0.05, full 100,000 | 92.68% | 432/1,650 (26.18%) | 73.82% | 0.00% | 76.58% | 0.8386 |
| Hybrid grouper tuned 0.45/0.05, full 100,000 | 90.39% | 338/1,650 (20.48%) | 79.52% | 0.00% | 99.29% | 0.9463 |

Paired on the **identical n=2,000 subset**: current PHP HDBSCAN keeps 30.06% of
same-face pairs, leaves 87.15% faces ungrouped and keeps 13/902 (1.44%)
identities in one group; the hybrid grouper keeps 89.65% of same-face pairs
(83.97% tuned), leaves 0.00% noise and keeps 803/902 (89.02%) identities in
one group (82.37% tuned). On n=1,000 the gap is the same: current 33.60%
same-face pairs kept, 89.00% noise, 1.81% intact vs hybrid 88.10% kept,
0.00% noise, 93.42% intact. On n=300 current leaves all 258 identities
ungrouped (100% noise), while hybrid keeps 95.74% intact. The current
production grouper therefore clearly fails the core requirement: it splits or
drops most images of the same person. The hybrid grouper strongly improves
same-face recall and removes noise, but at full 100k the active 0.37 threshold
produces many false-merge chains (precision 76.58%); raising the threshold to
0.45 cuts false merges sharply (precision 99.29%, F1 0.9463) while still
keeping 90.39% of same-face pairs. Remaining split identities show that the
merge/refinement step still needs tuning for very large collections.

A short English overview of all measured problems and scope limits is in
`evaluation/results/face_evaluation_problems_overview.md`. An **interactive
HTML story** visualizes the grouping failures, the precision/recall trade-off,
scaling, identity outcomes, proposed kNN graph grouper (threshold and
core-min sweeps), detection edge cases and evidence coverage:
`evaluation/results/grouping_problems_visualization.html` (generated by
`scripts/build_grouping_story.py`). The PR summary chart
`evaluation/results/pr_visuals/current_vs_improved_grouping.png` (generated by
`scripts/build_pr_visuals.py`) compares the current production path with the
hybrid groupers and the proposed kNN graph grouper.

Structural defect: the minimum cluster size grows with the library (3 at
n=300, 4 at n=1,000, 5 at n=2,000). On n=300, 254/258 identities (98.45%)
have fewer faces than 3; 288/300 faces belong to those small identities and
all 254 identities contain ungrouped faces. Small libraries and people with
few photos therefore cannot form stable groups in a single pass.

**What is still missing (important scope limits):**

- The 100k benchmark is grouping-only: it starts from aligned 112x112
  CASIA-WebFace crops, so detection and alignment are not measured at 100k.
  LFW full-frame runs (300/150 images) cover detection/alignment only on a
  small sample.
- Batch/incremental production behavior is only emulated on 296 LFW faces
  (`lfw_full_frame_clustering_redo2026`): actual PHP HDBSCAN in fixed batches
  of 120 with overlap voting leaves 191/296 faces ungrouped (64.53%), keeps
  only 168/564 same-face pairs (29.79%) and produces 25 clusters for 62
  identities. This is worse than single-pass on the same faces, but the 100k
  batch workflow and the real Nextcloud taskprocessing queue/database/ACL
  layer are not exercised.
- User feedback constraints (must-link / cannot-link), private real photo
  collections, label noise, target hardware/GPU and the remaining split
  identities after threshold tuning all need follow-up evaluation.

## Proposed grouping system: experimental kNN graph grouper

To address the duplicate-group/split problem measured on 100,000 faces, a
separate evaluation run measures an experimental exact kNN graph grouper
(`evaluation/clustering/graph_grouper.py`): each face is linked to its top-10
cosine neighbours with similarity >= 0.45, connected components become groups,
and components smaller than 5 faces stay ungrouped (noise). It is evaluated
with `scripts/evaluate_improved_grouping.py` on the same aligned CASIA-WebFace
embeddings; it is not production code.

```bash
.venv/bin/python scripts/evaluate_improved_grouping.py \
  --embeddings-npz /path/to/external/casia_100k.npz \
  --recognize-root "$RECOGNIZE_ROOT" \
  --output-dir evaluation/results --run-name large_face_grouping_100k_solution
```

Results in `evaluation/results/large_face_grouping_100k_solution/` (again
grouping-only, all methods receive identical production `buffalo_l` vectors):

| Configuration | Groups | Groups per identity | Same-face pairs kept | Precision | F1 | One assigned group | Split 2+ groups | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current PHP HDBSCAN (2,000-face subset) | 36 | n/a | 30.06% | 99.54% | 0.4617 | 4.10% | 0.00% | 87.15% |
| Hybrid active 0.37/0.05 (100k) | 5,071 | 3.07 | 92.68% | 76.58% | 0.8386 | 26.18% | 73.82% | 0.00% |
| Hybrid tuned 0.45/0.05 (100k) | 6,692 | 4.06 | 90.39% | 99.29% | 0.9463 | 20.48% | 79.52% | 0.00% |
| kNN graph grouper 0.45 (100k) | 1,667 | 1.01 | 92.08% | 99.01% | 0.9542 | 80.06% | 19.70% | 4.70% |

Current PHP HDBSCAN times out on all 100,000 faces in this run too (120 s
limit). “One assigned group” means all assigned faces of an identity are in
exactly one group; ungrouped (noise) faces are allowed. The graph grouper
reduces duplicate groups to about one group per identity and keeps pairwise
precision at 99.01%; ambiguous faces stay ungrouped instead of becoming tiny
groups. About 64% of the ungrouped outlier faces have no same-identity face
among their top-30 neighbours, so many are likely extreme or label-noisy
faces. Threshold and core-min-size sweeps (a smaller fixed core minimum such
as 2–3 is more suitable for small libraries), paired subset comparisons,
charts and caveats are in
`evaluation/results/large_face_grouping_100k_solution/REPORT.md`.

## Comparison with SchBenedikt/face v1.2.0

The suite reproduces the *protocol definitions* of the v1.2.0 diagnostics
(sample selection, seeds, pair sampling, all-pairs construction, threshold
convention and metrics) while evaluating the production
`recognize_backend` pipeline. The historical reference numbers were produced
by a different engine/preprocessing stack and are kept separate:

| Aspect | SchBenedikt/face v1.2.0 reference | This suite / production `recognize_backend` |
|---|---|---|
| Face inference | DeepFace detection backends (RetinaFace/MTCNN/OpenCV) with `enforce_detection=False`, aligned crops and internal close-up portrait acceptance (`allow_full_frame`), DeepFace embedding model `Buffalo_L` | InsightFace `buffalo_l`: SCRFD-10G detector `det_size=640`, production 0.5 cutoff, `w600k_r50` ArcFace 512-d embeddings, production decoder `decode_size=1600`; the evaluation adapter selects the largest face for one-embedding-per-image protocols (production emits all faces) |
| LFW people input | sklearn `fetch_lfw_people(..., resize=1.0)` 125x94 center crops exported as JPEG q95 | Supports exact `crop` variant for detection diagnostic and `full_frame` original 250x250 LFW image mapping for primary production metrics |
| LFW sample | 300 images, 62 identities, seed 2026; 299 embedded | 300 images, 62 identities, seed 2026; 296 embedded full-frame; crop diagnostic 1/300 |
| LFW retrieval Top-1/Top-5 | 99.7% / 99.7% (1 error) | 98.99% / 98.99% (3 errors) on full-frame |
| LFW all-pairs verification | 576 same + 43,975 diff; AUC/EER not reported; at 0.40 recall 87.2%, 0 different; at 0.30 recall 95.5%, 10 different | 564 same + 43,096 diff; AUC 0.9914, EER 1.95%; at 0.40 TAR 97.87%, FAR 0.0116% (5 different); at 0.30 TAR 98.05%, FAR 0.0116% (5 different) |
| CFP-FP | 1000 requested pairs (50+50 per fold, seed 20261123), 995 scored pairs, 1696/1699 usable; AUC 0.796, EER 28.7%; at 0.40 1/499 same, 0/496 diff | Production exact: 137/1699 embedded, 0/1000 scored pairs (detector framing limitation). Padded diagnostic (not production): 1620/1699 embedded, 911/1000 pairs scored (451 same, 460 diff), AUC 0.9990, EER 0.88%; at 0.40 TAR 79.60%, 0/460 diff; 89 pairs skipped and FAR below ~0.2% unresolved |
| Clustering | v1.2.0 centroid grouper is not the Nextcloud clustering core; its port is listed as experimental | Actual Nextcloud Recognize PHP HDBSCAN taskprocessing 0.7/1.0 on 296 LFW full-frame embeddings: F1 0.9560, ARI 0.9554, noise 5.07% |

Key interpretation:

* The production embedding/recognition quality is high on full-frame LFW
  (AUC 0.9914, EER 1.95%, Top-1 98.99%), and it substantially exceeds the
  historical LFW pair operating point at the 0.40 threshold under the clipped
  cosine convention. The two runs are not the same input pipeline, so this is
  a protocol-matched comparison rather than an engine-only ablation.
* The most important production discrepancy is **input framing**: both the
  exact v1.2.0 LFW center-crop export and CFP's tightly cropped portraits fail
  the production SCRFD detector at its 0.5 cutoff. The historical DeepFace
  reference accepted full-frame fallbacks/crops; this is an engine/detector
  difference, not evidence that the embeddings are poor on those images. The
  padding diagnostic isolates this and shows the workable embedding quality
  when the detector can see the face.
* Production clustering parameters in the taskprocessing flow work well on the
  296-point full-frame LFW sample, while the legacy 0.35/0.5 parameters
  collapse all points to noise. The incremental emulation shows recall/noise
  drift across batches and should be investigated in an end-to-end server
  integration before relying on large incremental collections.
* GPU numbers are not available on this host; the CPU baseline and the
  graceful `gpu_unavailable_cpu_fallback` status are recorded. No claim about
  GPU speedup is made.

## Strengths, weaknesses and recommendations

### Strengths

* Reproducible end-to-end suite around the exact production
  `FacePipeline`, with deterministic seeds, hashes, manifests, external cache
  hygiene and bootstrap uncertainty.
* Strong full-frame LFW embedding quality (AUC 0.9914, EER 1.95%, pairwise
  separation) and strong WIDER FACE detection AP (0.9477/0.9340/0.8123 easy /
  medium / hard on the official validation protocol; 0.9225/0.8860/0.6223 with
  the production 0.5 cutoff).
* Actual Nextcloud Recognize PHP HDBSCAN integration rather than a Python
  reimplementation for the primary clustering result, with clearly separated
  experimental alternatives and an emulated batching harness with caveats.
* Reproducible detection protocol matching the official WIDER FACE MATLAB
  semantics, including ignore handling, global score normalisation and VOC AP.
* Tests (71 pytest tests) cover metrics, loaders, caches, pipeline behaviours,
  PHP clustering integration, reporting/provenance, head-to-head comparison,
  per-identity grouping diagnostics, hybrid grouper and plots with small
  synthetic fixtures and no dataset/model downloads.

### Weaknesses

* **Tightly cropped faces fail production detection**: exact LFW center crops
  embed 1/300 and CFP-FP production exact scores 0/1000 pairs; production
  SCRFD with square 640 resizing gives the detector no margin around
  edge-to-edge faces. This is likely to affect user uploads that are already
  cropped tightly.
* Legacy Recognize clustering parameters (0.35/0.5) produce all-noise
  partitions on this sample; incremental emulation degrades recall
  (0.2979) and raises noise (64.53%) despite high precision.
* Grouping still fragments identities or leaves faces ungrouped: on the
  300-image LFW sample, current PHP HDBSCAN keeps 54/62 identities intact and
  marks 15 faces (5.07%) as noise; the SchBenedikt/face hybrid grouper removes
  that noise and keeps 59/62 intact on the same embeddings, but still leaves
  3/62 identities split and 1 false-merge cluster. The dedicated 10-picture
  sample and worst-example tables show the concrete cases (e.g. all 5 faces of
  one identity unclustered, or an identity split into 2 groups).
* On LFW the current SchBenedikt/face embeddings are not better than
  `recognize_backend` embeddings (AUC 0.9844 vs 0.9914, EER 3.62% vs 1.95%);
  its advantage is grouping and raw detection coverage, not LFW embedding
  quality.
* WIDER detection recall is low on tiny faces (<10 px: 3.47%; 10–20 px:
  38.46%), heavy blur (29.47%) and heavy occlusion (20.45%) at the production
  cutoff, and the production cutoff reduces hard-set AP from 0.8123 to 0.6223.
* No GPU was available for measurement; CUDA benchmark behaviour is coded and
  reports unavailability, but no real GPU timing was collected here.
* IJB-B/IJB-C (restricted) and AgeDB-30/CALFW/CPLFW (not downloaded) have no
  numeric results; LFW/CFP diagnostics are not the official cross-validated
  benchmarks.
* Clustering harness excludes DB mappers, taskprocessing queue, ACLs and
  per-detection thresholds; the incremental workflow is emulated.
* The CFP exact comparison to v1.2.0 is confounded by detector/preprocessing
  differences, and the LFW primary production result uses full-frame images
  rather than v1.2.0's sklearn crops.

### Recommendations

1. **Handle tightly cropped inputs before production detection** (e.g.
   evaluate a neutral border/letterbox or aspect-preserving padding in the
   production pipeline). The diagnostic padding runs restore LFW crop
   detection from 1/300 to 300/300 (Top-1 99.67%, AUC 0.9962, EER 0.69%) and
   CFP detection from 137/1699 to 1620/1699 (AUC 0.9990, EER 0.88%). Do not
   change production behaviour without re-running both diagnostics; report the
   production-exact rows alongside the diagnostic rows.
2. **Adopt the current SchBenedikt/face hybrid grouper for clustering** (or
   add it as an alternative to the Nextcloud Recognize PHP HDBSCAN). On the
   identical `recognize_backend` embeddings it raises pairwise F1 from 0.9560 to
   0.9857, removes noise (15 → 0 faces), and keeps 59/62 identities intact vs
   54/62. Keep false-merge monitoring and review proposals; the hybrid grouper
   still leaves 3/62 identities split on current embeddings.
3. **Do not replace the embedding model blindly**: current
   `recognize_backend` LFW embeddings beat the current SchBenedikt/face
   embeddings on verification (AUC 0.9914 vs 0.9844, EER 1.95% vs 3.62%);
   SchBenedikt/face wins on detection coverage (300/300 vs 296/300) and on
   grouping. Evaluate a pipeline change on harder pose/quality datasets and
   both systems on identical inputs; use the common-subset comparison to
   separate embedding quality from detection coverage.
4. **Revisit legacy clustering thresholds** or retire the legacy 0.35/0.5
   configuration for new datasets; the taskprocessing 0.7/1.0 flow is far
   better on the same embeddings. Validate the incremental workflow with the
   real database/taskprocessing integration, since the emulated workflow
   accumulates noise and loses recall (pairwise F1 0.8302 → 0.4571, noise
   64.53% over 3 batches). Prefer periodic full re-clustering with the hybrid
   grouper or an incremental mode with review/multi-prototype safeguards.
5. **Add per-identity monitoring/review**: the new
   `per_identity_grouping_diagnostics.csv` flags every identity with multiple
   groups, ungrouped faces or false merges; use merge/split proposals and
   same/different feedback to fix the remaining cases without lowering
   automatic precision.
6. **Improve small/blurred/occluded face recall** if those scenarios matter
   for the product (e.g. tiled or higher-resolution detection strategy), and
   monitor production cutoff trade-offs (hard AP 0.8123 full vs 0.6223
   production-filtered).
7. **Run the GPU benchmark on a CUDA host** using the same script; keep CPU
   numbers as the baseline for comparison.
8. **Extend to AgeDB-30, CALFW, CPLFW and licensed IJB-C/IJB-B** using the
   generic pair-list loader and document the dataset terms; use LFW/CFP
   diagnostics as regression checks, not as proof of demographic or
   deployment performance.

## Tests and CI

```bash
.venv/bin/python -m pytest tests -q
```

All 71 tests pass. The tests use synthetic fixtures and exercise metrics,
dataset loaders, caching, production-pipeline adapter statuses and diagnostic
padding, clustering reference grouper + actual PHP HDBSCAN integration (when
PHP/Recognize is available), reporting/provenance, head-to-head vector
comparison, per-identity grouping diagnostics, SchBenedikt hybrid grouper port
and new comparison plots, plus CLI help/argument parsing. Heavy dataset/model evaluations are intentionally separate from the
unit-test suite and are reproducible via the scripts and external cache paths
above.

## Result artifact index

| Run directory | Contents |
|---|---|
| `evaluation/results/lfw_people_redo2026/` | LFW full-frame production retrieval + all-pairs verification, curves, threshold sweep, TAR@FAR, bootstrap, plots, manifest/provenance |
| `evaluation/results/lfw_people_crop_redo2026/` | Exact v1.2.0 LFW crop-input detector diagnostic (1/300 embedded) |
| `evaluation/results/lfw_people_crop_pad64_redo2026/` | Clearly labelled 64 px padding diagnostic on the same LFW crops (300/300 embedded, Top-1 99.67%, AUC 0.9962, EER 0.69%) |
| `evaluation/results/lfw_fair_comparison_redo2026/` | Redone fair head-to-head comparison on latest local SchBenedikt/face (full frame 300 + 150 ten-per-identity): identical images for both systems, anonymized ids, retrieval/verification, 6 clustering configurations, per-identity fragmentation, threshold sweep, charts, REPORT + CSVs |
| `evaluation/results/lfw_10_per_identity_redo2026/` | LFW 15 identities × 10 images recognition retrieval/verification run |
| `evaluation/results/large_face_grouping_100k/` | 100,000-image anonymized CASIA-WebFace grouping benchmark: same-face pair recall, intact/split/ungrouped identities, current PHP HDBSCAN scaling + timeout at 100k vs hybrid grouper on full set; REPORT + CSVs + charts |
| `evaluation/results/large_face_grouping_100k_solution/` | Follow-up 100k grouping run: experimental kNN graph grouper (top-10 cosine neighbours, threshold 0.45, core_min_size 5) vs hybrid and current PHP HDBSCAN; threshold sweep 0.35–0.60, core-min sweep 2/3/5, paired subsets, REPORT + CSVs/JSON + charts |
| `evaluation/results/pr_visuals/` | PR summary charts generated by `scripts/build_pr_visuals.py`: grouping comparison (current, hybrid, proposed kNN graph grouper) and detector padding diagnostic |
| `evaluation/results/grouping_problems_visualization.html` | Self-contained interactive English HTML story: problem overview, structural minimum-cluster-size defect, precision/recall scatter, identity waffle, scaling with log toggle, emulated batch progression, proposed kNN graph grouper sweeps, detection coverage/WIDER recall and evidence coverage matrix |
| `evaluation/results/face_evaluation_problems_overview.md` | Concise English overview of all concrete problems (grouping, structural minimum size, batching, hybrid caveats, proposed kNN graph grouper, tight crops/profiles/WIDER detection), scope limits and sources |
| `evaluation/results/cfp_fp_seed20261123/` | Production-exact CFP-FP run (137/1699 embedded, 0/1000 scored pairs, skipped pairs CSV) |
| `evaluation/results/cfp_fp_seed20261123_pad64_diagnostic/` | Clearly labelled 64 px padding diagnostic CFP-FP run |
| `evaluation/results/wider_face_val/` | Full official WIDER FACE validation AP, curves, scenario diagnostics, plots, manifest/provenance |
| `evaluation/results/lfw_full_frame_clustering_redo2026/` | Actual Recognize PHP HDBSCAN taskprocessing/legacy, experimental alternatives, sweeps, incremental emulation, plots |
| `evaluation/results/benchmark_cpu/` | CPU stage/batch/scaling/PHP HDBSCAN benchmark |
| `evaluation/results/benchmark_gpu_request/` | GPU-requested run documenting CUDA unavailability and CPU fallback |
