<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# smart-face-recognition integration

The production face task and the local face grouping path are built on the
PyPI package [`smart-face-recognition`](https://pypi.org/project/smart-face-recognition/)
(version 1.5.1 or newer, MIT; 1.5.1 is required by `requirements.txt` because it
fixes the non-face false detections at the package source, while the
integration filters keep older 1.5.x installations safe).  The historical
InsightFace pipeline in `lib/classifiers/face.py` is kept only for the
evaluation suite; it is no longer registered for production tasks.

## Components

| Stage | Code | Package API used |
|---|---|---|
| Face detection + embedding (`recognize:image:facerecognition`) | `lib/classifiers/smart_face.py` | `FaceService.detect_faces_detailed(..., include_embeddings=True)` with model `Buffalo_L` (512-dim vectors), RetinaFace only |
| Face grouping | `lib/smart_face_grouping.py` | `face_core.face_grouping.group_embeddings_staged(...)` using the package's active `maximum_accuracy` profile |
| Configuration | `lib/smart_face_config.py` | Package data directory (`FACE_DATA_DIR`), settings file, repo-local `.env` |
| Disable old PHP HDBSCAN | Recognize setting `clusterFaces.provider=external` (nextcloud/recognize#1670); `patches/recognize-ClusterFacesJob-smartface.patch` and `patches/recognize-ClusterFacesCommand-smartface.patch` remain as fallback for older Recognize releases | Local clustering entries return without changes so old HDBSCAN cannot overwrite the new groups |

`smart_face.py` returns the existing TaskProcessing contract: one JSON object
per line with normalised fractions `x`, `y`, `width`, `height`, detector
`score`, `angle` (0.0, TaskProcessing path does not use it for filtering) and a
L2-normalised 512-dim `vector`.  Nextcloud Recognize stores the detections in
`oc_recognize_face_detections` exactly as before.

Every package detection is filtered by real detector backend and confidence:
only `detector_backend == "retinaface"` with `detection_confidence >= 0.6` is
written.  This works with package 1.5.0 and keeps protection even when an older
package still runs uncalibrated fallback detectors internally.

## Installation

The package requires Python `>=3.11,<3.13` (the local deployment uses Python
3.12).  In the local ExApp virtual environment:

```bash
pip install "smart-face-recognition[service]>=1.5.1,<2" \
  "opencv-python-headless>=4.11,<5" \
  "opencv-contrib-python-headless>=4.11,<5" \
  PyMySQL
```

Pins matter:

* `smart-face-recognition` checks `cv2.CascadeClassifier` during engine
  startup.  Both OpenCV distributions are pinned on the verified 4.x series;
  DeepFace also installs `opencv-contrib-python-headless`, so both are pinned
  below 5.
* `smart-face-recognition` 1.5.1 removes the automatic MTCNN/OpenCV/dlib/Haar
  fallback chain, requires both eye landmarks for OpenCV detections and skips
  an unavailable SCRFD secondary detector.  `requirements.txt` requires 1.5.1;
  the integration filters the same false detections for older 1.5.x releases.
* `PyMySQL` is used only by the local grouping bridge to write clusters into
  the Nextcloud MariaDB database.

## Detection settings

The service is configured in code (not only via `settings.json`):

* package model: `Buffalo_L`, 512-dim L2-normalised embeddings
* recognition profile: `maximum_accuracy` (default package profile; grouping
  threshold 0.37, margin 0.05)
* detector backend: `retinaface` only, `secondary_mode="off"` and
  `min_confidence=0.6` via `FaceService.configure_detection(...)`
* `tiling="off"` via `FaceService.configure_detection(...)`
* filter in `smart_face.py`: only RetinaFace results with detector confidence
  `>= 0.6`, at least one predicted landmark inside the image, a valid
  non-degenerate box and a usable embedding become Recognize detections; boxes
  are clamped to the decoded image before normalisation
* benchmark extra-detection audit: 25 extra detections on 19 of 1,383 images
  were reviewed locally and classified as 10 additional real faces (background,
  tiny, blurred or partial), 9 depicted faces (book cover, painting, poster,
  T-shirt print, background photo wall), 1 duplicate of the main face and 5
  non-face regions (2 border/back-of-head candidates with all five landmarks
  outside the image, now rejected by the landmark filter; 2 tiny logo/watermark
  boxes; 1 ear/hair/earring candidate)

Tiling is disabled for two observed reasons with package 1.5.0 on large
high-resolution photos:

1. The tiled pass returns duplicate, tile-clipped boxes (for example a second
   half-face box next to the correct full-face detection), which pollutes
   grouping and adds extra faces to Nextcloud.
2. With tiling enabled, one 2,000–3,500 px image took 8–35 s on this host; with
   tiling disabled the same image takes about 1–3 s and returns one clean face
   box with IoU 0.87–0.98 against the benchmark ground-truth box.

## False-positive protection

The first integration used the package default `detector_backend="auto"`
(RetinaFace, then MTCNN, then OpenCV Haar on misses) plus the uncalibrated
dlib/Haar last-resort fallbacks, with `min_score=0.5` and no backend filter.
In a real photo library this created faces on many non-face images.  Three
concrete causes were reproduced on 45 non-face validation images (maps,
charts, logos, icons, screenshots and document pages):

1. DeepFace's OpenCV Haar backend derives its confidence from raw cascade
   weights (`(100 - score) / 100`); on the map and statistics screenshots it
   reported 3 and 4 false boxes with scores 0.95–0.98, while genuine OpenCV
   detections had lower scores.  9 false boxes appeared on 3 of 45 images.
2. Fallback detections had no detector confidence (`None`), which the service
   previously turned into score `1.0`, so `min_score=0.5` never filtered them.
3. An unavailable SCRFD secondary detector silently fell back to MTCNN or
   OpenCV; MTCNN also produced a false box on a coat-of-arms graphic (0.98).

The integration now prevents this on two layers:

* **Recognition backend (this PR):** RetinaFace-only configuration,
  `secondary_mode="off"`, `min_confidence=0.6`, and an explicit backend and
  confidence filter in `lib/classifiers/smart_face.py` (works with package
  1.5.0).
* **Package 1.5.1 (`SchBenedikt/face`):** auto mode is RetinaFace-only,
  MTCNN/OpenCV and dlib/Haar fallbacks are opt-in, OpenCV detections require
  both eye landmarks, fallback detections report confidence 0.0, and missing
  SCRFD never substitutes another detector.  `maximum_accuracy` uses 0.55.

Validation result: **9 false detections on 3 images -> 0 false detections on
45 non-face images**. In the full 1,383-image benchmark, 1,381 main faces
(99.9 %) are still detected at 0.6; 2 extreme close-ups are missed (RetinaFace
confidence 0.503 and no RetinaFace hit). Lowering the floor to 0.5 would
recover the 0.503 face but reintroduce a logo false positive (score 0.538), so
the production configuration keeps 0.6.

## Local diagnostics

For an authorized local image, run the read-only diagnostic inside the ExApp
virtual environment:

```bash
python scripts/smart_face_diagnose.py /path/to/image.jpg
```

The JSON report contains the decoded width/height, active detection profile and
thresholds, every raw candidate (detector backend, confidence, raw pixel box,
landmark points and how many are inside the image, quality score/flags), the
filtering decision and reason (`accepted`, `unsupported_detector_backend`,
`invalid_or_low_confidence`, `all_landmarks_outside_image`, `invalid_box`,
`invalid_embedding`, `degenerate_box_after_clipping`,
`malformed_face_entry`) and the final normalised box for accepted faces.
Embedding vectors are never included; only their validity and dimension are
reported. The command does not upload or log anything automatically. Compare
`final_box_normalized` with the stored detection coordinates/crop to
distinguish a detector hallucination from a coordinate or crop bug; keep
reports containing landmark coordinates local and do not publish them.

## Grouping bridge

`lib/smart_face_grouping.py` runs as a daemon thread inside the ExApp
(`start_grouping_thread()` in `main.py` lifespan) when
`RECOGNIZE_SMART_FACE_GROUPING=1`.  It polls the Nextcloud database every
`SMARTFACE_GROUPING_INTERVAL` seconds (default 5):

1. Reads all face detections with valid vectors for each user, filtering the
   same minimum box size as Recognize (`>= 0.03` normalised width and height).
2. Calls the package's `group_embeddings_staged` with:
   * `threshold = active_grouping_threshold()` (0.37 for `maximum_accuracy`)
   * `margin = active_grouping_margin()` (0.05)
   * `core_min_size = 3` (package default; override with
     `SMARTFACE_GROUPING_CORE_MIN_SIZE`)
   * groups of size `>= 2` become Nextcloud clusters (a lone face stays
     ungrouped `cluster_id = -1`); override with
     `SMARTFACE_GROUPING_MIN_CLUSTER_SIZE`
3. Replaces the user's `oc_recognize_face_clusters` rows, assigns
   `cluster_id` to member detections, marks all other detections with `-1`,
   preserves an existing cluster title when the exact face set is unchanged
   and updates `clusterFaces.status` / `clusterFaces.lastRun`.
4. Re-groups only when the detection set or stored cluster assignment
   changes, so repeated polls are cheap and deterministic.

The loop is idempotent and handles new photos automatically as soon as the
ExApp has stored their detections.

### Local configuration (`.env`, ignored by git)

```ini
NEXTCLOUD_DB_SOCKET=/run/mariadbd/mysqld.sock
NEXTCLOUD_DB_NAME=nextcloud
NEXTCLOUD_DB_USER=nextcloud
NEXTCLOUD_DB_PASSWORD=<from Nextcloud config.php>
NEXTCLOUD_DB_PREFIX=oc_
RECOGNIZE_SMART_FACE_DATA_DIR=~/.local/share/recognize_backend/smart_face
RECOGNIZE_SMART_FACE_GROUPING=1
SMARTFACE_GROUPING_INTERVAL=5
```

The local Nextcloud `config.php` is owned by `www-data`; the ExApp runs as
the service user.  The `.env` file must be readable only by the ExApp user
(`chmod 600 .env`).

## Nextcloud Recognize integration

The shipped Recognize 13.2.1 `ClusterFacesJob` runs PHP HDBSCAN (minimum
cluster size scales with library size and leaves all 2–3-photo identities
ungrouped).  To make the package grouping authoritative, select the external
clustering provider on Recognize releases that include
`clusterFaces.provider` (nextcloud/recognize#1670):

```bash
occ config:app:set recognize clusterFaces.provider --value=external
occ config:app:get recognize clusterFaces.provider
```

With `clusterFaces.provider=external`, Recognize's built-in `ClusterFacesJob`,
`occ recognize:cluster-faces` and `FaceClusterAnalyzer` return without changing
any clusters.  The bridge picks up detections within 5 s and updates
`clusterFaces.status` / `clusterFaces.lastRun`.  Recognize does not call the
bridge; the bridge observes the detection and cluster tables directly.

To switch back to built-in clustering, first stop the grouping bridge (set
`RECOGNIZE_SMART_FACE_GROUPING=0` and restart the ExApp), then set
`clusterFaces.provider` back to `local` and run `occ recognize:cluster-faces`.
Running both implementations against the same clusters at the same time is
not supported.

### Fallback for older Recognize releases

On Recognize versions without `clusterFaces.provider`, two files inside the
local Nextcloud installation can be patched instead (originals are kept in
`patches/`):

* `apps/recognize/lib/BackgroundJobs/ClusterFacesJob.php` — only releases its
  locks and records `clusterFaces.status` / `lastRun`; it no longer runs PHP
  HDBSCAN.
* `apps/recognize/lib/Command/ClusterFaces.php` — `occ recognize:cluster-faces`
  prints a message and exits; use the bridge instead.

Patches were applied with a read-write Docker mount:

```bash
docker run --rm -v /var/www/html/nextcloud:/nc \
  -v "$PWD/patches:/patches:ro" php:8.3-cli \
  cp /patches/ClusterFacesJob.php.patched \
  /nc/apps/recognize/lib/BackgroundJobs/ClusterFacesJob.php
docker run --rm -v /var/www/html/nextcloud:/nc \
  -v "$PWD/patches:/patches:ro" php:8.3-cli \
  cp /patches/ClusterFaces.php.patched \
  /nc/apps/recognize/lib/Command/ClusterFaces.php
```

To revert, copy `patches/ClusterFacesJob.php.orig` and
`patches/ClusterFaces.php.orig` back to the same paths.  Remove the patches
once the Recognize integration with `clusterFaces.provider` is deployed.

## Restart

1. Install or update the package in the ExApp venv (`pip install ...` as above).
2. Restart the ExApp:

   ```bash
   # root: systemctl restart recognize-backend-exapp.service
   # without root, the unit has Restart=on-failure:
   kill -9 "$(systemctl show recognize-backend-exapp.service -p MainPID --value)"
   ```

3. Verify that the ExApp log contains `smart-face-recognition ready` and
   `smart-face grouping bridge started`.

## Local benchmark result (2026-12-20)

On the local 1,383-image / 475-identity benchmark (1,383 high-resolution
single-face photos, 475 anonymized identities), the package pipeline produced:

| Metric | Old PHP HDBSCAN single pass | New smart-face-recognition |
|---|---:|---:|
| Assigned main faces | 236 / 1,383 (17.1 %) | **1,380 / 1,383 (99.8 %)** |
| Ungrouped or undetected main faces | 1,147 / 1,383 (82.9 %) | **3 / 1,383 (0.2 %)** (1 ungrouped + 2 undetected) |
| Identities fully intact | 41 / 475 (8.6 %) | **465 / 475 (97.9 %)** |
| Identities all noise | 434 / 475 (91.4 %) | **1 / 475 (0.2 %)** |
| Identities split into 2+ groups | 0 / 475 (0.0 %) | 9 / 475 (1.9 %, all 4–8 photos) |
| Pairwise precision | 1.000 | **1.000** |
| Pairwise recall | 0.359 | **0.967** |
| Pairwise F1 | 0.529 | **0.983** |
| Mixed clusters | 0 | **0** |

The run took about 23 minutes on a CPU-only host for all 1,383 images and
stored 1,406 detections (1,381 main faces + 25 extra faces on 19 images; 2
extreme close-ups were not detected at `min_score=0.60`; the bridge filters
boxes smaller than 3 % width/height and the evaluator uses the main face per
image by IoU). On the 45-image non-face validation set, false boxes dropped
from 9 to 0. Full tables, error rates, data and charts are in
[`benchmarks/nextcloud_face_benchmark_2026/README.md`](benchmarks/nextcloud_face_benchmark_2026/README.md)
and [`ERROR_RATES.md`](benchmarks/nextcloud_face_benchmark_2026/ERROR_RATES.md).

![Benchmark headline improvement](benchmarks/nextcloud_face_benchmark_2026/charts/01_headline_improvement.png)

![False face detections on non-face images](benchmarks/nextcloud_face_benchmark_2026/charts/06_false_positives.png)
