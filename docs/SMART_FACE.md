<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# smart-face-recognition integration

The production face task and the local face grouping path are built on the
PyPI package [`smart-face-recognition`](https://pypi.org/project/smart-face-recognition/)
(version 1.9.0 or newer, MIT). Version 1.9.0 is required by
`requirements.txt`: it adds precision-first detection defaults (confidence
0.65, larger minimum face sizes, SCRFD preferred with RetinaFace fallback) and
a five-point landmark geometry guard. It includes the 1.8.0 bounded
singleton-to-core attachment refinement (default `attach_tolerance=0.015` with
an ambiguity guard), confidence tiers and uncertainty diagnostics for
incremental assignment, trust-aware prototype updates, the 1.7.0 corrected
SCRFD detector adapter, the Immich-inspired two-tier mutual-kNN grouping
algorithm with core-point/minFaces gating, and the incremental multi-vote
assignment / attach-only re-matching API used by the grouping bridge. The
historical InsightFace pipeline in
`lib/classifiers/face.py` is kept only for the evaluation suite; it is no
longer registered for production tasks.

## Components

| Stage | Code | Implementation |
|---|---|---|
| Face detection + embedding (`recognize:image:facerecognition`) | `lib/classifiers/smart_face.py` | `FaceService.detect_faces_detailed(..., include_embeddings=True)` with model `Buffalo_L` (512-dim vectors); SCRFD primary, calibrated RetinaFace fallback when the optional SCRFD ONNX model is unavailable |
| Face grouping | `lib/smart_face_grouping.py` | Incremental multi-vote assignment + two-tier mutual-kNN grouping from `face_core.face_grouping`, persists a compact float16 cache and preserves cluster IDs/titles |
| Configuration | `lib/smart_face_config.py` | Package data directory (`FACE_DATA_DIR`), managed settings reconciliation (profile, tiling, embedding model, detector backend; unrelated keys preserved), repo-local `.env` |
| Disable old PHP HDBSCAN | Recognize setting `clusterFaces.provider=external` (nextcloud/recognize#1670); `patches/recognize-ClusterFacesJob-smartface.patch` and `patches/recognize-ClusterFacesCommand-smartface.patch` remain as fallback for older Recognize releases | Local clustering entries return without changes so old HDBSCAN cannot overwrite the new groups |

`smart_face.py` returns the existing TaskProcessing contract: one JSON object
per line with normalised fractions `x`, `y`, `width`, `height`, detector
`score`, `angle` (0.0) and an L2-normalised 512-dim `vector`. Nextcloud
Recognize stores the detections in `oc_recognize_face_detections` exactly as
before.

Every package detection is filtered by detector backend, confidence and
geometry: only `detector_backend` in `{"scrfd", "retinaface"}` with
`detection_confidence >= 0.65`, at least one predicted landmark inside the
image, plausible five-point face geometry (when all five landmarks are inside
the image), a non-degenerate box and a usable embedding become Recognize
detections. Boxes are clamped to the decoded image before normalisation.

## Installation

The package requires Python `>=3.11,<3.13` (the local deployment uses Python
3.12). In the local ExApp virtual environment:

```bash
pip install "smart-face-recognition[service]>=1.9.0,<2" \
  "opencv-python-headless>=4.11,<5" \
  "opencv-contrib-python-headless>=4.11,<5" \
  PyMySQL
```

Pins matter:

* `smart-face-recognition` checks `cv2.CascadeClassifier` during engine
  startup. Both OpenCV distributions are pinned on the verified 4.x series;
  DeepFace also installs `opencv-contrib-python-headless`, so both are pinned
  below 5.
* `smart-face-recognition` 1.8.0 adds bounded singleton-to-core attachment
  refinement (default attach tolerance 0.015 plus strongest-neighbour
  ambiguity guard, no splits of multi-face clusters), confidence tiers and
  uncertainty diagnostics, and trust-aware incremental prototypes
  (manual/legacy weight 1.0, high auto 0.5, provisional 0.15). 1.7.0 added the
  Immich-inspired `minFaces` / `core_min_size` core-point rule, a weak-edge
  floor below the core threshold (0.36 vs 0.45), and attach-only
  `assign_new_faces_incremental(create_groups=False)` for periodic ungrouped
  re-matching. 1.6.0 added corrected SCRFD decoding/preprocessing, adaptive
  320 px input for small views, two-tier mutual-kNN grouping with bridge
  removal and the incremental API.
* `PyMySQL` is used only by the local grouping bridge to read and write the
  Nextcloud MariaDB tables.

## SCRFD detector and model provisioning

The integration configures SCRFD as the primary detector. The package
discovers a local model automatically from:

* `FACE_SCRFD_MODEL_PATH` (explicit file),
* `<FACE_DATA_DIR>/models/buffalo_l/` or `<FACE_DATA_DIR>/models/`,
* `$INSIGHTFACE_HOME/models/buffalo_l/` (Docker:
  `/nc_app_recognize_backend_data/insightface/models/buffalo_l/det_10g.onnx`),
* `~/.insightface/models/buffalo_l/` and
  `~/.cache/recognize_backend/insightface/models/buffalo_l/`.

When no SCRFD model file is found (or ONNX Runtime is unavailable), the
service logs a warning and falls back to RetinaFace with the same strict
filters. The package does not bundle or download model weights; check the
InsightFace/model license before redistributing them.

SCRFD uses InsightFace-compatible preprocessing, grouped and interleaved
output decoding, NMS, and adaptive input size: views with a longest side of
512 px or less use a 320 px detector input instead of upscaling to 640 px.
Static ONNX input sizes are respected.

### Detection settings

The service is configured in code (not only via `settings.json`):

* package model: `Buffalo_L`, 512-dim L2-normalised embeddings
* recognition profile: `maximum_accuracy` (core threshold 0.45 after the
  +0.02 profile offset on the 0.43 Buffalo_L registry threshold, weak edge
  threshold 0.36 via the default 0.09 weak margin, ambiguity margin 0.05,
  `core_min_size=3`)
* grouping refinement: package 1.8.0 bounded core attachment (default
  `attach_tolerance=0.015` with strongest-neighbour ambiguity guard; the bridge
  uses the package defaults)
* detector backend: `scrfd` primary, `retinaface` fallback when SCRFD is
  unavailable; `secondary_mode="off"` and `min_confidence=0.65` via
  `FaceService.configure_detection(...)`; the confidence floor can be raised
  (or, with higher false-positive risk, lowered) through
  `SMARTFACE_MIN_CONFIDENCE` in the range 0.50–0.95, default 0.65
* `tiling="off"` via `FaceService.configure_detection(...)` (tiling returned
  duplicate tile-clipped boxes and made detection 8-35x slower on large
  photos)
* filter in `smart_face.py`: allowed backends `scrfd`/`retinaface`, confidence
  `>= SMARTFACE_MIN_CONFIDENCE` (default 0.65), at least one landmark inside the image, plausible five-point
  geometry, valid box and embedding, and normalised box width and height at
  least `SMARTFACE_MIN_FACE_SIZE` (default 0.03).  The minimum-size filter rejects tiny logo/watermark and
  icon boxes at ingestion; those detections were already ignored by the
  grouping bridge (`MIN_DETECTION_SIZE = 0.03`), so they no longer reach the
  UI or the database either.

## Image decoding

`smart_face.py` decodes each downloaded image in the loader thread before
inference (`Processor.load`), so decoding overlaps with downloads and task
inference. JPEG images use reduced DCT draft decoding, the EXIF orientation is
applied, and the longest side is capped at `SMARTFACE_DECODE_SIZE` pixels
(default 1600; `0` keeps the full resolution). Since the detector resizes its
input to 640 px and the embedding crop is 112 px, TaskProcessing coordinates
stay normalised fractions of the decoded image. On 12 local high-resolution
benchmark photos (up to 3744 x 5616), the old full-resolution path took up to
1.7 s per image (decode + detect + embed) versus 0.17-0.20 s with the 1600 px
cap; the face count was identical and the largest offset of a normalised box
was 0.0034.

## False-positive protection

The first integration used the package default detector chain (RetinaFace,
then MTCNN, then OpenCV Haar plus dlib/Haar fallbacks) with `min_score=0.5`
and no backend filter. On 45 non-face validation images (maps, charts, logos,
icons, screenshots, document pages) this produced 9 false boxes on 3 images.
The package 1.5.x fix and the integration filter reject those fallbacks; the
benchmark audit of 1,383 images found 25 extra RetinaFace detections, of which
5 were non-face regions (landmark filter rejects 2, logo/watermark boxes and
an ear/hair candidate remain). The 0.65 floor keeps scores for 1,381 of 1,383
main faces; the five-point geometry guard rejects boxes whose eye, nose and
mouth landmarks are in an impossible order or outside the box (for example the
ear/hair candidates). Wrong boxes are preferred to be dropped rather than
stored as a wrong face.

The 38-face mixed group in the local Nextcloud library was traced to those
legacy RetinaFace non-face boxes (neck, ear, fence and border regions) being
linked by the old single-linkage grouping. SCRFD finds only real faces on
those problem images. The new grouping also prevents chaining: strong mutual
edges form identity cores, weak edges only attach unambiguous singletons, and
an articulation-point check detaches bridge faces joining unrelated
components. On the existing 3,145-face database snapshot the full reconcile
breaks the 38-face group into at most 18 legacy false detections; new
detections with SCRFD do not recreate them, and re-detection removes them.

Tiny false boxes (for example the 1.1% x 2.1% logo/watermark candidates in
the benchmark audit) are now rejected by `SMARTFACE_MIN_FACE_SIZE` (default
3% of image width/height) before storage.  The filter does not remove already
stored legacy rows; a fresh face detection run (or an explicit cleanup) is
needed for those.  Existing automatic detection results remain unchanged for
all real faces in the benchmark: the smallest expected main face is 13.4% x
18.2% wide/high.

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
`implausible_face_geometry`, `face_too_small`, `malformed_face_entry`) and
the final normalised box for
   accepted faces.
Embedding vectors are never included. The report `config.detector_backend`
shows the active detector (`scrfd` or fallback `retinaface`).

## Incremental grouping bridge

`lib/smart_face_grouping.py` runs as a daemon thread inside the ExApp
(`start_grouping_thread()` in `main.py` lifespan) when
`RECOGNIZE_SMART_FACE_GROUPING=1`. It is designed for libraries with hundreds
of thousands of detections:

1. **Compact per-user cache.** Face IDs, cluster IDs, eligibility and float16
   vectors live in `grouping_cache/` (NPZ per user, atomic replace). Vectors
   are loaded once and reused; the cache is saved after changes (small
   libraries immediately, large libraries at most every
   `SMARTFACE_GROUPING_CACHE_SAVE_INTERVAL` seconds).
2. **Cheap polling.** Every `SMARTFACE_GROUPING_INTERVAL` seconds (default 5)
   the bridge checks `MAX(id)` of `oc_recognize_face_detections` in O(1). New
   rows are fetched incrementally with `id > max_id` in batches of
   `SMARTFACE_GROUPING_BATCH_SIZE` (default 500) and committed per batch.
   Full count/assignment synchronisation runs every
   `SMARTFACE_GROUPING_SYNC_INTERVAL` seconds (default 300) or when a batch
   detects a count mismatch (for example deletions).
3. **Incremental assignment with votes.** Each new face is compared with the
   shortlist of existing clusters via
   `face_core.face_grouping.assign_new_faces_incremental`:
   * threshold `active_grouping_threshold()` (0.45 for `maximum_accuracy`)
   * margin `active_grouping_margin()` (0.05)
   * at least `SMARTFACE_GROUPING_MIN_VOTES` (default 2) cluster members must
     be at least threshold-similar; the centroid match must beat the next
     cluster by the margin
   * remaining new faces are grouped with candidate existing ungrouped faces
     using the Immich-inspired two-tier mutual-kNN graph: strong cores at
     0.45, weak edges down to 0.36 (`SMARTFACE_GROUPING_WEAK_THRESHOLD` or
     `SMARTFACE_GROUPING_WEAK_MARGIN`, default 0.09 below the core threshold),
     core-point gate `core_min_size=3` for weak singleton attachments (exclusive
     2-photo pairs stay valid) and articulation bridge removal
   * the package 1.8.0 bounded core-attachment refinement (`attach_tolerance`
     0.015 with strongest-neighbour ambiguity guard) runs for the remaining
     unmatched faces and full reconciles; multi-face clusters are never split
   * unreviewed automatic assignments use lower prototype trust (high tier
     0.5, provisional 0.15, manual/legacy 1.0) and decisions carry confidence
     tiers/uncertainty diagnostics (ranking only, not calibrated probabilities)
4. **Conservative duplicate-cluster merge.** Incremental uploads can produce
   small untitled groups of the same person beside an existing large group
   when a same-day batch is slightly below the 0.45 attach threshold.  A
   merge pass therefore compares automatic untitled clusters and combines a
   smaller cluster into a larger/older one only when member-level evidence is
   strong: at least `SMARTFACE_GROUPING_MERGE_MIN_FRACTION` (default 0.80) of
   the source faces have at least `min_votes` (default 2) target members within
   `merge_threshold = threshold - SMARTFACE_GROUPING_MERGE_TOLERANCE` (default
   0.07, i.e. 0.38 at the calibrated 0.45 threshold) and each face's centroid
   similarity reaches that threshold, every source face has at least one
   target neighbour above the support floor, and the larger/older target
   cluster wins.  It runs immediately for newly created groups (focus pass),
   once per process for existing split clusters, after new groups have been
   quiet for `SMARTFACE_GROUPING_MERGE_AFTER_GROUPS_INTERVAL` seconds (default
   60, full pass), and every `SMARTFACE_GROUPING_MERGE_INTERVAL` seconds
   (default 86400) as a safety net; `python lib/smart_face_grouping.py
   --merge --user admin` runs it on demand.  Named clusters, contact-linked
   clusters and clusters containing ineligible detections are never merged;
   the larger/older target ID is always kept and only the smaller untitled
   source cluster row is removed.  On local incremental simulations with
   CASIA-WebFace (576- and 638-photo identities, same-person photos arriving
   in small batches), this reduced 23 and 31 split groups to 7 and 4 groups
   with pairwise precision 1.000 and recall 0.50 -> 0.87 / 0.48 -> 0.94; on
   the Nextcloud benchmark incremental simulation extension splits dropped
   from 10 to 2, extension intact identities rose 665 -> 670 and recall
   0.876 -> 0.938 (precision 0.9946 -> 0.9949), original unchanged at 474/475
   intact with precision 1.000; a 20,000-face CASIA run added zero
   wrong-dominant merges and the local production cache needed zero merges.
5. **Preserves user work.** Existing cluster IDs and titles are preserved by
   normal polling. New groups insert new cluster rows; changed detections are
   updated; groups of size `< 2` (`SMARTFACE_GROUPING_MIN_CLUSTER_SIZE`) stay
   ungrouped with `cluster_id = NULL`; empty untitled clusters freed by
   deletions are removed. Named clusters (non-empty title) and contact-linked
   clusters (when the Recognize schema has `contact_uid`) are never modified
   by the automatic full reconcile or duplicate merge.
6. **Periodic ungrouped re-matching.** Like Immich's periodic unassigned-face
   job, eligible ungrouped faces are re-matched against existing clusters every
   `SMARTFACE_GROUPING_REMATCH_INTERVAL` seconds (default 86400) or on demand:
   `python lib/smart_face_grouping.py --rematch --user admin`. Re-matching is
   attach-only (multi-vote + margin, `create_groups=False`), never creates new
   clusters or renames anything, and preserves cluster IDs.
7. **Full title-preserving reconcile.** On the first start of algorithm
   version 5, users with at most `SMARTFACE_GROUPING_FULL_REGROUP_LIMIT`
   detections (default 50000) are regrouped once automatically with the
   package 1.8.0 bounded refinement, followed by the duplicate merge pass.
   Larger libraries log a warning and can be reconciled explicitly:

   ```bash
   # all users (can be slow for hundreds of thousands of faces)
   python lib/smart_face_grouping.py --reconcile
   # one user only
   python lib/smart_face_grouping.py --reconcile --user admin
   # re-match ungrouped faces against existing clusters and exit
   python lib/smart_face_grouping.py --rematch --user admin
   # merge duplicate untitled clusters and exit
   python lib/smart_face_grouping.py --merge --user admin
   # process one incremental poll and exit
   python lib/smart_face_grouping.py --once
   ```

   The reconcile keeps named/contact clusters untouched, reuses untitled
   cluster IDs with the largest member overlap (so previews/titles survive),
   deletes only empty or unused untitled clusters, and normalises ungrouped
   eligible detections to `cluster_id = NULL` (Recognize's ungrouped state).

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
SMARTFACE_GROUPING_SYNC_INTERVAL=300
SMARTFACE_GROUPING_BATCH_SIZE=500
SMARTFACE_GROUPING_MIN_VOTES=2
SMARTFACE_GROUPING_K_NEIGHBORS=20
SMARTFACE_GROUPING_CORE_MIN_SIZE=3
SMARTFACE_GROUPING_WEAK_MARGIN=0.09
# SMARTFACE_GROUPING_WEAK_THRESHOLD=0.36
SMARTFACE_GROUPING_REMATCH_INTERVAL=86400
SMARTFACE_GROUPING_MERGE_INTERVAL=86400
SMARTFACE_GROUPING_MERGE_AFTER_GROUPS_INTERVAL=60
SMARTFACE_GROUPING_MERGE_TOLERANCE=0.07
SMARTFACE_GROUPING_MERGE_MIN_FRACTION=0.80
SMARTFACE_GROUPING_MERGE_FULL_CLUSTER_LIMIT=20000
SMARTFACE_GROUPING_MIN_CLUSTER_SIZE=2
SMARTFACE_GROUPING_CACHE_SAVE_INTERVAL=60
SMARTFACE_GROUPING_FULL_REGROUP_LIMIT=50000
# optional: cap the longest decoded image side for face detection (0 = full)
# SMARTFACE_DECODE_SIZE=1600
# optional: minimum detector confidence (default 0.65, range 0.50-0.95);
# keep >= 0.65 for precision-first recognition
# SMARTFACE_MIN_CONFIDENCE=0.65
# optional: minimum normalised face box width/height (0..0.5)
# SMARTFACE_MIN_FACE_SIZE=0.03
# optional: force a specific cache directory or SCRFD model file
# SMARTFACE_GROUPING_CACHE_DIR=~/.local/share/recognize_backend/smart_face/grouping_cache
# FACE_SCRFD_MODEL_PATH=/path/to/det_10g.onnx
```

The local Nextcloud `config.php` is owned by `www-data`; the ExApp runs as
the service user. The `.env` file must be readable only by the ExApp user
(`chmod 600 .env`).

## Nextcloud Recognize integration

The shipped Recognize 13.2.1 `ClusterFacesJob` runs PHP HDBSCAN (minimum
cluster size scales with library size and leaves all 2-3-photo identities
ungrouped). To make the package grouping authoritative, select the external
clustering provider on Recognize releases that include
`clusterFaces.provider` (nextcloud/recognize#1670):

```bash
occ config:app:set recognize clusterFaces.provider --value=external
occ config:app:get recognize clusterFaces.provider
```

With `clusterFaces.provider=external`, Recognize's built-in `ClusterFacesJob`,
`occ recognize:cluster-faces` and `FaceClusterAnalyzer` return without changing
any clusters. The bridge picks up detections within 5 s and updates
`clusterFaces.status` / `clusterFaces.lastRun`. Recognize does not call the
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
`patches/ClusterFaces.php.orig` back to the same paths. Remove the patches
once the Recognize integration with `clusterFaces.provider` is deployed.

## Verification and restart

1. Install or update the package in the ExApp venv (`pip install ...` as above).
2. Restart the ExApp:

   ```bash
   # root: systemctl restart recognize-backend-exapp.service
   # without root, the unit has Restart=on-failure:
   kill -9 "$(systemctl show recognize-backend-exapp.service -p MainPID --value)"
   ```

3. Verify that the ExApp log contains `smart-face-recognition ready` with the
   active detector and `smart-face grouping bridge started` with the cache and
   threshold settings. The bridge logs each processed batch and reconcile
   summary.

Benchmark reference (local 3,109-image original+extension run, package 1.8.0):
Original set pairwise precision/recall/F1 1.000 with 475 of 475 identities
intact, 0 splits and 0 mixed clusters; Extension set precision 0.994786 / recall
0.968216 / F1 0.981321 with 684 of 712 identities intact, 0 splits, 11 all-noise
identities and 4 mixed clusters (22 faces, cross-dataset same-public-person
overlaps); combined original+extension 771 of 799 identities intact, F1
0.980895. Grouping 3,101 eligible detections takes about 0.4 s on CPU. Full
results are in the companion benchmark branch artifacts (`data/improvements/`).
