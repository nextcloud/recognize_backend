<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# smart-face-recognition integration

The production face task and the local face grouping path are built on the
PyPI package [`smart-face-recognition`](https://pypi.org/project/smart-face-recognition/)
(version 1.5.0, MIT).  The historical InsightFace pipeline in
`lib/classifiers/face.py` is kept only for the evaluation suite; it is no
longer registered for production tasks.

## Components

| Stage | Code | Package API used |
|---|---|---|
| Face detection + embedding (`recognize:image:facerecognition`) | `lib/classifiers/smart_face.py` | `FaceService.detect_faces_with_embeddings(..., include_embeddings=True)` with model `Buffalo_L` (512-dim vectors) |
| Face grouping | `lib/smart_face_grouping.py` | `face_core.face_grouping.group_embeddings_staged(...)` using the package's active `maximum_accuracy` profile |
| Configuration | `lib/smart_face_config.py` | Package data directory (`FACE_DATA_DIR`), settings file, repo-local `.env` |
| Old PHP HDBSCAN replacement | `patches/recognize-ClusterFacesJob-smartface.patch`, `patches/recognize-ClusterFacesCommand-smartface.patch` | No-op in Recognize so old clustering cannot overwrite the new groups |

`smart_face.py` returns the existing TaskProcessing contract: one JSON object
per line with normalised fractions `x`, `y`, `width`, `height`, detector
`score`, `angle` (0.0, TaskProcessing path does not use it for filtering) and a
L2-normalised 512-dim `vector`.  Nextcloud Recognize stores the detections in
`oc_recognize_face_detections` exactly as before.

## Installation

The package requires Python `>=3.11,<3.13` (the local deployment uses Python
3.12).  In the local ExApp virtual environment:

```bash
pip install "smart-face-recognition[service]>=1.5,<2" \
  "opencv-python-headless>=4.11,<5" \
  "opencv-contrib-python-headless>=4.11,<5" \
  PyMySQL
```

Pins matter:

* `smart-face-recognition` 1.5.0 checks `cv2.CascadeClassifier` during
  engine startup.  Both OpenCV distributions are pinned on the verified 4.x
  series; DeepFace also installs `opencv-contrib-python-headless`, so both are
  pinned below 5.
* `PyMySQL` is used only by the local grouping bridge to write clusters into
  the Nextcloud MariaDB database.

## Detection settings

The service is configured in code (not only via `settings.json`):

* package model: `Buffalo_L`, 512-dim L2-normalised embeddings
* recognition profile: `maximum_accuracy` (default package profile; grouping
  threshold 0.37, margin 0.05)
* `tiling="off"` via `FaceService.configure_detection(...)`

Tiling is disabled for two observed reasons with package 1.5.0 on large
high-resolution photos:

1. The tiled pass returns duplicate, tile-clipped boxes (for example a second
   half-face box next to the correct full-face detection), which pollutes
   grouping and adds extra faces to Nextcloud.
2. With tiling enabled, one 2,000–3,500 px image took 8–35 s on this host; with
   tiling disabled the same image takes about 1–3 s and returns one clean face
   box with IoU 0.87–0.98 against the benchmark ground-truth box.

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

## Nextcloud Recognize patch

The shipped Recognize 13.2.1 `ClusterFacesJob` runs PHP HDBSCAN (minimum
cluster size scales with library size and leaves all 2–3-photo identities
ungrouped).  To make the package grouping authoritative, two files inside the
local Nextcloud installation are patched (originals are kept in `patches/`):

* `apps/recognize/lib/BackgroundJobs/ClusterFacesJob.php` — now only
  releases its locks and records `clusterFaces.status` / `lastRun`; it no
  longer runs PHP HDBSCAN.  The bridge picks up detections within 5 s.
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
`patches/ClusterFaces.php.orig` back to the same paths.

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
