<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Changelog

## [Unreleased]

#### Changed
- face: switch the production `recognize:image:facerecognition` task to the PyPI package `smart-face-recognition` (`FaceService` + `Buffalo_L` embeddings); the old InsightFace pipeline remains in `lib/classifiers/face.py` for the evaluation suite
- perf(face): decode downloaded images in the loader thread with EXIF orientation, JPEG draft decoding and a 1600 px longest-side cap (`SMARTFACE_DECODE_SIZE`) before detection and embedding; on 12 local high-resolution benchmark photos this cut per-image decode + detect + embed from up to 1.7 s to 0.13-0.20 s with identical face count and box shifts of at most 0.004
- fix(face): use SCRFD as primary detector with a calibrated RetinaFace fallback (`min_score=0.6`, secondary and tiling off) and filter every result by detector backend and confidence; this removes false face detections that OpenCV Haar, MTCNN and the dlib/Haar fallbacks produced on maps, charts, logos, icons and document pages (0 instead of 9 false boxes on a 45-image non-face validation set) and avoids legacy RetinaFace neck/ear/fence boxes that polluted groups
- fix(face): reject face detections whose normalised width or height is below `SMARTFACE_MIN_FACE_SIZE` (default 0.03); this removes tiny logo/watermark false positives (such as the 1.1% x 2.1% benchmark boxes) before storage while keeping every benchmark main face (smallest 13.4% x 18.2%)
- face: rewrite the local grouping bridge as a persistent float16 cache with incremental multi-vote assignment (`assign_new_faces_incremental`, core threshold 0.45, weak threshold 0.36, margin 0.05, min votes 2), periodic assignment sync, preserved cluster IDs/titles and a title/contact-preserving full reconcile CLI (`--reconcile`); new/ungrouped faces use the package's Immich-inspired two-tier mutual-kNN grouping (minFaces/core_min_size 3, weak singleton attachments, articulation bridge removal)
- face: add Immich-style periodic/CLI re-matching of ungrouped faces against existing clusters (`--rematch`, `SMARTFACE_GROUPING_REMATCH_INTERVAL`, default 86400 s), attach-only with multi-vote + margin, no new groups or title changes
- face: require package 1.8.0 in the bridge and bump `_ALGORITHM_VERSION` to 5; the bridge runs a conservative duplicate-cluster merge (default `merge_tolerance` 0.07 -> merge threshold 0.38, `merge_min_fraction` 0.80, multi-vote 2, per-face support floor, named/contact clusters protected) immediately for new groups, once per process for existing split clusters, and periodically/on demand with `--merge`. It merges a smaller untitled cluster into a larger/older one only with strong member evidence and keeps the larger cluster ID. It runs for new groups immediately (focus), once per process for existing split clusters, after new groups have been quiet for 60 s (full pass, `SMARTFACE_GROUPING_MERGE_AFTER_GROUPS_INTERVAL`), and every `SMARTFACE_GROUPING_MERGE_INTERVAL` seconds (default 86400) or on demand with `--merge`. On local incremental simulations with 576- and 638-photo CASIA identities, split groups drop from 23 to 7 and 31 to 4 at pairwise precision 1.000 (recall 0.50 -> 0.87 / 0.48 -> 0.94); Nextcloud benchmark extension splits drop 10 -> 2, intact identities rise 665 -> 670 and recall 0.876 -> 0.938 (precision 0.9946 -> 0.9949) with original benchmark unchanged (474/475 intact, precision 1.000); 20,000-face CASIA added zero wrong-dominant merges and local production cache needed zero merges
- face: clamp normalised face boxes to the decoded image and reject malformed package output; add contract, coordinate round-trip, rematch and incremental bridge tests
- build: require Python 3.12 (Ubuntu 24.04 base), require `smart-face-recognition>=1.8.0,<2`, pin OpenCV below 5, add `PyMySQL` for the local grouping bridge

## [1.1.1] - 2026-12-21

### Fixed
 - fix(video): Disable ffmpeg logging
 - fix(ocs): Don't call niquests' codes LookupDict when raising HTTP errors
 - docs: update GPU requirements
 - fix: Declare all environment variables read by the classifiers

## [1.1.0] - 2026-10-28

#### Added
- enh: use imagenet rules from old recognize code base to improve object detection and classification

### Fixed
- perf: Enhance throughput
- fix: Retry task result reporting and recover from reboot

## [1.0.6] - 2026-10-20

### Fixed
- Build: Use CUDA 12.8 + cuDNN 9 base image and onnxruntime-gpu 1.22 so face recognition actually runs on the GPU

## [1.0.5] - 2026-09-26

### Fixed

- Fix: Reduce default face detection photo size back to 640

## [1.0.4] - 2026-08-06

### Fixed

- fix(face): Harden against non-loadable images


## [1.0.3] - 2026-07-27

### Fixed

- Drop support for nc < 35


## [1.0.2] - 2026-07-27

### Fixed

- Support nc 35

## [1.0.1] - 2026-07-27

### Fixed

- Retrigger release action

## [1.0.0] - 2026-07-27

Initial release.

* Adds TaskProcessing providers for the task types defined in
  [nextcloud/recognize#1500](https://github.com/nextcloud/recognize/pull/1500):
  * `recognize:audio:classification` (Audio Spectrogram Transformer / AudioSet)
  * `recognize:image:classification` (ConvNeXt V2 / ImageNet-22k)
  * `recognize:image:facerecognition` (InsightFace `buffalo_l`)
  * `recognize:video:classification` (VideoMAE / Kinetics-400)
