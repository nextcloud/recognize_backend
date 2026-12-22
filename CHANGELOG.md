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
- face: rewrite the local grouping bridge as a persistent float16 cache with incremental multi-vote assignment (`assign_new_faces_incremental`, core threshold 0.45, weak threshold 0.36, margin 0.05, min votes 2), periodic assignment sync, preserved cluster IDs/titles and a title/contact-preserving full reconcile CLI (`--reconcile`); new/ungrouped faces use the package's Immich-inspired two-tier mutual-kNN grouping (minFaces/core_min_size 3, weak singleton attachments, articulation bridge removal)
- face: add Immich-style periodic/CLI re-matching of ungrouped faces against existing clusters (`--rematch`, `SMARTFACE_GROUPING_REMATCH_INTERVAL`, default 86400 s), attach-only with multi-vote + margin, no new groups or title changes
- face: require package 1.8.0 in the bridge and bump `_ALGORITHM_VERSION` to 4 so existing caches run one title-preserving reconcile with bounded singleton-to-core attachment refinement (default attach tolerance 0.015 + ambiguity guard), confidence tiers/uncertainty diagnostics and trust-aware incremental prototypes; offline benchmark extension improves to 684/712 intact identities (pairwise F1 0.981321), combined 771/799 (F1 0.980895), original unchanged at 475/475 (F1 1.000)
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
