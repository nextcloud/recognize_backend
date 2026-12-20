<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Changelog

## [Unreleased]

#### Changed
- face: switch the production `recognize:image:facerecognition` task to the PyPI package `smart-face-recognition` (`FaceService` + `Buffalo_L` embeddings); the old InsightFace pipeline remains in `lib/classifiers/face.py` for the evaluation suite
- fix(face): use RetinaFace only (`min_score=0.6`, secondary and tiling off) and filter every result by detector backend and confidence; this removes false face detections that OpenCV Haar, MTCNN and the dlib/Haar fallbacks produced on maps, charts, logos, icons and document pages (0 instead of 9 false boxes on a 45-image non-face validation set)
- face: add a local grouping bridge that uses the package's hybrid grouper (`group_embeddings_staged`, profile `maximum_accuracy`: threshold 0.37, margin 0.05, `core_min_size=3`) and writes clusters into the Recognize tables; local Recognize PHP HDBSCAN is disabled with `clusterFaces.provider=external` on Recognize releases that include nextcloud/recognize#1670, with reference patches kept for older versions
- face: clamp normalised face boxes to the decoded image and reject malformed package output; add contract and coordinate round-trip tests
- build: require Python 3.12 (Ubuntu 24.04 base), require `smart-face-recognition>=1.5.1,<2`, pin OpenCV below 5, add `PyMySQL` for the local grouping bridge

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
