<!--
  - SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
  - SPDX-License-Identifier: AGPL-3.0-or-later
-->

# Nextcloud Recognize Backend

[![REUSE status](https://api.reuse.software/badge/github.com/nextcloud/recognize_backend)](https://api.reuse.software/info/github.com/nextcloud/recognize_backend)

On-premises classification backend for the
[Recognize](https://github.com/nextcloud/recognize) app. Implements the
TaskProcessing task types contributed by
[nextcloud/recognize#1500](https://github.com/nextcloud/recognize/pull/1500):

| Task type                          | Model                                           | Library                |
|------------------------------------|-------------------------------------------------|------------------------|
| `recognize:audio:classification`   | Audio Spectrogram Transformer (AudioSet, 527 c.)| 🤗 `transformers`      |
| `recognize:image:classification`   | ConvNeXt V2 (Large, ImageNet-22k)               | 🤗 `transformers`      |
| `recognize:image:facerecognition`  | `smart-face-recognition` (`Buffalo_L`)          | `smart-face-recognition` |
| `recognize:video:classification`   | VideoMAE (Large, Kinetics-400)                  | 🤗 `transformers` + PyAV |

Face recognition and grouping use the PyPI package
[`smart-face-recognition`](https://pypi.org/project/smart-face-recognition/);
see [`docs/SMART_FACE.md`](docs/SMART_FACE.md) for the integration, local
Nextcloud setup and grouping bridge. The historical InsightFace pipeline in
`lib/classifiers/face.py` is kept only for the evaluation suite.

On the local 1,383-image / 475-identity benchmark (offline re-run 2026-12-22
with package 1.8.0), the pipeline assigns all 1,382 detected main faces (0
ungrouped), keeps 475/475 identities intact (old PHP HDBSCAN: 8.6 %) and
reaches pairwise precision/recall/F1 1.000 with 0 mixed clusters. On the
1,726-image extension, pairwise F1 is 0.981 and 684 of 712 identities are fully
intact; combined original+extension, 771 of 799 identities are intact (F1
0.980895). Report, data and charts:
[`docs/benchmarks/nextcloud_face_benchmark_2026`](docs/benchmarks/nextcloud_face_benchmark_2026/README.md).

The default model for each task type can be swapped with any compatible
Hugging Face / smart-face-recognition model via the environment variables
documented in `appinfo/info.xml` (or the AppAPI deploy daemon UI).

This app is to be deployed via Nextcloud
[AppAPI](https://github.com/cloud-py-api/app_api) like
[`llm2`](https://github.com/nextcloud/llm2) or
[`stt_whisper2`](https://github.com/nextcloud/stt_whisper2). The image is
CUDA-enabled (nvidia/cuda 12.8 base) and falls back to CPU automatically
when no GPU is available.

### GPU requirements

GPU acceleration requires an NVIDIA GPU with **compute capability 7.0 or
newer** (Volta, Turing / RTX 20xx, or later) and a driver that supports
CUDA 12.8 (r570+). The bundled PyTorch build (`2.8.0+cu128`) does not ship
kernels for older architectures such as Pascal (GTX 10xx) or Maxwell
(GTX 9xx), regardless of how much VRAM they have. On such GPUs the app
switches to CPU after the first task fails on the GPU.

You can look up your GPU's compute capability at
<https://developer.nvidia.com/cuda-gpus>.

## Installation

See the [Nextcloud admin documentation](https://docs.nextcloud.com/server/latest/admin_manual/ai/overview.html)
for general AppAPI setup instructions.

## Development installation

1. Create and activate a Python virtual environment:

   ```sh
   python3 -m venv ./venv && . ./venv/bin/activate
   ```

2. Install dependencies:

   ```sh
   pip install -r requirements.txt
   ```

3. Run the app:

   ```sh
   cd lib
   # Configure your local Nextcloud (see the constants block at the top of lib/main.py)
   python3 main.py
   ```

4. Register the running app with your local Nextcloud:

   ```sh
   make register
   ```

## How it works

* On enable, the app registers one TaskProcessing provider for each of
  the four task types declared by Recognize.
* A background thread polls `taskprocessing/next_task` for those
  provider IDs.
* Each input file from `task['input']['input']` is downloaded over OCS,
  fed into the corresponding classifier, and the resulting string is
  appended to `output`. For image/audio/video classification this is a
  comma-separated label list; for face recognition it is a `\n`-separated
  list of JSON-encoded 512-dim embedding vectors, one per detected face.
  Face detection and embeddings use `smart-face-recognition`
  (`FaceService.detect_faces_detailed`, model `Buffalo_L`, SCRFD primary with
  RetinaFace fallback, minimum score 0.65, five-point geometry guard, tiling
  and fallback/secondary detectors disabled); see `docs/SMART_FACE.md` for the
  false-positive guard.
* Models are lazy-loaded the first time a task of their type is seen and
  cached in-process. Hugging Face weights are cached in
  `/nc_app_recognize_backend_data/huggingface`; smart-face-recognition
  settings and package data live in `RECOGNIZE_SMART_FACE_DATA_DIR`
  (default `~/.local/share/recognize_backend/smart_face`).
* In the local deployment, `lib/smart_face_grouping.py` runs the package's
  hybrid grouper against the Nextcloud database and replaces the old PHP
  HDBSCAN clustering.  On Recognize releases with `clusterFaces.provider`
  (nextcloud/recognize#1670), set it to `external` to disable the built-in
  clustering; see [`docs/SMART_FACE.md`](docs/SMART_FACE.md).

## Ethical AI Rating
### Rating: 🟡

Positive:
* the software for training and inference of all bundled models is open source
* the trained models are freely available, and thus can be run on-premises

Negative:
* the training data of the models is not freely available, limiting the ability
  of external parties to check and correct for bias or optimise performance and
  CO2 usage.

Learn more about the Nextcloud Ethical AI Rating
[in our blog](https://nextcloud.com/blog/nextcloud-ethical-ai-rating/).

## License
AGPL-3.0-or-later
