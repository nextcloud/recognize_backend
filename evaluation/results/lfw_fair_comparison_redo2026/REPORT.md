# Fair head-to-head comparison: `lfw_fair_comparison_redo2026`

> Note: this report covers the LFW head-to-head sample. The large 100,000-face grouping benchmark and the proposed experimental kNN graph grouper are in [`large_face_grouping_100k_solution/REPORT.md`](../large_face_grouping_100k_solution/REPORT.md) and [`face_evaluation_problems_overview.md`](../face_evaluation_problems_overview.md); the numbers in this report are unchanged.

- Generated (UTC): 2026-12-19T20:45:51.179417+00:00
- recognize_backend pipeline: production SCRFD/InsightFace `FacePipeline` (same evaluation adapter as the rest of the suite)
- SchBenedikt/face pipeline: real `FaceRecognitionEngine` from `/home/schaechner/Documents/face` (git cde03c001dfc, dirty=True, dirty files=M CHANGELOG.md,  M README.md,  M app_pages/components.py,  M app_pages/settings.py,  M docs/ARCHITECTURE.md,  M docs/CONFIGURATION.md,  M docs/EVALUATION.md,  M docs/FEATURES.md,  M docs/MODELS.md,  M docs/SERVICE.md,  M face_core/cluster_optimizer.py,  M face_core/face_recognition_engine.py,  M face_core/privacy_data.py,  M face_core/settings_store.py,  M face_core/vector_store.py,  M face_service/http_api.py,  M face_service/models.py,  M face_service/service.py,  M scripts/evaluate_wider_detection.py,  M scripts/fast_process.py,  M tests/test_app_ui.py,  M tests/test_cluster_optimizer.py,  M tests/test_settings_store.py,  M tests/test_truthful_controls.py,  M tests/test_wider_evaluation.py, ?? docs/DETECTION.md, ?? face_core/detected_faces.py, ?? face_core/detection_policy.py, ?? face_core/detection_rescan_job.py, ?? face_core/face_preprocessing.py, ?? face_core/scrfd_detector.py, ?? scripts/rescan_detections.py, ?? tests/test_detection_api.py, ?? tests/test_detection_policy.py, ?? tests/test_detection_rescan_job.py, ?? tests/test_high_recall_detection.py, ?? tests/test_scrfd_detector.py, ?? tests/test_unembedded_faces.py)
- Active SchBenedikt/face settings: model `Buffalo_L`, profile `maximum_accuracy`, detector backends `['retinaface', 'mtcnn', 'opencv']`, grouping threshold 0.37, margin 0.05
- Comparison principle: both systems receive the exact same image files for every variant. Identity labels are used only for scoring, never as model or grouper input.

## Executive summary

- **Primary LFW full-frame sample (300 images):** `recognize_backend` detects/embeds 296/300 (98.7%), Top-1 98.99%, AUC 0.9914, EER 1.95%; SchBenedikt/face embeds 300/300 (100.0%), Top-1 98.00%, AUC 0.9844, EER 3.62%.
- **Grouping on LFW full frames:** current `recognize_backend` + PHP HDBSCAN has pairwise F1 0.9560, 54/62 intact identities and 15 noise faces; the same embeddings with the SchBenedikt/face hybrid grouper reach F1 0.9857, 59/62 intact and 0 noise faces. The full SchBenedikt/face pipeline reaches F1 0.9692, 55/62 intact and 0 noise faces.
- **What changed relative to the earlier comparison:** every image representation is now tested with both systems (full frames, exact 125×94 center crops, and a diagnostic 64 px padded crop), the SchBenedikt/face run uses the latest local working tree and its active Maximum Accuracy profile/grouping defaults instead of the older 0.35/0.04 clean-main snapshot, and the grouping-only cross-combination uses those same active defaults.

## 1. Input variants and detection coverage

The variants use identical images for both systems. Exact LFW center crops are the legacy SchBenedikt/face benchmark representation; 64 px neutral-gray padding is an explicit diagnostic-only input preprocessing for tightly cropped faces. The current production `recognize_backend` pipeline has no padding (pad = 0).

| System | Variant | Images embedded | Coverage | Top-1 | AUC | EER | Diagnostic only? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | recognize_backend — LFW full frame 250x250 | 296/300 | 98.7% | 98.99% | 0.9914 | 1.95% | no |
| SchBenedikt/face | SchBenedikt/face — LFW full frame 250x250 | 300/300 | 100.0% | 98.00% | 0.9844 | 3.62% | no |
| recognize_backend | recognize_backend — LFW 15 identities x 10 images (full frames) | 150/150 | 100.0% | 99.33% | 0.9906 | 1.33% | no |
| SchBenedikt/face | SchBenedikt/face — LFW 15 identities x 10 images (full frames) | 150/150 | 100.0% | 98.67% | 0.9813 | 2.67% | no |

![Detection coverage by framing and system](detection_framing_comparison.png)

## 2. Retrieval and verification per variant

### LFW full frame 250x250 (`lfw_full`)

Original 250x250 LFW funneled frames (same 300-image identity-balanced sample, seed 2026). This is the primary end-to-end comparison and matches normal photo input.

| System | Embedded | Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER threshold | TAR@0.4 | FAR@0.4 | TAR@FAR 1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296/300 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 0.1318 | 97.87% | 0.012% | 98.05% |
| SchBenedikt/face | 300/300 | 98.00% | 98.33% | 0.9823 | 0.9632 | 0.9844 | 0.9614 | 3.62% | 0.1160 | 85.17% | 0.005% | 96.21% |

Common embedded image subset (296 images; isolates embedding quality from detection differences):

| System | Images | Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | TAR@0.4 | FAR@0.4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 296 | 98.99% | 98.99% | 0.9901 | 0.9807 | 0.9914 | 0.9803 | 1.95% | 97.87% | 0.012% |
| SchBenedikt/face | 296 | 97.97% | 98.31% | 0.9820 | 0.9627 | 0.9845 | 0.9620 | 3.55% | 85.64% | 0.005% |

### LFW 15 identities x 10 images (full frames) (`lfw_10_per_identity`)

Identity-balanced 150-image case study (15 LFW identities, 10 full-frame images each) used to inspect per-person splitting and ungrouped faces.

| System | Embedded | Top-1 | Top-5 | MRR | mAP | AUC | AP | EER | EER threshold | TAR@0.4 | FAR@0.4 | TAR@FAR 1% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend | 150/150 | 99.33% | 99.33% | 0.9934 | 0.9877 | 0.9906 | 0.9871 | 1.33% | 0.1547 | 97.78% | 0.095% | 98.67% |
| SchBenedikt/face | 150/150 | 98.67% | 98.67% | 0.9870 | 0.9751 | 0.9813 | 0.9751 | 2.67% | 0.1289 | 90.52% | 0.000% | 97.33% |

## 3. Grouping comparison

### LFW full frame 250x250 (`lfw_full`)

Current = `recognize_backend` embeddings + PHP HDBSCAN from Nextcloud Recognize (min_cluster_separation=0.7, max_edge_length=1.0). SchBenedikt/face uses the hybrid grouper with threshold=0.37, margin=0.05, core_min_size=3.

| Configuration | Points | Clusters | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intact | Clean intact | Split 2+ | Has ungrouped | False merges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend current (PHP HDBSCAN 0.7/1.0) | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face current (hybrid 0.37/0.05) | 300 | 68 | 0.00% | 0.9910 | 0.9483 | 0.9692 | 0.9769 | 0.9688 | 55/62 | 54/62 | 7 | 0 | 1 |
| recognize_backend embeddings + SchBenedikt/face hybrid (0.37/0.05) | 296 | 64 | 0.00% | 0.9910 | 0.9805 | 0.9857 | 0.9892 | 0.9856 | 59/62 | 58/62 | 3 | 0 | 1 |
| SchBenedikt/face embeddings + PHP HDBSCAN 0.7/1.0 | 300 | 39 | 43.33% | 1.0000 | 0.5052 | 0.6712 | 0.7542 | 0.6684 | 21/62 | 21/62 | 0 | 41 | 0 |
| recognize_backend current (common image subset) | 296 | 60 | 5.07% | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9554 | 54/62 | 53/62 | 1 | 7 | 1 |
| SchBenedikt/face current (common image subset, hybrid 0.37/0.05) | 296 | 68 | 0.00% | 0.9907 | 0.9486 | 0.9692 | 0.9768 | 0.9688 | 55/62 | 54/62 | 7 | 0 | 1 |

![Clustering metric comparison lfw_full](clustering_metric_comparison_lfw_full.png)

![Grouping outcomes lfw_full](grouping_outcome_comparison_lfw_full.png)

![System metric comparison lfw_full](system_metric_comparison_lfw_full.png)

![Verification comparison lfw_full](verification_comparison_lfw_full.png)

#### Problem cases: current vs new

Grouping sizes use `noise:n` for ungrouped faces. Only identities that are fragmented or contain noise in either configuration are listed.

| Identity | Faces | Current grouping | Current noise | Current intact? | Alternative grouping | Alternative noise | Alternative intact? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_062 | 5 | noise:4 | 4 | no | 4 + 1 | 0 | no |
| subject_028 | 5 | noise:5 | 5 | no | 5 | 0 | yes |
| subject_027 | 5 | 3 + noise:2 | 2 | no | 4 + 1 | 0 | no |
| subject_042 | 5 | 4 + noise:1 | 1 | no | 4 + 1 | 0 | no |
| subject_015 | 5 | 4 + 1 | 0 | no | 5 | 0 | yes |
| subject_007 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |
| subject_030 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |
| subject_054 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |
| subject_011 | 5 | 5 | 0 | yes | 4 + 1 | 0 | no |
| subject_012 | 5 | 5 | 0 | yes | 4 + 1 | 0 | no |
| subject_043 | 5 | 5 | 0 | yes | 4 + 1 | 0 | no |
| subject_061 | 5 | 5 | 0 | yes | 3 + 2 | 0 | no |

![Identity examples lfw_full current_vs_new](identity_grouping_examples_lfw_full_current_vs_new.png)

#### Problem cases: current vs grouping only

Grouping sizes use `noise:n` for ungrouped faces. Only identities that are fragmented or contain noise in either configuration are listed.

| Identity | Faces | Current grouping | Current noise | Current intact? | Alternative grouping | Alternative noise | Alternative intact? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_062 | 4 | noise:4 | 4 | no | 3 + 1 | 0 | no |
| subject_028 | 5 | noise:5 | 5 | no | 5 | 0 | yes |
| subject_015 | 5 | 4 + 1 | 0 | no | 4 + 1 | 0 | no |
| subject_042 | 5 | 4 + noise:1 | 1 | no | 4 + 1 | 0 | no |
| subject_007 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |
| subject_027 | 5 | 3 + noise:2 | 2 | no | 5 | 0 | yes |
| subject_030 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |
| subject_054 | 5 | 4 + noise:1 | 1 | no | 5 | 0 | yes |

![Identity examples lfw_full current_vs_grouping_only](identity_grouping_examples_lfw_full_current_vs_grouping_only.png)

### LFW 15 identities x 10 images (full frames) (`lfw_10_per_identity`)

Current = `recognize_backend` embeddings + PHP HDBSCAN from Nextcloud Recognize (min_cluster_separation=0.7, max_edge_length=1.0). SchBenedikt/face uses the hybrid grouper with threshold=0.37, margin=0.05, core_min_size=3.

| Configuration | Points | Clusters | Noise | Pairwise P | Pairwise R | Pairwise F1 | BCubed F1 | ARI | Intact | Clean intact | Split 2+ | Has ungrouped | False merges |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend current (PHP HDBSCAN 0.7/1.0) | 150 | 15 | 0.67% | 0.9850 | 0.9733 | 0.9791 | 0.9819 | 0.9778 | 13/15 | 12/15 | 1 | 1 | 1 |
| SchBenedikt/face current (hybrid 0.37/0.05) | 150 | 18 | 0.00% | 1.0000 | 0.9600 | 0.9796 | 0.9817 | 0.9783 | 12/15 | 12/15 | 3 | 0 | 0 |
| recognize_backend embeddings + SchBenedikt/face hybrid (0.37/0.05) | 150 | 15 | 0.00% | 0.9852 | 0.9867 | 0.9859 | 0.9879 | 0.9850 | 14/15 | 13/15 | 1 | 0 | 1 |
| SchBenedikt/face embeddings + PHP HDBSCAN 0.7/1.0 | 150 | 15 | 7.33% | 1.0000 | 0.8593 | 0.9243 | 0.9324 | 0.9198 | 7/15 | 7/15 | 0 | 8 | 0 |

![Clustering metric comparison lfw_10_per_identity](clustering_metric_comparison_lfw_10_per_identity.png)

![Grouping outcomes lfw_10_per_identity](grouping_outcome_comparison_lfw_10_per_identity.png)

![System metric comparison lfw_10_per_identity](system_metric_comparison_lfw_10_per_identity.png)

![Verification comparison lfw_10_per_identity](verification_comparison_lfw_10_per_identity.png)

#### Problem cases: current vs new

Grouping sizes use `noise:n` for ungrouped faces. Only identities that are fragmented or contain noise in either configuration are listed.

| Identity | Faces | Current grouping | Current noise | Current intact? | Alternative grouping | Alternative noise | Alternative intact? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_013 | 10 | 9 + 1 | 0 | no | 9 + 1 | 0 | no |
| subject_007 | 10 | 9 + noise:1 | 1 | no | 10 | 0 | yes |
| subject_005 | 10 | 10 | 0 | yes | 9 + 1 | 0 | no |
| subject_012 | 10 | 10 | 0 | yes | 9 + 1 | 0 | no |

![Identity examples lfw_10_per_identity current_vs_new](identity_grouping_examples_lfw_10_per_identity_current_vs_new.png)

#### Problem cases: current vs grouping only

Grouping sizes use `noise:n` for ungrouped faces. Only identities that are fragmented or contain noise in either configuration are listed.

| Identity | Faces | Current grouping | Current noise | Current intact? | Alternative grouping | Alternative noise | Alternative intact? |
| --- | --- | --- | --- | --- | --- | --- | --- |
| subject_013 | 10 | 9 + 1 | 0 | no | 9 + 1 | 0 | no |
| subject_007 | 10 | 9 + noise:1 | 1 | no | 10 | 0 | yes |

![Identity examples lfw_10_per_identity current_vs_grouping_only](identity_grouping_examples_lfw_10_per_identity_current_vs_grouping_only.png)

## 4. Hybrid grouper threshold sensitivity

Exploratory sweep on the primary variant using the active ambiguity margin from the latest SchBenedikt/face settings. Shows whether a single threshold drives the result.

| Embeddings | Threshold | Noise | Pairwise F1 | BCubed F1 | ARI | Intact | Split 2+ | Has ungrouped |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_backend embeddings | 0.25 | 0.00% | 0.9685 | 0.9817 | 0.9681 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.30 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.35 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.37 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.40 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.45 | 0.00% | 0.9857 | 0.9892 | 0.9856 | 59 | 3 | 0 |
| recognize_backend embeddings | 0.50 | 0.00% | 0.9821 | 0.9865 | 0.9819 | 58 | 4 | 0 |
| recognize_backend embeddings | 0.55 | 0.00% | 0.9720 | 0.9785 | 0.9716 | 57 | 5 | 0 |
| SchBenedikt/face embeddings | 0.25 | 0.00% | 0.9416 | 0.9664 | 0.9408 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.30 | 0.00% | 0.9578 | 0.9738 | 0.9572 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.35 | 0.00% | 0.9746 | 0.9810 | 0.9743 | 56 | 6 | 0 |
| SchBenedikt/face embeddings | 0.37 | 0.00% | 0.9692 | 0.9769 | 0.9688 | 55 | 7 | 0 |
| SchBenedikt/face embeddings | 0.40 | 0.00% | 0.9581 | 0.9686 | 0.9576 | 52 | 10 | 0 |
| SchBenedikt/face embeddings | 0.45 | 0.00% | 0.9289 | 0.9459 | 0.9280 | 47 | 15 | 0 |
| SchBenedikt/face embeddings | 0.50 | 0.00% | 0.9118 | 0.9326 | 0.9108 | 44 | 18 | 0 |
| SchBenedikt/face embeddings | 0.55 | 0.00% | 0.8187 | 0.8634 | 0.8168 | 32 | 30 | 0 |

## 5. Interpretation and concrete tips

1. **Use the primary full-frame table for the end-to-end product comparison.** Both systems see identical full frames; the current `recognize_backend` embedding quality on LFW is strong. Do not replace embeddings unless the embedding-only cross-check shows a benefit for the target data.
2. **The hybrid grouper is the strongest measured grouping improvement.** Compare the `recognize_backend embeddings + SchBenedikt/face hybrid` row with the current row: it uses the same embeddings, changes only grouping, and reaches the highest pairwise/BCubed F1 and intact-identity count with zero noise.
3. **Tight crops are a detection-input problem for `recognize_backend`.** When the specification includes exact center-crop or padded-crop variants, compare both systems on those identical images; a padded variant is diagnostic only and must be validated in production before changing preprocessing.
4. **Do not compare a system on its favourite input representation only.** Run both systems on every input variant in the specification; this report reports detection coverage and verification separately for each variant.
5. **Remaining failures are review candidates.** Even the best configuration still has split identities and at least one false merge on the 300-image sample; show merge/split proposals and user feedback in the review UI instead of lowering thresholds globally.

### Limitations

- LFW samples are diagnostic subsets, not official cross-validated benchmarks. The 10-images-per-identity sample is a small 15-identity case study.
- SchBenedikt/face was evaluated from a local working tree with uncommitted changes; the exact commit, dirty files and model/detection settings are recorded in `provenance.json` and `summary.json`.
- Both pipelines use different detectors, alignment and embedding implementations; the common embedded subset isolates embedding quality from detection coverage.
- CPU-only host; timings are indicative only. No full Nextcloud server integration or real user collections were tested.

## 6. Artifacts and reproduction

Artifacts in this directory: `REPORT.md`, `clustering_comparison.csv`, `clustering_metric_comparison_lfw_10_per_identity.png`, `clustering_metric_comparison_lfw_full.png`, `clustering_threshold_sweep.csv`, `detection_framing_comparison.png`, `framing_comparison.csv`, `grouping_outcome_comparison_lfw_10_per_identity.png`, `grouping_outcome_comparison_lfw_full.png`, `identity_grouping_examples.csv`, `identity_grouping_examples_lfw_10_per_identity_current_vs_grouping_only.png`, `identity_grouping_examples_lfw_10_per_identity_current_vs_new.png`, `identity_grouping_examples_lfw_full_current_vs_grouping_only.png`, `identity_grouping_examples_lfw_full_current_vs_new.png`, `per_identity_grouping_diagnostics.csv`, `provenance.json`, `summary.json`, `system_metric_comparison_lfw_10_per_identity.png`, `system_metric_comparison_lfw_full.png`, `variant_comparison.csv`, `verification_comparison_lfw_10_per_identity.png`, `verification_comparison_lfw_full.png`

Reproduce with:

```bash
.venv/bin/python scripts/compare_face_systems.py --spec /path/to/comparison_spec.json --output-dir evaluation/results --run-name lfw_fair_comparison_redo2026 --recognize-root ../recognize
```

