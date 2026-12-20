# Face clustering evaluation: `lfw_full_frame_clustering_redo2026`

> Note: this report documents the 296-face LFW clustering and emulated batch run. The large 100,000-face grouping results and the proposed experimental kNN graph grouper are in [`large_face_grouping_100k_solution/REPORT.md`](../large_face_grouping_100k_solution/REPORT.md) and [`face_evaluation_problems_overview.md`](../face_evaluation_problems_overview.md); the numbers in this report are unchanged.

- Generated (UTC): 2026-12-19T19:07:31.188150+00:00
- Points: 296 (62 true identities)
- Ownership note: `recognize_backend` performs face detection and embedding only; the clustering algorithm evaluated here is the Nextcloud Recognize app's PHP `OCA\Recognize\Clustering\HDBSCAN` core.

## Algorithm comparison

| Algorithm | Category | Clusters | Noise rate | Pairwise precision | Pairwise recall | Pairwise F1 | BCubed F1 | V-measure | ARI | Wall s |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| recognize_hdbscan_taskprocessing | production_recognize_php_integration | 60 | 0.0507 | 0.9905 | 0.9238 | 0.9560 | 0.9663 | 0.9864 | 0.9554 | 4.7548 |
| experimental_reference_centroid_grouper | experimental_alternative | 64 | 0.0000 | 0.9910 | 0.9805 | 0.9857 | 0.9892 | 0.9959 | 0.9856 | 0.0263 |
| experimental_connected_components | experimental_alternative | 65 | 0.0000 | 0.9910 | 0.9734 | 0.9821 | 0.9865 | 0.9949 | 0.9819 | 0.0305 |
| experimental_agglomerative_average | experimental_alternative | 67 | 0.0000 | 0.9908 | 0.9557 | 0.9729 | 0.9796 | 0.9925 | 0.9726 | 0.1632 |

Production integration parameters: taskprocessing minClusterSeparation=0.7, maxEdgeLength=1.0; PHP auto min_cluster_size=3, min_sample_size=3.

- Recognize checkout: `/home/schaechner/work/recognize` (git `8694812d8dacffae6c091d3229b30548c1d6ee76`, dirty=True), PHP 8.5.9

## Batch / incremental workflow (emulated orchestration around PHP HDBSCAN)

- Status: `completed`
- Batch size: 120, seed: 2026

| Batch | Fresh | PHP input | PHP clusters | Assigned fresh | Unclustered | New | Linked existing | Overlap skipped | Cum. pair P | Cum. pair R | Cum. pair F1 | Cum. noise |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 120 | 120 | 19 | 61 | 59 | 19 | 0 | 0 | 0.9565 | 0.7333 | 0.8302 | 0.4917 |
| 2 | 120 | 177 | 21 | 44 | 76 | 6 | 15 | 0 | 0.9825 | 0.4628 | 0.6292 | 0.5625 |
| 3 | 56 | 106 | 0 | 0 | 56 | 0 | 0 | 0 | 0.9825 | 0.2979 | 0.4571 | 0.6453 |

- Final incremental pairwise precision=0.9824561403508771, recall=0.2978723404255319, F1=0.45714285714285713, noise rate=0.6452702702702703, clusters=25.
- Linked-to-existing fresh faces matching the existing cluster's majority identity: 20/20 (1.0).
- Caveat: Database mappers, taskprocessing queue, user/ACL scoping and per-detection distance thresholds are not exercised.
- Caveat: Fresh detections are supplied as a deterministic permutation in fixed-size batches to make the evaluation reproducible.
- Caveat: Noise/unclustered detections are scored as singletons in the partition metrics.

## Threshold sweeps (experimental alternatives; full CSV in `threshold_sweep.csv`)

| Algorithm | Threshold | Pairwise precision | Pairwise recall | Pairwise F1 | V-measure | ARI | Noise rate | Clusters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| experimental_reference_centroid_grouper | 0.2500 | 0.9567 | 0.9805 | 0.9685 | 0.9934 | 0.9681 | 0.0000 | 63 |
| experimental_reference_centroid_grouper | 0.3000 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_reference_centroid_grouper | 0.3500 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_reference_centroid_grouper | 0.4000 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_reference_centroid_grouper | 0.4500 | 0.9910 | 0.9734 | 0.9821 | 0.9949 | 0.9819 | 0.0000 | 65 |
| experimental_reference_centroid_grouper | 0.5000 | 0.9910 | 0.9734 | 0.9821 | 0.9949 | 0.9819 | 0.0000 | 65 |
| experimental_reference_centroid_grouper | 0.6000 | 0.9902 | 0.8954 | 0.9404 | 0.9819 | 0.9397 | 0.0000 | 80 |
| experimental_connected_components | 0.3500 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_connected_components | 0.4000 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_connected_components | 0.4500 | 0.9910 | 0.9734 | 0.9821 | 0.9949 | 0.9819 | 0.0000 | 65 |
| experimental_connected_components | 0.5000 | 0.9910 | 0.9734 | 0.9821 | 0.9949 | 0.9819 | 0.0000 | 65 |
| experimental_connected_components | 0.5500 | 0.9907 | 0.9486 | 0.9692 | 0.9910 | 0.9688 | 0.0000 | 69 |
| experimental_connected_components | 0.6000 | 0.9902 | 0.8918 | 0.9384 | 0.9820 | 0.9377 | 0.0000 | 79 |
| experimental_connected_components | 0.6500 | 0.9889 | 0.7926 | 0.8799 | 0.9667 | 0.8785 | 0.0000 | 96 |
| experimental_agglomerative_average | 0.3500 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_agglomerative_average | 0.4000 | 0.9910 | 0.9805 | 0.9857 | 0.9959 | 0.9856 | 0.0000 | 64 |
| experimental_agglomerative_average | 0.4500 | 0.9910 | 0.9734 | 0.9821 | 0.9949 | 0.9819 | 0.0000 | 65 |
| experimental_agglomerative_average | 0.5000 | 0.9908 | 0.9557 | 0.9729 | 0.9925 | 0.9726 | 0.0000 | 67 |
| experimental_agglomerative_average | 0.5500 | 0.9904 | 0.9149 | 0.9512 | 0.9860 | 0.9505 | 0.0000 | 74 |
| experimental_agglomerative_average | 0.6000 | 1.0000 | 0.8298 | 0.9070 | 0.9740 | 0.9059 | 0.0000 | 89 |
| experimental_agglomerative_average | 0.6500 | 1.0000 | 0.6064 | 0.7550 | 0.9418 | 0.7526 | 0.0000 | 124 |

## Metrics definitions and caveats

- Noise/unclustered points (`-1`) are treated as singleton clusters for the standard partition metrics.
- Pairwise precision/recall count unordered pairs grouped together; different-identity pairs are the negative class.
- BCubed precision/recall, V-measure and ARI are computed on the partition with noise as singletons.
- The actual PHP HDBSCAN core is invoked as a subprocess with embeddings passed as JSON; wall time includes serialisation/process overhead, `php_seconds` is measured inside PHP.

## Artifacts

- `summary.json`
- `provenance.json`
- `input.json`
- `algorithm_comparison.csv`
- `threshold_sweep.csv`
- `incremental.json`
- `incremental_batches.csv`
- `clustering_algorithm_comparison.png`
- `clustering_incremental.png`
