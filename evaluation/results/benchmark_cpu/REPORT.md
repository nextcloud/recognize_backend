# Face pipeline benchmark: `benchmark_cpu`

- Generated (UTC): 2026-12-19T17:12:33.237315+00:00
- Model load seconds: 2.9586294039618224
- GPU status: `cpu_requested`
- Active providers: `{'detection': ['CPUExecutionProvider'], 'recognition': ['CPUExecutionProvider']}`; ORT available: `['AzureExecutionProvider', 'CPUExecutionProvider']`

## Stage latency

| Stage | Unit | Samples | Median ms | Mean ms | P95 ms |
| --- | --- | --- | --- | --- | --- |
| decode | image | 48 | 0.2241 | 0.2265 | 0.2590 |
| detect | image | 48 | 53.4705 | 55.1083 | 65.2157 |
| align | face | 51 | 0.0599 | 0.0758 | 0.1835 |
| embed_single | face | 51 | 31.7374 | 34.5404 | 52.9089 |
| decode_plus_infer_single | image | 48 | 122.3901 | 129.3392 | 178.9249 |

## Batch scaling

| Kind | Batch size | Seconds | Seconds / image | Seconds / face | Faces / image |
| --- | --- | --- | --- | --- | --- |
| infer_items | 1 | 2.0414 | 0.1276 | 0.1201 | 1.0625 |
| infer_items | 2 | 2.0328 | 0.1271 | 0.1196 | 1.0625 |
| infer_items | 4 | 1.8323 | 0.1145 | 0.1078 | 1.0625 |
| infer_items | 8 | 1.5382 | 0.0961 | 0.0905 | 1.0625 |
| embed_crops | 1 | 0.0321 | n/a | 0.0321 | n/a |
| embed_crops | 4 | 0.1570 | n/a | 0.0393 | n/a |
| embed_crops | 16 | 0.4950 | n/a | 0.0309 | n/a |
| embed_crops | 32 | 0.9953 | n/a | 0.0311 | n/a |
| embed_crops | 64 | 1.9818 | n/a | 0.0310 | n/a |

## Scalability

| Kind | Algorithm | N | Pairs | Seconds | Pairwise F1 | Noise rate | RSS MB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| pair_verification_metrics | pair_scores_and_verification_metrics | 300 | 44850 | 0.0539 | n/a | n/a | n/a |
| pair_verification_metrics | pair_scores_and_verification_metrics | 1000 | 499500 | 0.4484 | n/a | n/a | n/a |
| pair_verification_metrics | pair_scores_and_verification_metrics | 2000 | 1999000 | 2.5858 | n/a | n/a | n/a |
| clustering_algorithm | experimental_connected_components | 300 | n/a | 0.0016 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_reference_centroid_grouper | 300 | n/a | 0.0046 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_agglomerative_average | 300 | n/a | 0.0271 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_connected_components | 1000 | n/a | 0.0069 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_reference_centroid_grouper | 1000 | n/a | 0.0181 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_agglomerative_average | 1000 | n/a | 0.0112 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_connected_components | 3000 | n/a | 0.1164 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_reference_centroid_grouper | 3000 | n/a | 0.0712 | 1.0000 | 0.0000 | n/a |
| clustering_algorithm | experimental_agglomerative_average | 3000 | n/a | 0.2100 | 1.0000 | 0.0000 | n/a |

## Nextcloud Recognize PHP HDBSCAN scaling (actual PHP core)

| N | Dim | min cluster | min sample | Wall s | PHP s | Peak memory MB | Clusters | Noise rate | Pairwise F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 120 | 512 | 3 | 2 | 0.1871 | 0.0674 | 8.0000 | 12 | 0.0000 | 1.0000 |
| 240 | 512 | 3 | 3 | 0.3458 | 0.2511 | 12.4648 | 24 | 0.0000 | 1.0000 |
| 480 | 512 | 4 | 3 | 1.0768 | 0.9275 | 24.9297 | 48 | 0.0000 | 1.0000 |

## Notes

- All stage timings use the production `classifiers.face.FacePipeline` methods.
- Decode timing includes PIL EXIF handling/JPEG draft downscale and OpenCV conversion.
- `infer_items` batch timing includes detection, alignment and embedding of all faces.
- PHP HDBSCAN timings include JSON serialisation and subprocess overhead; PHP time is measured inside PHP.
- Scalability synthetic embeddings are random unit-normalized cluster vectors for timing only.

## Artifacts

- `summary.json`
- `provenance.json`
- `stage_latency.csv`
- `batch_scaling.csv`
- `scaling_metrics.csv`
- `scaling_clustering.csv`
- `scaling_php_clustering.csv`
- `benchmark_stages.png`
- `benchmark_batch_scaling.png`
- `benchmark_scaling.png`
