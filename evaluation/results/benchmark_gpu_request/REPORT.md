# Face pipeline benchmark: `benchmark_gpu_request`

- Generated (UTC): 2026-12-19T17:12:47.063682+00:00
- Model load seconds: 1.4229572429321706
- GPU status: `gpu_unavailable_cpu_fallback`
- GPU note: CUDAExecutionProvider is not active; torch/torch.cuda or onnxruntime-gpu is unavailable, so the production device helper selected CPU.
- Active providers: `{'detection': ['CPUExecutionProvider'], 'recognition': ['CPUExecutionProvider']}`; ORT available: `['AzureExecutionProvider', 'CPUExecutionProvider']`

## Stage latency

| Stage | Unit | Samples | Median ms | Mean ms | P95 ms |
| --- | --- | --- | --- | --- | --- |
| decode | image | 4 | 0.3466 | 0.6493 | 1.4200 |
| detect | image | 4 | 50.6397 | 51.4270 | 53.7565 |
| align | face | 4 | 0.1188 | 4.9362 | 16.5275 |
| embed_single | face | 4 | 31.7328 | 32.3499 | 34.5802 |
| decode_plus_infer_single | image | 4 | 105.6646 | 108.7257 | 117.4319 |

## Batch scaling

| Kind | Batch size | Seconds | Seconds / image | Seconds / face | Faces / image |
| --- | --- | --- | --- | --- | --- |
| infer_items | 1 | 0.4354 | 0.1088 | 0.1088 | 1.0000 |
| infer_items | 2 | 0.4480 | 0.1120 | 0.1120 | 1.0000 |
| infer_items | 4 | 0.4139 | 0.1035 | 0.1035 | 1.0000 |
| infer_items | 8 | 0.3617 | 0.0904 | 0.0904 | 1.0000 |
| embed_crops | 1 | 0.0303 | n/a | 0.0303 | n/a |
| embed_crops | 4 | 0.1455 | n/a | 0.0364 | n/a |
| embed_crops | 16 | 0.5398 | n/a | 0.0337 | n/a |
| embed_crops | 32 | 0.9853 | n/a | 0.0308 | n/a |
| embed_crops | 64 | 1.9403 | n/a | 0.0303 | n/a |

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
