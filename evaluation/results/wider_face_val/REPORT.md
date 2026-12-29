# Face detection evaluation: `wider_face_val`

- Generated (UTC): 2026-12-19T17:07:23.999833+00:00
- WIDER FACE candidate score cutoff: 0.02
- Production score cutoff: 0.5
- Official protocol: Official WIDER FACE validation protocol: global min-max score normalisation, IoU 0.5 with pixel-inclusive box overlap, official easy/medium/hard ignore indices, 1000-threshold PR grid (1 - t/1000), VOC-style AP.

## Official WIDER FACE validation AP

| Setting | AP (full score range) | AP (>= production threshold) | GT faces | Predictions | Ignored predictions | Evaluated predictions | Images | Images without GT boxes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| easy | 0.9477 | 0.9225 | 7211 | 848102 | 23232 | 824870 | 3226 | 0 |
| medium | 0.9340 | 0.8860 | 13319 | 848102 | 17122 | 830980 | 3226 | 0 |
| hard | 0.8123 | 0.6223 | 31958 | 848102 | 1756 | 846346 | 3226 | 0 |

## Detection processing

| Field | Value |
| --- | --- |
| Images requested | 3226 |
| Images detected | 3226 |
| Detection errors | 0 |
| Unreadable images | 0 |
| Missing images | 0 |
| Total boxes returned | 848102 |
| Boxes >= production threshold | 20864 |
| Cache hits | 0 |
| Detection seconds | 283.0920 |
| Seconds per image | 0.0878 |

## WIDER FACE scenario diagnostics (production score threshold)

- Overall diagnostic recall: 0.5142
- Valid GT faces: 39123, matched: 20116
- Predictions at threshold: 20864, diagnostic precision: 0.964148773006135

| Category | Bucket | GT faces | Matched | Recall |
| --- | --- | --- | --- | --- |
| blur | heavy_blur | 23373 | 6888 | 0.2947 |
| blur | normal_blur | 10381 | 8430 | 0.8121 |
| blur | clear | 5369 | 4798 | 0.8936 |
| expression | typical_expression | 38723 | 19770 | 0.5105 |
| expression | exaggerated_expression | 400 | 346 | 0.8650 |
| illumination | extreme_illumination | 2280 | 1497 | 0.6566 |
| illumination | normal_illumination | 36843 | 18619 | 0.5054 |
| occlusion | no_occlusion | 23434 | 16152 | 0.6893 |
| occlusion | partial_occlusion | 7099 | 2207 | 0.3109 |
| occlusion | heavy_occlusion | 8590 | 1757 | 0.2045 |
| pose | typical_pose | 37486 | 19285 | 0.5145 |
| pose | atypical_pose | 1637 | 831 | 0.5076 |
| face_size | 20_to_40px | 9391 | 7459 | 0.7943 |
| face_size | 10_to_20px | 12236 | 4706 | 0.3846 |
| face_size | lt_10px | 9258 | 321 | 0.0347 |
| face_size | 40_to_80px | 5189 | 4718 | 0.9092 |
| face_size | 80_to_160px | 2035 | 1935 | 0.9509 |
| face_size | ge_160px | 1014 | 977 | 0.9635 |

- Note: Scenario recall uses all valid annotation boxes (invalid=0) and raw detector scores at score_threshold; it is a diagnostic breakdown, not the official easy/medium/hard AP protocol.

## Artifacts

- `summary.json`
- `provenance.json`
- `wider_pr_curves.csv`
- `wider_pr_curves_production_filtered.csv`
- `scenario_diagnostics.csv`
- `manifest.json`
- `detection_wider_pr.png`
- `detection_scenario_recall.png`
