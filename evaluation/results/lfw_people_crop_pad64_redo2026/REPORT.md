# Face recognition evaluation: `lfw_people_crop_pad64_redo2026`

- Protocol: `lfw-people`
- Generated (UTC): 2026-12-19T19:04:26.517118+00:00
- Score transform: clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)
- Input preprocessing (DIAGNOSTIC ONLY, not production): 64px neutral gray border before the production pipeline

## Dataset and processing

| Field | Value |
| --- | --- |
| dataset | LFW people retrieval sample |
| seed | 2026 |
| items in sample | 300 |
| identities in sample | 62 |
| pairs requested | n/a |
| images considered | 300 |
| images embedded | 300 |
| identities embedded | 62 |
| no face | 0 |
| unreadable | 0 |
| embedding errors | 0 |
| images with multiple faces | 0 |
| cache hits | 0 |
| processing seconds | 154.0810 |

## Retrieval

| Queries | Identities | Usable images | Top-1 | Top-5 | MRR | mAP | Top-1 errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 300 | 62 | 300 | 0.9967 | 0.9967 | 0.9967 | 0.9935 | 1 |

## Verification (all scored pairs)

| Pairs | Same | Different | AUC | Average precision | EER | EER threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 44850 | 580 | 44270 | 0.9962 | 0.9933 | 0.0069 | 0.1685 |

### Threshold sweep (selected rows; full table in threshold_sweep.csv)

| Threshold | Accepted same | Same total | TAR | Accepted different | Different total | FAR | Balanced acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 576 | 580 | 0.9931 | 3056 | 44270 | 0.0690 | 0.9620 |
| 0.2000 | 576 | 580 | 0.9931 | 113 | 44270 | 0.0026 | 0.9953 |
| 0.3000 | 576 | 580 | 0.9931 | 0 | 44270 | 0.0000 | 0.9966 |
| 0.4000 | 571 | 580 | 0.9845 | 0 | 44270 | 0.0000 | 0.9922 |
| 0.5000 | 541 | 580 | 0.9328 | 0 | 44270 | 0.0000 | 0.9664 |
| 0.6000 | 410 | 580 | 0.7069 | 0 | 44270 | 0.0000 | 0.8534 |
| 0.7000 | 154 | 580 | 0.2655 | 0 | 44270 | 0.0000 | 0.6328 |
| 0.8000 | 12 | 580 | 0.0207 | 0 | 44270 | 0.0000 | 0.5103 |
| 0.9000 | 0 | 580 | 0.0000 | 0 | 44270 | 0.0000 | 0.5000 |

### TAR at target FAR

| Target FAR | TAR | Observed FAR | Threshold | Supported | Negative pairs | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 0.9931 | 0.0000 | 0.3527 | yes | 44270 | 0.0000 |
| 0.0010 | 0.9931 | 0.0000 | 0.3527 | yes | 44270 | 0.0000 |
| 0.0001 | 0.9931 | 0.0000 | 0.3527 | yes | 44270 | 0.0000 |
| 0.0000 | 0.9931 | 0.0000 | 0.3527 | no | 44270 | 0.0000 |

- Caveat for FAR 1e-05: Only 44270 negative pairs are available (empirical FAR resolution 2.25887e-05); target FAR 1e-05 needs at least 100000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

## Bootstrap confidence intervals

| Unit | Groups | Resamples | AUC 95% CI | EER 95% CI | TAR@0.4 CI | FAR@0.4 CI |
| --- | --- | --- | --- | --- | --- | --- |
| groups | 1953 | 1000 | [0.9874887149513673, 1.0] | [0.0, 0.022890959284317905] | [0.9668593519057643, 0.9975781854111178] | [0.0, 0.0] |

- Identity-pair group bootstrap resamples all pairs between each identity pair together, preserving within-identity and cross-identity pair correlation.

## Artifacts

- `manifest.json`
- `provenance.json`
- `summary.json`
- `retrieval_per_identity.csv`
- `retrieval_errors.csv`
- `threshold_sweep.csv`
- `tar_at_far.csv`
- `roc.csv`
- `pr.csv`
- `verification_pairs.csv`
- `bootstrap.json`
- `verification_roc_pr.png`
- `verification_thresholds.png`
- `verification_score_summary.png`
