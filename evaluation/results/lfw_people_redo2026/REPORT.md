# Face recognition evaluation: `lfw_people_redo2026`

- Protocol: `lfw-people`
- Generated (UTC): 2026-12-19T18:59:50.068920+00:00
- Score transform: clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)

## Dataset and processing

| Field | Value |
| --- | --- |
| dataset | LFW people retrieval sample |
| seed | 2026 |
| items in sample | 300 |
| identities in sample | 62 |
| pairs requested | n/a |
| images considered | 300 |
| images embedded | 296 |
| identities embedded | 62 |
| no face | 4 |
| unreadable | 0 |
| embedding errors | 0 |
| images with multiple faces | 46 |
| cache hits | 0 |
| processing seconds | 310.8080 |

## Retrieval

| Queries | Identities | Usable images | Top-1 | Top-5 | MRR | mAP | Top-1 errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 296 | 62 | 296 | 0.9899 | 0.9899 | 0.9901 | 0.9807 | 3 |

## Verification (all scored pairs)

| Pairs | Same | Different | AUC | Average precision | EER | EER threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 43660 | 564 | 43096 | 0.9914 | 0.9803 | 0.0195 | 0.1318 |

### Threshold sweep (selected rows; full table in threshold_sweep.csv)

| Threshold | Accepted same | Same total | TAR | Accepted different | Different total | FAR | Balanced acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 554 | 564 | 0.9823 | 2497 | 43096 | 0.0579 | 0.9622 |
| 0.2000 | 553 | 564 | 0.9805 | 79 | 43096 | 0.0018 | 0.9893 |
| 0.3000 | 553 | 564 | 0.9805 | 5 | 43096 | 0.0001 | 0.9902 |
| 0.4000 | 552 | 564 | 0.9787 | 5 | 43096 | 0.0001 | 0.9893 |
| 0.5000 | 534 | 564 | 0.9468 | 4 | 43096 | 0.0001 | 0.9734 |
| 0.6000 | 455 | 564 | 0.8067 | 1 | 43096 | 0.0000 | 0.9034 |
| 0.7000 | 223 | 564 | 0.3954 | 0 | 43096 | 0.0000 | 0.6977 |
| 0.8000 | 28 | 564 | 0.0496 | 0 | 43096 | 0.0000 | 0.5248 |
| 0.9000 | 0 | 564 | 0.0000 | 0 | 43096 | 0.0000 | 0.5000 |

### TAR at target FAR

| Target FAR | TAR | Observed FAR | Threshold | Supported | Negative pairs | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 0.9805 | 0.0001 | 0.3526 | yes | 43096 | 0.0000 |
| 0.0010 | 0.9805 | 0.0001 | 0.3526 | yes | 43096 | 0.0000 |
| 0.0001 | 0.9557 | 0.0001 | 0.4867 | yes | 43096 | 0.0000 |
| 0.0000 | 0.5638 | 0.0000 | 0.6625 | no | 43096 | 0.0000 |

- Caveat for FAR 1e-05: Only 43096 negative pairs are available (empirical FAR resolution 2.3204e-05); target FAR 1e-05 needs at least 100000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

## Bootstrap confidence intervals

| Unit | Groups | Resamples | AUC 95% CI | EER 95% CI | TAR@0.4 CI | FAR@0.4 CI |
| --- | --- | --- | --- | --- | --- | --- |
| groups | 1953 | 1000 | [0.9790452071634427, 0.9999844012384516] | [5.779541693978047e-05, 0.04578719421296184] | [0.9531231660798122, 0.9981215056872952] | [0.0, 0.0003506450737111635] |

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
