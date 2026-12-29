# Face recognition evaluation: `lfw_10_per_identity_redo2026`

- Protocol: `labeled-dir`
- Generated (UTC): 2026-12-19T19:07:06.033061+00:00
- Score transform: clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)

## Dataset and processing

| Field | Value |
| --- | --- |
| dataset | labeled directory |
| seed | 2026 |
| items in sample | n/a |
| identities in sample | n/a |
| pairs requested | n/a |
| images considered | 150 |
| images embedded | 150 |
| identities embedded | 15 |
| no face | 0 |
| unreadable | 0 |
| embedding errors | 0 |
| images with multiple faces | 24 |
| cache hits | 0 |
| processing seconds | 140.5870 |

## Retrieval

| Queries | Identities | Usable images | Top-1 | Top-5 | MRR | mAP | Top-1 errors |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 150 | 15 | 150 | 0.9933 | 0.9933 | 0.9934 | 0.9877 | 1 |

## Verification (all scored pairs)

| Pairs | Same | Different | AUC | Average precision | EER | EER threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 11175 | 675 | 10500 | 0.9906 | 0.9871 | 0.0133 | 0.1547 |

### Threshold sweep (selected rows; full table in threshold_sweep.csv)

| Threshold | Accepted same | Same total | TAR | Accepted different | Different total | FAR | Balanced acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 666 | 675 | 0.9867 | 771 | 10500 | 0.0734 | 0.9566 |
| 0.2000 | 666 | 675 | 0.9867 | 30 | 10500 | 0.0029 | 0.9919 |
| 0.3000 | 665 | 675 | 0.9852 | 10 | 10500 | 0.0010 | 0.9921 |
| 0.4000 | 660 | 675 | 0.9778 | 10 | 10500 | 0.0010 | 0.9884 |
| 0.5000 | 637 | 675 | 0.9437 | 3 | 10500 | 0.0003 | 0.9717 |
| 0.6000 | 571 | 675 | 0.8459 | 0 | 10500 | 0.0000 | 0.9230 |
| 0.7000 | 298 | 675 | 0.4415 | 0 | 10500 | 0.0000 | 0.7207 |
| 0.8000 | 20 | 675 | 0.0296 | 0 | 10500 | 0.0000 | 0.5148 |
| 0.9000 | 0 | 675 | 0.0000 | 0 | 10500 | 0.0000 | 0.5000 |

### TAR at target FAR

| Target FAR | TAR | Observed FAR | Threshold | Supported | Negative pairs | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 0.9867 | 0.0010 | 0.2840 | yes | 10500 | 0.0001 |
| 0.0010 | 0.9867 | 0.0010 | 0.2840 | yes | 10500 | 0.0001 |
| 0.0001 | 0.9407 | 0.0001 | 0.5251 | yes | 10500 | 0.0001 |
| 0.0000 | 0.9156 | 0.0000 | 0.5610 | no | 10500 | 0.0001 |

- Caveat for FAR 1e-05: Only 10500 negative pairs are available (empirical FAR resolution 9.52381e-05); target FAR 1e-05 needs at least 100000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

## Bootstrap confidence intervals

| Unit | Groups | Resamples | AUC 95% CI | EER 95% CI | TAR@0.4 CI | FAR@0.4 CI |
| --- | --- | --- | --- | --- | --- | --- |
| groups | 120 | 1000 | [0.9693729288718937, 1.0] | [0.0, 0.04284366576819405] | [0.9462896825396826, 1.0] | [0.0, 0.0029133352370074236] |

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
