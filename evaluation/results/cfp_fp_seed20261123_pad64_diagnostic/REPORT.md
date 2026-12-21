# Face recognition evaluation: `cfp_fp_seed20261123_pad64_diagnostic`

- Protocol: `cfp-fp`
- Generated (UTC): 2026-12-19T17:10:49.735641+00:00
- Score transform: clip(cosine, 0, 1) (SchBenedikt/face v1.2.0 convention)
- Input preprocessing (DIAGNOSTIC ONLY, not production): 64px neutral gray border before the production pipeline

## Dataset and processing

| Field | Value |
| --- | --- |
| dataset | CFP frontal-profile (FP) verification protocol |
| seed | 20261123 |
| items in sample | 1699 |
| identities in sample | n/a |
| pairs requested | 1000 |
| images considered | 1699 |
| images embedded | 1620 |
| identities embedded | 483 |
| no face | 79 |
| unreadable | 0 |
| embedding errors | 0 |
| images with multiple faces | 4 |
| cache hits | 0 |
| processing seconds | 215.6600 |

## Verification (all scored pairs)

| Pairs | Same | Different | AUC | Average precision | EER | EER threshold |
| --- | --- | --- | --- | --- | --- | --- |
| 911 | 451 | 460 | 0.9990 | 0.9992 | 0.0088 | 0.1551 |

### Threshold sweep (selected rows; full table in threshold_sweep.csv)

| Threshold | Accepted same | Same total | TAR | Accepted different | Different total | FAR | Balanced acc. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1000 | 448 | 451 | 0.9933 | 22 | 460 | 0.0478 | 0.9728 |
| 0.2000 | 444 | 451 | 0.9845 | 1 | 460 | 0.0022 | 0.9912 |
| 0.3000 | 427 | 451 | 0.9468 | 0 | 460 | 0.0000 | 0.9734 |
| 0.4000 | 359 | 451 | 0.7960 | 0 | 460 | 0.0000 | 0.8980 |
| 0.5000 | 233 | 451 | 0.5166 | 0 | 460 | 0.0000 | 0.7583 |
| 0.6000 | 84 | 451 | 0.1863 | 0 | 460 | 0.0000 | 0.5931 |
| 0.7000 | 6 | 451 | 0.0133 | 0 | 460 | 0.0000 | 0.5067 |
| 0.8000 | 0 | 451 | 0.0000 | 0 | 460 | 0.0000 | 0.5000 |
| 0.9000 | 0 | 451 | 0.0000 | 0 | 460 | 0.0000 | 0.5000 |

### TAR at target FAR

| Target FAR | TAR | Observed FAR | Threshold | Supported | Negative pairs | Resolution |
| --- | --- | --- | --- | --- | --- | --- |
| 0.0100 | 0.9911 | 0.0087 | 0.1551 | yes | 460 | 0.0022 |
| 0.0010 | 0.9778 | 0.0000 | 0.2351 | no | 460 | 0.0022 |
| 0.0001 | 0.9778 | 0.0000 | 0.2351 | no | 460 | 0.0022 |
| 0.0000 | 0.9778 | 0.0000 | 0.2351 | no | 460 | 0.0022 |

- Caveat for FAR 0.001: Only 460 negative pairs are available (empirical FAR resolution 0.00217391); target FAR 0.001 needs at least 1000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

- Caveat for FAR 0.0001: Only 460 negative pairs are available (empirical FAR resolution 0.00217391); target FAR 0.0001 needs at least 10000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

- Caveat for FAR 1e-05: Only 460 negative pairs are available (empirical FAR resolution 0.00217391); target FAR 1e-05 needs at least 100000 negative pairs. The observed operating point is reported for completeness but is not statistically resolved.

## Bootstrap confidence intervals

| Unit | Groups | Resamples | AUC 95% CI | EER 95% CI | TAR@0.4 CI | FAR@0.4 CI |
| --- | --- | --- | --- | --- | --- | --- |
| groups | 10 | 1000 | [0.9976363420635234, 0.9999700366759294] | [0.0022228531623875512, 0.01862718488030423] | [0.7573679584193228, 0.8300507439580287] | [0.0, 0.0] |

- Group-level bootstrap resamples the supplied groups with replacement.

## Per-group / per-fold metrics

| Group | Pairs | Same | Different | AUC | AP | EER | EER thr. |
| --- | --- | --- | --- | --- | --- | --- | --- |
| fold_01 | 86 | 41 | 45 | 1.0000 | 1.0000 | 0.0000 | 0.2498 |
| fold_02 | 83 | 41 | 42 | 1.0000 | 1.0000 | 0.0000 | 0.2159 |
| fold_03 | 95 | 48 | 47 | 0.9925 | 0.9946 | 0.0211 | 0.1178 |
| fold_04 | 92 | 45 | 47 | 0.9991 | 0.9990 | 0.0217 | 0.0979 |
| fold_05 | 95 | 48 | 47 | 1.0000 | 1.0000 | 0.0000 | 0.1770 |
| fold_06 | 92 | 46 | 46 | 1.0000 | 1.0000 | 0.0000 | 0.2128 |
| fold_07 | 94 | 47 | 47 | 1.0000 | 1.0000 | 0.0000 | 0.1903 |
| fold_08 | 95 | 45 | 50 | 1.0000 | 1.0000 | 0.0000 | 0.2351 |
| fold_09 | 89 | 44 | 45 | 0.9980 | 0.9980 | 0.0449 | 0.1746 |
| fold_10 | 90 | 46 | 44 | 1.0000 | 1.0000 | 0.0000 | 0.2657 |

## Skipped pairs

- Scored: 911 / 1000
- Skipped: 89 ({'left_no_face': 35, 'right_no_face': 54})

## Artifacts

- `manifest.json`
- `provenance.json`
- `summary.json`
- `roc.csv`
- `pr.csv`
- `threshold_sweep.csv`
- `verification_pairs.csv`
- `per_fold_metrics.csv`
- `tar_at_far.csv`
- `bootstrap.json`
- `verification_roc_pr.png`
- `verification_thresholds.png`
- `verification_score_summary.png`
