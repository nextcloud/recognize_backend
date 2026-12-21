# Improved face grouping evaluation: `large_face_grouping_100k_solution`

- Generated (UTC): 2026-12-20T08:12:20.974274+00:00
- Dataset: **100,000 aligned face images**, **1,650 anonymized identities** (`subject_XXXX`).
- Source: CASIA-WebFace parquet shards; embedding protocol: `aligned_112x112_crop_skip_detector` (production `buffalo_l` ArcFace recognition model).
- Focus: keep each identity in **one** group instead of splitting it into extra groups, while keeping high pairwise precision.
- Proposed system: **experimental exact kNN graph grouper** (`evaluation/clustering/graph_grouper.py`), not production code.

## Executive summary

- **kNN graph grouper (k=10, threshold=0.45, core_min_size=5) on 100,000 images:** creates **1,667 groups** for 1,650 true identities (1.01 groups per identity), keeps **92.08%** of same-face pairs together, pairwise precision **99.01%**, pairwise F1 **0.9542**, leaves **4.70%** faces ungrouped, and keeps **80.06%** of identities with exactly one assigned group (noise faces allowed). 19.70% of identities still have faces in 2+ groups.
- **Hybrid tuned 0.45/0.05 on 100,000 images:** 6,692 groups (4.06 per identity), pairwise precision 99.29%, recall 90.39%, **79.52%** of identities split into 2+ groups.
- **Hybrid active 0.37/0.05 on 100,000 images:** 5,071 groups (3.07 per identity), pairwise precision 76.58%, recall 92.68%, **73.82%** of identities split into 2+ groups.
- **Current Recognize PHP HDBSCAN on the identical 2,000-face subset:** 36 non-noise groups for 902 identities, **87.15%** faces ungrouped, only **4.10%** identities with one assigned group and 0.00% split.
- **Current Recognize PHP HDBSCAN on all 100,000 images:** status **`timeout`** after 138s (timeout 120s).

## Full 100,000-face comparison

| Configuration | Faces | Groups | Same-face pairs kept | Precision | F1 | One assigned group | Fully intact | Split 2+ groups | Ungrouped (noise) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN (2,000-face subset) | 2,000 | 36 | 30.06% | 99.54% | 0.4617 | 4.10% | 1.44% | 0.00% | 87.15% |
| Hybrid active 0.37/0.05 (100k) | 100,000 | 5,071 | 92.68% | 76.58% | 0.8386 | 26.18% | 26.18% | 73.82% | 0.00% |
| Hybrid tuned 0.45/0.05 (100k) | 100,000 | 6,692 | 90.39% | 99.29% | 0.9463 | 20.48% | 20.48% | 79.52% | 0.00% |
| kNN graph grouper 0.45 (100k) | 100,000 | 1,667 | 92.08% | 99.01% | 0.9542 | 80.06% | 21.15% | 19.70% | 4.70% |

“One assigned group” means all assigned faces of an identity are in exactly one group; ungrouped (noise) faces are allowed. “Fully intact” requires every face assigned and in exactly one group. “Split 2+ groups” counts identities whose faces are assigned to two or more groups.

![Solution comparison](solution_grouping_comparison.png)

![Predicted groups vs identities](solution_groups_vs_identities.png)

![Identity group histogram](solution_identity_group_histogram.png)

![Flow diagram](solution_flow_diagram.png)

## Threshold sweep of the kNN graph grouper (100,000 faces)

| Threshold | Groups | Pairs kept | Precision | F1 | One assigned group | Fully intact | Split 2+ groups | Noise | Mixed clusters |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.35 | 1,344 | 93.87% | 5.33% | 0.1010 | 69.33% | 30.12% | 30.55% | 3.01% | 394 |
| 0.40 | 1,617 | 93.30% | 90.16% | 0.9170 | 77.58% | 26.79% | 22.18% | 3.71% | 342 |
| 0.45 | 1,667 | 92.08% | 99.01% | 0.9542 | 80.06% | 21.15% | 19.70% | 4.70% | 298 |
| 0.50 | 1,671 | 89.49% | 99.42% | 0.9420 | 82.61% | 14.85% | 17.09% | 6.74% | 260 |
| 0.55 | 1,681 | 84.46% | 99.54% | 0.9138 | 85.27% | 9.33% | 13.88% | 10.43% | 198 |
| 0.60 | 1,689 | 75.77% | 99.67% | 0.8609 | 86.30% | 5.03% | 11.52% | 16.94% | 135 |

![Threshold sweep](solution_threshold_sweep.png)

## Core-min-size sweep (threshold fixed)

A fixed core minimum avoids the library-size dependent minimum of the production path. A larger minimum removes tiny outlier components (fewer split groups) at the cost of more ungrouped faces; small libraries with few photos per person may need a smaller value such as 2 or 3.

| core_min_size | Groups | Pairs kept | Precision | One assigned group | Split 2+ groups | Noise |
| --- | --- | --- | --- | --- | --- | --- |
| 2 | 1,910 | 92.08% | 99.01% | 69.52% | 30.42% | 4.15% |
| 3 | 1,720 | 92.08% | 99.01% | 77.09% | 22.79% | 4.53% |
| 5 | 1,667 | 92.08% | 99.01% | 80.06% | 19.70% | 4.70% |

## Paired comparison on identical subsets

### n=300 (identical subset)

| Configuration | Groups | Pairs kept | Precision | One assigned group | Split 2+ groups | Noise |
| --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 0 | 0.00% | n/a | 0.00% | 0.00% | 100.00% |
| Hybrid active | 269 | 76.09% | 100.00% | 95.74% | 4.26% | 0.00% |
| Hybrid tuned | 270 | 73.91% | 100.00% | 95.35% | 4.65% | 0.00% |
| kNN graph grouper | 0 | 0.00% | n/a | 0.00% | 0.00% | 100.00% |

### n=1,000 (identical subset)

| Configuration | Groups | Pairs kept | Precision | One assigned group | Split 2+ groups | Noise |
| --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 21 | 33.60% | 98.83% | 3.62% | 0.00% | 89.00% |
| Hybrid active | 650 | 88.10% | 99.55% | 93.42% | 6.58% | 0.00% |
| Hybrid tuned | 688 | 79.10% | 99.50% | 87.99% | 12.01% | 0.00% |
| kNN graph grouper | 15 | 35.45% | 100.00% | 2.47% | 0.00% | 90.40% |

### n=2,000 (identical subset)

| Configuration | Groups | Pairs kept | Precision | One assigned group | Split 2+ groups | Noise |
| --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 36 | 30.06% | 99.54% | 4.10% | 0.00% | 87.15% |
| Hybrid active | 1004 | 89.65% | 98.63% | 89.02% | 10.98% | 0.00% |
| Hybrid tuned | 1081 | 83.97% | 99.59% | 82.37% | 17.63% | 0.00% |
| kNN graph grouper | 70 | 55.61% | 99.57% | 7.87% | 0.00% | 75.90% |

## Why this reduces duplicate groups

- No greedy centroid assignment: the hybrid grouper assigns faces one by one in sorted-id order and creates a new cluster when a face misses the threshold or is ambiguous; at 100k that produced 3.07–4.06 groups per identity. The kNN graph links faces only by high-similarity neighbour edges.
- No library-size minimum cluster size: identities with fewer faces are not excluded by a growing minimum; only components smaller than 5 faces are left ungrouped.
- Ambiguous faces become ungrouped instead of a separate tiny group. At the measured threshold 4.70% of faces are ungrouped; diagnostic analysis showed that about 64% of these outlier faces have no same-identity face among their top-30 neighbours at all, so many are likely extreme or label-noisy faces rather than clusters that were split.
- Scaling: exact top-k neighbour search took 120.4s on the reference CPU host (no GPU); graph construction and component labelling under a second after neighbours.

## Method notes and caveats

- Images are aligned 112×112 CASIA-WebFace crops embedded with the production `buffalo_l` ArcFace model; detection and alignment are excluded. The benchmark is grouping-only on identical embeddings for all methods.
- CASIA-WebFace labels are web-collected and may contain label noise. The strict “fully intact” metric requires every face of an identity in one group with no ungrouped faces and is bounded by such outliers; “one assigned group (noise allowed)” shows the grouping result without that penalty.
- The kNN graph grouper is an experimental evaluation prototype, not production code. It was evaluated on one host (CPU only), with exact neighbour search on 100k points; memory and runtime on other hardware are not measured.
- No end-to-end Nextcloud server/DB/API/queue/ACL test is included; the production PHP HDBSCAN and batch workflow are unchanged.
- Threshold, k and core_min_size were evaluated on this same benchmark; results are in-sample tuning and not an independent validation.

Artifacts: `summary.json`, `provenance.json`, `grouping_solution_comparison.csv`, `graph_threshold_sweep.csv`, `graph_core_min_sweep.csv`, `per_identity_grouping.csv`, and PNG charts.
