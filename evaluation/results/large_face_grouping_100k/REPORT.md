# Large-scale anonymized face grouping evaluation: `large_face_grouping_100k`

> Note: this is the original benchmark run (2026-12-19). A follow-up run [`large_face_grouping_100k_solution`](../large_face_grouping_100k_solution/REPORT.md) adds the proposed experimental kNN graph grouper and the updated comparison (1,667 groups, 19.70% split identities, 4.70% noise, 99.01% precision). The overview [`face_evaluation_problems_overview.md`](../face_evaluation_problems_overview.md), the interactive story [`grouping_problems_visualization.html`](../grouping_problems_visualization.html) and the PR visual [`pr_visuals/current_vs_improved_grouping.png`](../pr_visuals/current_vs_improved_grouping.png) include the new results; the measured numbers below for this run are unchanged.

- Generated (UTC): 2026-12-19T21:44:14.510980+00:00
- Dataset: **100,000 aligned face images**, **1,650 anonymized identities** (`subject_XXXX`).
- Source: CASIA-WebFace parquet shards; embedding protocol: `aligned_112x112_crop_skip_detector` (production `buffalo_l` ArcFace recognition model).
- Focus: does one real identity stay in **one** predicted group, or is it split into two or more groups / left ungrouped?

## Executive summary

- **Hybrid grouper (active 0.37/0.05) on 100,000 images:** keeps **92.68%** of same-identity face pairs together (misses 7.32% of same-identity pairs), leaves 0.00% faces ungrouped, and keeps 432/1,650 (26.18%) identities in exactly one group; pairwise precision 76.58%, F1 0.8386.
- **Hybrid grouper tuned (0.45/0.05) on 100,000 images:** keeps **90.39%** of same-identity face pairs together, leaves 0.00% faces ungrouped, keeps 338/1,650 (20.48%) identities in one group; pairwise precision **99.29%**, F1 **0.9463**.
- **Current Recognize PHP HDBSCAN on the same kind of data (n=2,000 subset):** keeps only **30.06%** of same-identity pairs together, leaves **87.15%** faces ungrouped (noise), and keeps only **13/902** (1.44%) identities in one group.
- **Current Recognize PHP HDBSCAN on all 100,000 images:** status **`timeout`** after 167s (timeout 120s). A single production pass cannot complete at this scale within the timeout.

## Same-face grouping table

| Configuration | Same-face pairs kept | Same-face pairs missed | Identities in one group | Split into 2+ groups | Ungrouped faces (noise) | Pairwise precision | Pairwise F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN (n=300) | 0.00% | 100.00% | 0.00% | 0.00% | 100.00% | n/a | n/a |
| Current PHP HDBSCAN (n=1000) | 33.60% | 66.40% | 1.81% | 0.00% | 89.00% | 98.83% | 0.5015 |
| Current PHP HDBSCAN (n=2000) | 30.06% | 69.94% | 1.44% | 0.00% | 87.15% | 99.54% | 0.4617 |
| Hybrid active (n=100000) | 92.68% | 7.32% | 26.18% | 73.82% | 0.00% | 76.58% | 0.8386 |
| Hybrid tuned (n=100000) | 90.39% | 9.61% | 20.48% | 79.52% | 0.00% | 99.29% | 0.9463 |

![Same-face grouping comparison](same_face_grouping_comparison.png)

![Identity group count histogram](identity_group_count_histogram.png)

![Current PHP HDBSCAN scaling](current_php_hdbscan_scaling.png)

## Paired comparison on identical subsets

### n=300 (identical subset)

| Configuration | Same-face pairs kept | Identities in one group | Split into 2+ groups | Ungrouped faces (noise) | False-merge clusters | Pairwise precision | Pairwise F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 0.00% | 0/258 (0.00%) | 0.00% | 100.00% | 0 | n/a | n/a |
| Hybrid active | 76.09% | 247/258 (95.74%) | 4.26% | 0.00% | 0 | 100.00% | 0.8642 |
| Hybrid tuned | 73.91% | 246/258 (95.35%) | 4.65% | 0.00% | 0 | 100.00% | 0.8500 |

### n=1000 (identical subset)

| Configuration | Same-face pairs kept | Identities in one group | Split into 2+ groups | Ungrouped faces (noise) | False-merge clusters | Pairwise precision | Pairwise F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 33.60% | 11/608 (1.81%) | 0.00% | 89.00% | 1 | 98.83% | 0.5015 |
| Hybrid active | 88.10% | 568/608 (93.42%) | 6.58% | 0.00% | 1 | 99.55% | 0.9347 |
| Hybrid tuned | 79.10% | 535/608 (87.99%) | 12.01% | 0.00% | 1 | 99.50% | 0.8814 |

### n=2000 (identical subset)

| Configuration | Same-face pairs kept | Identities in one group | Split into 2+ groups | Ungrouped faces (noise) | False-merge clusters | Pairwise precision | Pairwise F1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Current PHP HDBSCAN | 30.06% | 13/902 (1.44%) | 0.00% | 87.15% | 1 | 99.54% | 0.4617 |
| Hybrid active | 89.65% | 803/902 (89.02%) | 10.98% | 0.00% | 7 | 98.63% | 0.9392 |
| Hybrid tuned | 83.97% | 743/902 (82.37%) | 17.63% | 0.00% | 3 | 99.59% | 0.9111 |

## Current production scaling

| Points | Status | Runtime (s) | Same-face pairs kept | Ungrouped faces (noise) | Identities in one group |
| --- | --- | --- | --- | --- | --- |
| 300 | completed | 0.83 | 0.00% | 100.00% | 0/258 |
| 1000 | completed | 4.48 | 33.60% | 89.00% | 11/608 |
| 2000 | completed | 17.10 | 30.06% | 87.15% | 13/902 |
| 100000 | timeout | 167.00 | n/a | n/a | n/a |

## Method notes and caveats

- Images are already aligned 112×112 CASIA-WebFace crops embedded with the production `buffalo_l` ArcFace model; detection and alignment are excluded so this is a grouping benchmark, not a detector benchmark. This makes the comparison honest for the grouping question: all methods receive the exact same embeddings.
- Identity names/numbers are removed; all outputs use `subject_XXXX` anonymous ids. Scoring needs the labels, but no method receives them as input.
- `same_identity_pair_recall` is the fraction of all same-identity image pairs placed into the same predicted group; `identities_intact_single_group` requires every image of an identity in exactly one group with no ungrouped faces. Noise/unclustered faces are treated as separate singleton groups for these metrics, which matches Recognize's convention.
- The current production PHP HDBSCAN is single-pass evaluated on deterministic subsets and attempted on the full set with a hard timeout. Production runs it in batches; batching is known to fragment identities further. Hybrid active is the latest local SchBenedikt/face setting threshold=0.37, margin=0.05, core_min_size=3. Hybrid tuned uses a stricter threshold=0.45, margin=0.05 to suppress false-merge chains at 100k scale while keeping the same-face pair recall high.
- CASIA-WebFace labels are web-collected and may contain label noise; absolute numbers are therefore not deployment accuracy claims.

Artifacts: `summary.json`, `provenance.json`, `grouping_comparison.csv`, `per_identity_grouping.csv`, and PNG charts.
