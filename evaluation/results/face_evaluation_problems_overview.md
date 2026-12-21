<!-- SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors -->
<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->

# Face evaluation: concrete problems and scope

All identity names are removed; results use anonymized `subject_XXXX` ids. Full evidence is in the linked reports and the interactive HTML story.

## 1. Current grouping fails at scale

Current Recognize PHP HDBSCAN on 100,000 aligned CASIA-WebFace faces (1,650 identities, production `buffalo_l` embeddings, grouping-only):

| Subset | Same-face pairs kept | One assigned group (noise allowed) | Fully intact (no noise) | Noise faces | Result |
|---|---:|---:|---:|---:|---|
| n=300 | 0.00% | 0/258 (0.00%) | 0/258 (0.00%) | 100.00% | all identities ungrouped |
| n=1,000 | 33.60% | 22/608 (3.62%) | 11/608 (1.81%) | 89.00% | most faces ungrouped |
| n=2,000 | 30.06% | 37/902 (4.10%) | 13/902 (1.44%) | 87.15% | 69.94% of same-face pairs separated |
| n=100,000 | timeout | n/a | n/a | n/a | hits the 120 s limit (~139 s in the follow-up run, 167 s in the first run) |

“One assigned group” means all assigned faces of an identity are in exactly one predicted group, while ungrouped (noise) faces are allowed. “Fully intact” requires every face of an identity to be assigned to that one group with no noise faces.

## 2. Structural defect: minimum cluster size excludes small identities

The PHP HDBSCAN minimum cluster size grows with the library: 3 at n=300, 4 at n=1,000, 5 at n=2,000. A person with fewer faces than the minimum cannot form a single-person cluster in a single pass and becomes noise.

| Subset | Minimum size | Identities below minimum | Faces in those identities | Identities with ungrouped faces |
|---|---:|---:|---:|---:|
| n=300 | 3 | 254/258 (98.45%) | 288/300 (96.0%) | 254/254 |
| n=1,000 | 4 | 567/608 (93.26%) | 789/1,000 (78.9%) | 566/567 |
| n=2,000 | 5 | 812/902 (90.02%) | 1,383/2,000 (69.2%) | 811/812 |

This is a structural failure for small libraries, families and people with few photos, not just an unlucky sample.

## 3. Emulated production batching makes grouping much worse

Real PHP HDBSCAN inside an emulated Recognize batch workflow on 296 full-frame LFW faces (batches of 120, overlap voting; not a 100k run, not a full Nextcloud server test):

| Stage | Cumulative same-face recall | Cumulative noise | Note |
|---|---:|---:|---|
| Single-pass on same 296 faces | 92.38% | 5.07% | baseline |
| Batch 1 | 73.33% | 49.17% | 19 PHP clusters |
| Batch 2 | 46.28% | 56.25% | 21 PHP clusters |
| Batch 3 | 29.79% | 64.53% | 0 PHP clusters; all 56 fresh faces unclustered |

Final result: 25 predicted clusters for 62 identities, 191/296 faces ungrouped, 168/564 same-face pairs kept. Batching is a risk, not a fix.

## 4. Hybrid grouper: better on small subsets, still splits most identities at 100k

Paired on the same 2,000 images: current PHP HDBSCAN keeps 30.06% of same-face pairs, 1.44% of identities intact and 87.15% noise; hybrid active 0.37 keeps 89.65% of same-face pairs, 89.02% intact and 0% noise.

On all 100,000 images:

| Configuration | Same-face pairs kept | Identities in one group | Split 2+ groups | Precision | F1 | Mixed-identity clusters (faces) |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid active 0.37/0.05 | 92.68% | 432/1,650 (26.18%) | 1,218 (73.82%) | 76.58% | 0.8386 | 523 (41,059) |
| Hybrid tuned 0.45/0.05 | 90.39% | 338/1,650 (20.48%) | 1,312 (79.52%) | 99.29% | 0.9463 | 361 (27,959) |

Tuned threshold suppresses false merges but still splits most identities on 100k (6,692 groups for 1,650 identities); the hybrid grouper is not a complete solution. Section 6 evaluates a grouper that avoids duplicate groups.

## 5. Detection problems on tight crops, profiles and hard faces

- **CFP-FP profiles (production):** only 137/1,699 images embedded (8.06%); 1,562 no-face; 0/1,000 verification pairs scored.
- **CFP-FP with diagnostic 64 px padding:** 1,620/1,699 embedded (95.35%); 911/1,000 pairs scored; AUC 0.9990, EER 0.88%. Padding is diagnostic only, outside production.
- **LFW tight center crops (production):** 1/300 embedded (0.33%); 299 no-face.
- **LFW tight crops with diagnostic 64 px padding:** 300/300 embedded; Top-1 99.67%, AUC 0.9962, EER 0.69%.
- **LFW full frame (production):** 296/300 embedded (98.67%); Top-1 98.99%, AUC 0.9914, EER 1.95%; 46 images contained multiple faces and only the largest face was selected.
- **WIDER FACE at production 0.5 cutoff:** overall diagnostic recall 51.42%; heavy blur 29.47%, heavy occlusion 20.45%, partial occlusion 31.09%, faces <10px 3.47%, faces 10–20px 38.46%, clear faces 89.36%. Official AP: easy 0.9477 (0.9225 at cutoff), medium 0.9340 (0.8860), hard 0.8123 (0.6223).

The embedding/verification core is strong on clean full-frame faces; detector edge cases and grouping are the failing areas.

## 6. Proposed grouping system: experimental kNN graph grouper

An experimental exact kNN graph grouper (`evaluation/clustering/graph_grouper.py`, evaluation only, not production) links each face to its top-10 cosine neighbours with similarity >= 0.45 and groups connected components; components with fewer than 5 faces stay ungrouped. On the same 100,000 aligned faces:

| Configuration (100k) | Groups | Groups per identity | Same-face pairs kept | Precision | F1 | One assigned group (noise allowed) | Split 2+ groups | Noise |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Current PHP HDBSCAN (2,000-face subset) | 36 | n/a | 30.06% | 99.54% | 0.4617 | 4.10% | 0.00% | 87.15% |
| Hybrid active 0.37/0.05 | 5,071 | 3.07 | 92.68% | 76.58% | 0.8386 | 26.18% | 73.82% | 0.00% |
| Hybrid tuned 0.45/0.05 | 6,692 | 4.06 | 90.39% | 99.29% | 0.9463 | 20.48% | 79.52% | 0.00% |
| kNN graph grouper 0.45 (proposed) | **1,667** | **1.01** | 92.08% | 99.01% | **0.9542** | **80.06%** | **19.70%** | 4.70% |

Current PHP HDBSCAN times out on all 100,000 faces. The graph grouper nearly eliminates duplicate groups (about one group per identity) and keeps precision around 99%; ambiguous faces become ungrouped instead of separate tiny groups. About 64% of the 4.70% ungrouped faces have no same-identity neighbour among their top-30 neighbours, so many are likely extreme or label-noisy faces. A core-min-size sweep (2/3/5), threshold sweep (0.35–0.60), paired subset comparison and detailed caveats are in the report. The strict “fully intact” share (every face assigned, no noise) is 21.15%; the “one assigned group (noise allowed)” share is 80.06%.

Charts: [`solution_grouping_comparison.png`](large_face_grouping_100k_solution/solution_grouping_comparison.png), [`solution_groups_vs_identities.png`](large_face_grouping_100k_solution/solution_groups_vs_identities.png), [`solution_identity_group_histogram.png`](large_face_grouping_100k_solution/solution_identity_group_histogram.png), [`solution_threshold_sweep.png`](large_face_grouping_100k_solution/solution_threshold_sweep.png), [`solution_flow_diagram.png`](large_face_grouping_100k_solution/solution_flow_diagram.png); updated PR summary visual: [`pr_visuals/current_vs_improved_grouping.png`](pr_visuals/current_vs_improved_grouping.png); updated interactive story: [`grouping_problems_visualization.html`](grouping_problems_visualization.html).

## 7. What is still not covered

- No real-photo production pipeline at 100k (detection/alignment excluded).
- No full Nextcloud server/DB/API/queue/ACL end-to-end run.
- No 100k production batch/incremental run; batching is emulated on 296 LFW faces.
- User feedback constraints (must-link / cannot-link) are not tested.
- CASIA-WebFace labels are web-collected and may contain errors; LFW is small.
- CPU-only host; no GPU or target-server benchmark.

## Sources

- `evaluation/results/large_face_grouping_100k/REPORT.md`
- `evaluation/results/large_face_grouping_100k_solution/REPORT.md` and its CSV/JSON/PNG artifacts
- `evaluation/results/pr_visuals/current_vs_improved_grouping.png` and `current_vs_padding_detection.png`
- `evaluation/results/lfw_fair_comparison_redo2026/REPORT.md`
- `evaluation/results/lfw_full_frame_clustering_redo2026/REPORT.md`
- `evaluation/results/cfp_fp_seed20261123/REPORT.md` and `cfp_fp_seed20261123_pad64_diagnostic/REPORT.md`
- `evaluation/results/lfw_people_crop_redo2026/REPORT.md` and `lfw_people_crop_pad64_redo2026/REPORT.md`
- `evaluation/results/wider_face_val/REPORT.md`
- `evaluation/results/grouping_problems_visualization.html`
