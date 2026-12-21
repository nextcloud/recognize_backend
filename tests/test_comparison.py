# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from evaluation.clustering.schbenedikt_hybrid import (
    group_embeddings,
    run_schbenedikt_hybrid,
)
from evaluation.comparison import (
    clustering_bundle,
    evaluate_vector_system,
    format_group_sizes,
    per_identity_grouping_diagnostics,
)
from evaluation.reporting import (
    plot_detection_framing_comparison,
    plot_grouping_outcome_comparison,
    plot_identity_grouping_examples,
    plot_system_metric_comparison,
    plot_verification_comparison,
)


def test_per_identity_diagnostics_flags_split_noise_and_false_merge():
    truth = ["A"] * 10 + ["B"] * 4 + ["C"] * 3 + ["D"] * 2
    pred = (
        [0, 0, 0, 0, 1, 1, 1, 2, 2, -1]
        + [3, 3, 3, 3]
        + [3, 3, 3]
        + [-1, -1]
    )
    result = per_identity_grouping_diagnostics(truth, pred)
    rows = {row["identity"]: row for row in result["per_identity"]}
    summary = result["summary"]

    row_a = rows["A"]
    assert row_a["faces"] == 10
    assert row_a["predicted_groups_excluding_noise"] == 3
    assert row_a["noise_points"] == 1
    assert row_a["group_sizes_list"] == [4, 3, 2]
    assert row_a["group_sizes"] == "4 + 3 + 2 + noise:1"
    assert row_a["intact_single_group"] is False
    assert row_a["fragmented"] is True
    assert row_a["split_into_multiple_groups"] is True
    assert row_a["has_ungrouped_faces"] is True
    assert row_a["all_faces_ungrouped"] is False
    assert row_a["correct_same_identity_pairs"] == 6 + 3 + 1
    assert row_a["total_same_identity_pairs"] == 45
    assert row_a["identity_pairwise_recall"] == pytest.approx(10 / 45)

    row_b = rows["B"]
    assert row_b["intact_single_group"] is True
    assert row_b["fragmented"] is False
    assert row_b["has_ungrouped_faces"] is False

    row_d = rows["D"]
    assert row_d["predicted_groups_excluding_noise"] == 0
    assert row_d["noise_points"] == 2
    assert row_d["all_faces_ungrouped"] is True
    assert row_d["all_faces_isolated"] is True

    assert summary["identities"] == 4
    assert summary["identities_intact_single_group"] == 2  # B and C each in one group
    assert summary["identities_clean_single_group"] == 0  # B and C are both in the false-merge cluster
    assert summary["identities_intact_single_group_rate"] == pytest.approx(0.5)
    assert summary["identities_fragmented"] == 2  # A and D
    assert summary["identities_split_into_multiple_groups"] == 1
    assert summary["identities_with_ungrouped_faces"] == 2
    assert summary["identities_all_faces_ungrouped"] == 1
    assert summary["identities_in_false_merge_clusters"] == 2
    assert summary["false_merge_clusters"] == 1
    assert summary["false_merge_faces"] == 7
    assert summary["false_merged_identities"] == 2
    assert summary["max_identities_in_one_predicted_cluster"] == 2
    assert summary["faces_in_intact_identities"] == 7
    assert summary["faces_in_fragmented_identities"] == 12
    assert summary["noise_points"] == 3
    assert summary["same_identity_pairs_grouped_correctly"] == 10 + 6 + 3
    assert summary["same_identity_pairs_total"] == 55


def test_format_group_sizes_and_mismatch_validation():
    assert format_group_sizes([4, 2], 1) == "4 + 2 + noise:1"
    assert format_group_sizes([], 3) == "noise:3"
    assert format_group_sizes([], 0) == "none"
    with pytest.raises(ValueError):
        per_identity_grouping_diagnostics(["a"], [0, 1])


def test_evaluate_vector_system_perfect_separation():
    vectors = np.asarray(
        [[1.0, 0.0], [0.99, 0.14], [0.0, 1.0], [0.14, 0.99]],
        dtype=np.float32,
    )
    labels = ["A", "A", "B", "B"]
    ids = ["a1", "a2", "b1", "b2"]
    result = evaluate_vector_system(vectors, labels, ids, threshold=0.4)
    assert result["retrieval"]["queries"] == 4
    assert result["retrieval"]["top1"] == pytest.approx(1.0)
    assert result["verification"]["pairs_scored"] == 6
    assert result["verification"]["same_pairs"] == 2
    assert result["verification"]["different_pairs"] == 4
    assert result["verification"]["auc"] == pytest.approx(1.0)
    assert result["verification"]["eer"] == pytest.approx(0.0)
    assert result["verification"]["balanced_accuracy_at_threshold"] is not None


def test_schbenedikt_hybrid_grouper_separates_compact_clusters():
    rng = np.random.default_rng(7)
    centers = np.eye(8, dtype=np.float32)[:4]
    ids = []
    labels = []
    rows = []
    for cluster_index, center in enumerate(centers):
        for member_index in range(4):
            vector = center + rng.normal(scale=0.003, size=8).astype(np.float32)
            rows.append(vector / np.linalg.norm(vector))
            ids.append(f"face_{cluster_index}_{member_index}")
            labels.append(cluster_index)
    result = run_schbenedikt_hybrid(ids, np.asarray(rows))
    assert result["noise_count"] == 0
    assert len(result["clusters"]) == 4
    predicted = result["labels"]
    for cluster in result["clusters"]:
        assert len({labels[index] for index in cluster}) == 1
    bundle = clustering_bundle([str(label) for label in labels], predicted)
    assert bundle["metrics"]["pairwise_precision"] == pytest.approx(1.0)
    assert bundle["metrics"]["pairwise_recall"] == pytest.approx(1.0)
    assert bundle["diagnostics"]["summary"]["identities_intact_single_group"] == 4


def test_schbenedikt_hybrid_grouper_singletons_and_order_invariance():
    vectors = np.asarray(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    ids = ["c", "a", "b"]
    groups = group_embeddings(ids, vectors, threshold=0.35, margin=0.04, core_min_size=3)
    assert len(groups) == 3
    assert all(len(group["face_ids"]) == 1 for group in groups)
    # Deterministic face-id ordering and no noise labels.
    first = run_schbenedikt_hybrid(ids, vectors)
    second = run_schbenedikt_hybrid(list(reversed(ids)), vectors[::-1].copy())
    assert first["noise_count"] == 0
    partition_first = sorted(
        sorted(ids[index] for index in cluster) for cluster in first["clusters"]
    )
    partition_second = sorted(
        sorted(list(reversed(ids))[index] for index in cluster) for cluster in second["clusters"]
    )
    assert partition_first == partition_second
    with pytest.raises(ValueError):
        group_embeddings(["a"], np.zeros((2, 3), dtype=np.float32))


def test_grouping_and_system_plots_smoke(tmp_path):
    systems = [
        {
            "name": "current",
            "metrics": {"Top-1": 0.9, "AUC": 0.8},
            "summary": {
                "identities_intact_single_group": 40,
                "identities_split_into_multiple_groups": 10,
                "identities_with_ungrouped_faces": 8,
                "identities_all_faces_ungrouped": 2,
                "false_merge_clusters": 1,
            },
            "verification": {
                "auc": 0.8,
                "curves": {"roc": {"fpr": [0.0, 0.5, 1.0], "tpr": [0.0, 0.8, 1.0]}},
                "threshold_sweep": [
                    {"cosine_threshold": 0.3, "true_accept_rate": 0.9, "false_accept_rate": 0.05},
                    {"cosine_threshold": 0.4, "true_accept_rate": 0.8, "false_accept_rate": 0.01},
                ],
            },
        },
        {
            "name": "new",
            "metrics": {"Top-1": 0.95, "AUC": 0.9},
            "summary": {
                "identities_intact_single_group": 50,
                "identities_split_into_multiple_groups": 5,
                "identities_with_ungrouped_faces": 2,
                "identities_all_faces_ungrouped": 0,
                "false_merge_clusters": 0,
            },
            "verification": {
                "auc": 0.9,
                "curves": {"roc": {"fpr": [0.0, 0.5, 1.0], "tpr": [0.0, 0.9, 1.0]}},
                "threshold_sweep": [
                    {"cosine_threshold": 0.3, "true_accept_rate": 0.95, "false_accept_rate": 0.02},
                    {"cosine_threshold": 0.4, "true_accept_rate": 0.9, "false_accept_rate": 0.005},
                ],
            },
        },
    ]
    examples = [
        {
            "identity": "Person A",
            "faces": 5,
            "current": {"group_sizes_list": [2, 1], "noise_points": 2},
            "new": {"group_sizes_list": [5], "noise_points": 0},
        }
    ]
    paths = []
    paths += plot_system_metric_comparison(systems, tmp_path / "system", title="s")
    paths += plot_grouping_outcome_comparison(systems, tmp_path / "outcomes", title="o")
    paths += plot_verification_comparison(systems, tmp_path / "verification", title="v")
    paths += plot_identity_grouping_examples(examples, tmp_path / "examples", title="e")
    paths += plot_detection_framing_comparison(
        [
            {
                "label": "crop no pad",
                "images_embedded": 1,
                "images_considered": 300,
                "detection_coverage": 1 / 300,
                "diagnostic_only": False,
            },
            {
                "label": "crop pad64",
                "images_embedded": 300,
                "images_considered": 300,
                "detection_coverage": 1.0,
                "diagnostic_only": True,
            },
        ],
        tmp_path / "framing",
        title="f",
    )
    assert len(paths) == 5
    for path in paths:
        assert path.endswith(".png")
        with open(path, "rb") as handle:
            assert handle.read(8).startswith(b"\x89PNG")
