# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import pytest

from evaluation.metrics.clustering import (
    bcubed_metrics,
    clustering_metrics,
    incremental_stability_metrics,
    information_theoretic_metrics,
    pairwise_metrics,
)


def test_perfect_partition():
    truth = ["a", "a", "b", "b", "c"]
    pred = [10, 10, 11, 11, 12]
    pairwise = pairwise_metrics(truth, pred)
    assert pairwise["pairwise_precision"] == pytest.approx(1.0)
    assert pairwise["pairwise_recall"] == pytest.approx(1.0)
    assert pairwise["pairwise_f1"] == pytest.approx(1.0)
    assert pairwise["false_positive_pairs"] == 0
    assert pairwise["false_negative_pairs"] == 0
    bcubed = bcubed_metrics(truth, pred)
    assert bcubed["bcubed_precision"] == pytest.approx(1.0)
    assert bcubed["bcubed_recall"] == pytest.approx(1.0)
    info = information_theoretic_metrics(truth, pred)
    assert info["homogeneity"] == pytest.approx(1.0)
    assert info["completeness"] == pytest.approx(1.0)
    assert info["v_measure"] == pytest.approx(1.0)
    assert info["nmi"] == pytest.approx(1.0)
    assert info["ari"] == pytest.approx(1.0)


def test_all_singletons_metrics():
    truth = ["a", "a", "b", "b"]
    pred = [0, 1, 2, 3]
    pairwise = pairwise_metrics(truth, pred)
    assert pairwise["pairwise_precision"] is None
    assert pairwise["pairwise_recall"] == pytest.approx(0.0)
    assert pairwise["pairwise_f1"] is None
    assert pairwise["different_identity_false_accept_rate"] == pytest.approx(0.0)
    info = information_theoretic_metrics(truth, pred)
    # Each predicted singleton contains only one true class (homogeneity 1)
    # but no true identity is recovered as a group (completeness 0).
    assert info["homogeneity"] == pytest.approx(1.0)
    assert info["completeness"] == pytest.approx(0.5)
    assert info["v_measure"] == pytest.approx(2 / 3)
    assert info["nmi"] == pytest.approx(2 / 3)
    assert info["ari"] == pytest.approx(0.0)


def test_overmerged_and_noise_diagnostics():
    truth = ["a", "a", "b", "b", "c", "c"]
    # One cluster merges a/b, c is noise (-1) -> treated as singleton.
    pred = [0, 0, 0, 0, -1, -1]
    metrics = clustering_metrics(truth, pred)
    assert metrics["points"] == 6
    assert metrics["true_clusters"] == 3
    assert metrics["predicted_clusters_excluding_noise"] == 1
    assert metrics["noise_points"] == 2
    assert metrics["noise_rate"] == pytest.approx(2 / 6)
    assert metrics["non_noise_purity"] == pytest.approx(0.5)
    # Predicted pairs within merged cluster: C(4,2)=6, all correct? truth a has
    # 2 members (1 pair), b has 2 (1 pair) -> tp=2, fp=4, precision=1/3.
    assert metrics["pairwise_precision"] == pytest.approx(2 / 6)
    # Truth same pairs: a 1 + b 1 + c 1 = 3. Noise c is singleton so only 2 found.
    assert metrics["pairwise_recall"] == pytest.approx(2 / 3)
    assert metrics["clustered_pairwise"]["pairwise_precision"] == pytest.approx(1 / 3)
    assert metrics["clustered_pairwise"]["pairwise_recall"] == pytest.approx(1.0)
    assert metrics["singleton_clusters_including_noise"] == 2
    assert metrics["largest_predicted_cluster"] == 4


def test_empty_and_single_item_partitions():
    empty = clustering_metrics([], [])
    assert empty["points"] == 0
    assert empty["noise_rate"] is None
    assert empty["pairwise_precision"] is None
    single = clustering_metrics(["a"], ["x"])
    assert single["pairwise_precision"] is None
    assert single["pairwise_recall"] is None
    assert single["ari"] == pytest.approx(1.0)


def test_incremental_stability_summary():
    summary = incremental_stability_metrics([[0, 0, -1], [1, 1, 1], [0, 0]])
    assert summary["batch_count"] == 3
    # Grouped pair fractions: 1/3, 1, 1 -> mean 7/9.
    assert summary["mean_fraction_grouped_pairs"] == pytest.approx((1 / 3 + 1 + 1) / 3)
    assert incremental_stability_metrics([])["mean_fraction_grouped_pairs"] is None


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        clustering_metrics(["a"], [0, 1])
