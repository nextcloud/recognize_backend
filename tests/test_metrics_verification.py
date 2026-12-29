# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import math

import pytest

from evaluation.metrics.verification import (
    bootstrap_verification,
    equal_error_rate,
    evaluate_verification,
    pr_curve,
    roc_auc,
    roc_curve,
    tar_at_far,
    threshold_sweep,
)


def test_perfect_separation_metrics():
    labels = [True, True, True, False, False, False]
    scores = [0.9, 0.8, 0.7, 0.2, 0.1, 0.05]
    result = evaluate_verification(labels, scores, include_curves=True)
    assert result["pairs_scored"] == 6
    assert result["same_pairs"] == 3
    assert result["different_pairs"] == 3
    assert result["auc"] == pytest.approx(1.0)
    assert result["average_precision"] == pytest.approx(1.0)
    assert result["eer"] == pytest.approx(0.0)
    assert result["eer_threshold"] is not None
    assert set(result["curves"]) == {"roc", "pr"}
    assert result["curves"]["roc"]["fpr"][0] == 0.0
    assert result["curves"]["roc"]["tpr"][-1] == 1.0
    assert result["curves"]["pr"]["recall"][0] == 0.0
    assert result["curves"]["pr"]["precision"][0] == 1.0


def test_ties_are_grouped_in_roc_and_pr():
    labels = [1, 0, 1, 0]
    scores = [0.5, 0.5, 0.5, 0.5]
    roc = roc_curve(labels, scores)
    # One finite threshold point (1.0, 1.0) plus the (0, 0) and terminal endpoint.
    assert roc["fpr"][0] == 0.0 and roc["tpr"][0] == 0.0
    assert roc["fpr"][-1] == 1.0 and roc["tpr"][-1] == 1.0
    assert len(set(zip(roc["fpr"].tolist(), roc["tpr"].tolist()))) == 2
    assert roc_auc(labels, scores) == pytest.approx(0.5)
    pr = pr_curve(labels, scores)
    assert pr["recall"].tolist() == pytest.approx([0.0, 1.0])
    assert pr["precision"].tolist() == pytest.approx([1.0, 0.5])
    assert pr["average_precision"] == pytest.approx(0.5)


def test_equal_error_rate_threshold():
    labels = [1, 1, 0, 0]
    scores = [0.8, 0.3, 0.6, 0.2]
    eer = equal_error_rate(labels, scores)
    assert 0.0 <= eer["eer"] <= 1.0
    assert eer["fpr"] == pytest.approx(0.5)
    assert eer["fnr"] == pytest.approx(0.5)
    assert eer["eer"] == pytest.approx(0.5)


def test_threshold_sweep_counts_and_accuracy():
    labels = [1, 1, 0, 0]
    scores = [0.9, 0.3, 0.7, 0.1]
    rows = threshold_sweep(labels, scores, thresholds=[0.2, 0.5, 0.8])
    by_threshold = {row["cosine_threshold"]: row for row in rows}
    assert by_threshold[0.2]["accepted_same"] == 2
    assert by_threshold[0.2]["accepted_different"] == 1
    assert by_threshold[0.5]["accepted_same"] == 1
    assert by_threshold[0.5]["accepted_different"] == 1
    assert by_threshold[0.8]["accepted_same"] == 1
    assert by_threshold[0.8]["accepted_different"] == 0
    assert by_threshold[0.8]["balanced_accuracy"] == pytest.approx(0.75)


def test_tar_at_far_support_caveat():
    labels = [1] * 100 + [0] * 999
    scores = [0.9] * 100 + [0.1] * 999
    supported = tar_at_far(labels, scores, target_far=0.1)
    assert supported["supported"] is True
    assert supported["tar"] == pytest.approx(1.0)
    assert supported["observed_far"] == pytest.approx(0.0)
    assert supported["threshold"] == pytest.approx(0.9)
    unsupported = tar_at_far(labels, scores, target_far=0.001)
    assert unsupported["supported"] is False
    assert unsupported["n_negative"] == 999
    assert unsupported["empirical_far_resolution"] == pytest.approx(1.0 / 999.0)
    assert "caveat" in unsupported and "999" in unsupported["caveat"]


def test_validation_rejects_bad_input():
    with pytest.raises(ValueError):
        evaluate_verification([True, False], [0.5])
    result = evaluate_verification([True, True], [0.5, 0.9], include_curves=False)
    assert "message" in result
    with pytest.raises(ValueError):
        roc_curve([True], [float("nan")])
    with pytest.raises(ValueError):
        tar_at_far([True, False], [0.5, 0.1], target_far=0.0)


def test_single_class_result_is_documented():
    result = evaluate_verification([True, True], [0.7, 0.8], include_curves=False)
    assert result["pairs_scored"] == 2
    assert "message" in result
    assert "auc" not in result
    assert len(result["threshold_sweep"]) == 17


def test_bootstrap_pair_and_group_deterministic():
    labels = [1, 1, 1, 0, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.4, 0.7, 0.3, 0.2, 0.1, 0.05]
    a = bootstrap_verification(labels, scores, n_bootstrap=25, seed=7)
    b = bootstrap_verification(labels, scores, n_bootstrap=25, seed=7)
    assert a == b
    assert a["unit"] == "pairs"
    assert a["n_bootstrap_valid"] >= 20
    assert a["n_bootstrap_requested"] == 25
    assert a["auc_ci"][0] <= a["auc_ci"][1]
    groups = ["a", "a", "b", "c", "c", "d", "e", "e"]
    grouped = bootstrap_verification(labels, scores, n_bootstrap=25, seed=7, groups=groups)
    assert grouped["unit"] == "groups"
    assert grouped["group_count"] == 5
    assert grouped["note"].startswith("Group-level bootstrap")
    # Ensure non-finite values never leak.
    for key in ("auc_ci", "eer_ci", "tar_at_threshold_ci", "far_at_threshold_ci"):
        for value in grouped[key]:
            if value is not None:
                assert math.isfinite(value)
