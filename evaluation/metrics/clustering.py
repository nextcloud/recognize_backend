# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Clustering evaluation metrics for identity grouping.

Metrics are implemented with pure Python/NumPy so they can be used without
scikit-learn.  Noise points (cluster label ``-1`` or ``None``) are treated as
singletons for the standard partition metrics, matching the common
convention that an unassigned face is not grouped with any other face.  A
separate ``clustered_pairwise`` block reports pair metrics restricted to
assigned (non-noise) points, which is useful to separate "did not decide"
from "wrongly merged".
"""

from __future__ import annotations

import math
from typing import Any, Hashable, Sequence

import numpy as np


def _normalise_labels(labels: Sequence[Hashable]) -> list[Hashable]:
    return list(labels)


def _is_noise(label: Hashable) -> bool:
    return label is None or label == -1 or label == "-1"


def _partition_with_noise_singletons(predicted: Sequence[Hashable]) -> list[Hashable]:
    out: list[Hashable] = []
    for index, label in enumerate(predicted):
        if _is_noise(label):
            out.append(("__noise__", index))
        else:
            out.append(label)
    return out


def _comb2(value: int) -> int:
    return value * (value - 1) // 2


def _pair_counts(true_labels: Sequence[Hashable], pred_labels: Sequence[Hashable]):
    n = len(true_labels)
    if n != len(pred_labels):
        raise ValueError("true and predicted labels must have the same length")
    joint: dict[tuple[Hashable, Hashable], int] = {}
    true_counts: dict[Hashable, int] = {}
    pred_counts: dict[Hashable, int] = {}
    for true_label, pred_label in zip(true_labels, pred_labels):
        key = (true_label, pred_label)
        joint[key] = joint.get(key, 0) + 1
        true_counts[true_label] = true_counts.get(true_label, 0) + 1
        pred_counts[pred_label] = pred_counts.get(pred_label, 0) + 1
    tp = sum(_comb2(count) for count in joint.values())
    true_pairs = sum(_comb2(count) for count in true_counts.values())
    pred_pairs = sum(_comb2(count) for count in pred_counts.values())
    total_pairs = _comb2(n)
    return {
        "n": n,
        "joint": joint,
        "true_counts": true_counts,
        "pred_counts": pred_counts,
        "tp": tp,
        "true_pairs": true_pairs,
        "pred_pairs": pred_pairs,
        "total_pairs": total_pairs,
        "fp": pred_pairs - tp,
        "fn": true_pairs - tp,
        "tn": total_pairs - true_pairs - pred_pairs + tp,
    }


def _safe_div(numerator: float, denominator: float) -> float | None:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def pairwise_metrics(
    true_labels: Sequence[Hashable],
    pred_labels: Sequence[Hashable],
) -> dict[str, Any]:
    """Pairwise precision, recall, F1 and false-accept rate."""
    counts = _pair_counts(true_labels, pred_labels)
    precision = _safe_div(counts["tp"], counts["pred_pairs"])
    recall = _safe_div(counts["tp"], counts["true_pairs"])
    if precision is None and recall is None:
        f1 = None
    elif precision is None or recall is None:
        f1 = None
    elif precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2.0 * precision * recall / (precision + recall)
    different_pairs = counts["total_pairs"] - counts["true_pairs"]
    return {
        "true_positive_pairs": int(counts["tp"]),
        "false_positive_pairs": int(counts["fp"]),
        "false_negative_pairs": int(counts["fn"]),
        "true_negative_pairs": int(counts["tn"]),
        "true_same_identity_pairs": int(counts["true_pairs"]),
        "predicted_same_identity_pairs": int(counts["pred_pairs"]),
        "different_identity_pairs": int(different_pairs),
        "pairwise_precision": precision,
        "pairwise_recall": recall,
        "pairwise_f1": f1,
        "different_identity_false_accept_rate": _safe_div(counts["fp"], different_pairs),
        "same_identity_pair_recall": recall,
    }


def bcubed_metrics(
    true_labels: Sequence[Hashable],
    pred_labels: Sequence[Hashable],
) -> dict[str, Any]:
    """BCubed precision, recall and F1."""
    n = len(true_labels)
    if n != len(pred_labels):
        raise ValueError("true and predicted labels must have the same length")
    if n == 0:
        return {"bcubed_precision": None, "bcubed_recall": None, "bcubed_f1": None}
    joint: dict[tuple[Hashable, Hashable], int] = {}
    true_counts: dict[Hashable, int] = {}
    pred_counts: dict[Hashable, int] = {}
    for true_label, pred_label in zip(true_labels, pred_labels):
        joint[(true_label, pred_label)] = joint.get((true_label, pred_label), 0) + 1
        true_counts[true_label] = true_counts.get(true_label, 0) + 1
        pred_counts[pred_label] = pred_counts.get(pred_label, 0) + 1
    precision_sum = 0.0
    recall_sum = 0.0
    for true_label, pred_label in zip(true_labels, pred_labels):
        overlap = joint[(true_label, pred_label)]
        precision_sum += overlap / pred_counts[pred_label]
        recall_sum += overlap / true_counts[true_label]
    precision = precision_sum / n
    recall = recall_sum / n
    f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
    return {
        "bcubed_precision": float(precision),
        "bcubed_recall": float(recall),
        "bcubed_f1": float(f1),
    }


def _entropy(counts: Sequence[int], n: int) -> float:
    total = 0.0
    for count in counts:
        if count:
            probability = count / n
            total -= probability * math.log(probability)
    return total


def information_theoretic_metrics(
    true_labels: Sequence[Hashable],
    pred_labels: Sequence[Hashable],
) -> dict[str, Any]:
    """Homogeneity, completeness, V-measure, NMI and adjusted Rand index."""
    n = len(true_labels)
    if n != len(pred_labels):
        raise ValueError("true and predicted labels must have the same length")
    if n == 0:
        return {
            "homogeneity": None,
            "completeness": None,
            "v_measure": None,
            "nmi": None,
            "ari": None,
        }
    counts = _pair_counts(true_labels, pred_labels)
    h_true = _entropy(list(counts["true_counts"].values()), n)
    h_pred = _entropy(list(counts["pred_counts"].values()), n)
    mutual_information = 0.0
    for (true_label, pred_label), count in counts["joint"].items():
        probability = count / n
        marginal_true = counts["true_counts"][true_label] / n
        marginal_pred = counts["pred_counts"][pred_label] / n
        mutual_information += probability * math.log(probability / (marginal_true * marginal_pred))
    homogeneity = 1.0 if h_true == 0 else mutual_information / h_true
    completeness = 1.0 if h_pred == 0 else mutual_information / h_pred
    if homogeneity + completeness == 0:
        v_measure = 0.0
    else:
        v_measure = 2.0 * homogeneity * completeness / (homogeneity + completeness)
    if h_true + h_pred == 0:
        nmi = 1.0
    else:
        nmi = 2.0 * mutual_information / (h_true + h_pred)

    total_pairs = counts["total_pairs"]
    if total_pairs == 0:
        ari = 1.0
    else:
        sum_comb = counts["tp"]
        expected = counts["true_pairs"] * counts["pred_pairs"] / total_pairs
        maximum = 0.5 * (counts["true_pairs"] + counts["pred_pairs"])
        if maximum == expected:
            ari = 1.0 if sum_comb == expected else 0.0
        else:
            ari = (sum_comb - expected) / (maximum - expected)
    return {
        "homogeneity": float(homogeneity),
        "completeness": float(completeness),
        "v_measure": float(v_measure),
        "nmi": float(nmi),
        "ari": float(ari),
    }


def clustering_metrics(
    true_labels: Sequence[Hashable],
    pred_labels: Sequence[Hashable],
) -> dict[str, Any]:
    """Full clustering metric bundle including noise diagnostics."""
    true_list = _normalise_labels(true_labels)
    pred_raw = _normalise_labels(pred_labels)
    if len(true_list) != len(pred_raw):
        raise ValueError("true and predicted labels must have the same length")
    pred_effective = _partition_with_noise_singletons(pred_raw)
    noise_mask = np.asarray([_is_noise(label) for label in pred_raw], dtype=bool)
    n = len(true_list)
    noise_count = int(noise_mask.sum())
    non_noise_pred = [label for label in pred_raw if not _is_noise(label)]
    cluster_count = len(set(non_noise_pred))
    true_cluster_count = len(set(true_list))
    pred_effective_counts: dict[Hashable, int] = {}
    for label in pred_effective:
        pred_effective_counts[label] = pred_effective_counts.get(label, 0) + 1
    singleton_count = sum(1 for count in pred_effective_counts.values() if count == 1)
    largest_cluster = max(pred_effective_counts.values()) if pred_effective_counts else 0
    if noise_count == n:
        singleton_clusters = 0
    else:
        singleton_clusters = int(singleton_count)

    # Purity over assigned (non-noise) clusters.
    purity_numerator = 0
    non_noise_total = 0
    cluster_identity_counts: dict[Hashable, dict[Hashable, int]] = {}
    for true_label, pred_label in zip(true_list, pred_raw):
        if _is_noise(pred_label):
            continue
        non_noise_total += 1
        bucket = cluster_identity_counts.setdefault(pred_label, {})
        bucket[true_label] = bucket.get(true_label, 0) + 1
    for bucket in cluster_identity_counts.values():
        purity_numerator += max(bucket.values())
    purity = _safe_div(purity_numerator, non_noise_total)

    result: dict[str, Any] = {
        "points": n,
        "true_clusters": true_cluster_count,
        "predicted_clusters_excluding_noise": cluster_count,
        "noise_points": noise_count,
        "noise_rate": (noise_count / n) if n else None,
        "singleton_clusters_including_noise": singleton_clusters,
        "largest_predicted_cluster": largest_cluster,
        "non_noise_purity": purity,
    }
    if n:
        result.update(pairwise_metrics(true_list, pred_effective))
        result.update(bcubed_metrics(true_list, pred_effective))
        result.update(information_theoretic_metrics(true_list, pred_effective))
    else:
        result.update(
            {
                "pairwise_precision": None,
                "pairwise_recall": None,
                "pairwise_f1": None,
            }
        )

    # Pair metrics restricted to assigned points.
    if non_noise_total:
        assigned_true = [t for t, p in zip(true_list, pred_raw) if not _is_noise(p)]
        assigned_pred = [p for p in pred_raw if not _is_noise(p)]
        clustered_pairwise = pairwise_metrics(assigned_true, assigned_pred)
    else:
        clustered_pairwise = {
            "points": 0,
            "pairwise_precision": None,
            "pairwise_recall": None,
            "pairwise_f1": None,
        }
    result["clustered_pairwise"] = clustered_pairwise
    return result


def incremental_stability_metrics(
    batch_labels: Sequence[Sequence[Hashable]],
) -> dict[str, Any]:
    """Summarise cluster membership consistency across sequential batches.

    Avoids comparing arbitrary cluster IDs across batches by measuring how
    often each pair of points within the same batch is assigned the same
    cluster.  The output contains the average batch pairwise agreement and
    the fraction of identity pairs (ground truth is not known here) that stay
    grouped; callers usually combine this with per-batch full metrics.
    """
    agreements: list[float] = []
    for labels in batch_labels:
        if len(labels) < 2:
            continue
        effective = [("__noise__", i) if _is_noise(label) else label for i, label in enumerate(labels)]
        counts: dict[Hashable, int] = {}
        for label in effective:
            counts[label] = counts.get(label, 0) + 1
        total = _comb2(len(effective))
        grouped = sum(_comb2(count) for count in counts.values())
        agreements.append(grouped / total if total else 0.0)
    return {
        "batch_count": len(batch_labels),
        "mean_fraction_grouped_pairs": float(np.mean(agreements)) if agreements else None,
    }
