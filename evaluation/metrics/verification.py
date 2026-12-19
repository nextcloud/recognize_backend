# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face verification metrics: ROC/PR, AUC, EER, TAR@FAR and threshold sweeps.

The implementation only depends on NumPy.  Ties are aggregated into one ROC/PR
operating point so that threshold sweeps and AUC remain consistent when many
pairs share a score (for example when cosine similarities are clipped to
``[0, 1]``).  ``evaluate_verification`` accepts a ``score_transform`` aware
caller: pass already clipped scores when reproducing the historical
SchBenedikt/face v1.2.0 tables; raw cosine scores can be used for the
standard ROC/PR analysis.
"""

from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

import numpy as np

# 0.10, 0.15, ..., 0.90
DEFAULT_THRESHOLDS: tuple[float, ...] = tuple(
    round(0.10 + 0.05 * index, 2) for index in range(17)
)
DEFAULT_FAR_TARGETS: tuple[float, ...] = (0.01, 0.001, 0.0001, 0.00001)


def _as_float_scores(scores: Iterable[float]) -> np.ndarray:
    array = np.asarray(list(scores) if not isinstance(scores, np.ndarray) else scores, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError("scores must be one-dimensional")
    if not np.all(np.isfinite(array)):
        raise ValueError("scores must be finite")
    return array


def _as_bool_labels(labels: Iterable[Any]) -> np.ndarray:
    array = np.asarray(list(labels) if not isinstance(labels, np.ndarray) else labels)
    if array.ndim != 1:
        raise ValueError("labels must be one-dimensional")
    return array.astype(bool)


def validate_pairs(labels: Iterable[Any], scores: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Validate and return ``(labels_bool, scores_float64)``."""
    label_array = _as_bool_labels(labels)
    score_array = _as_float_scores(scores)
    if len(label_array) != len(score_array):
        raise ValueError("labels and scores must have the same length")
    return label_array, score_array


def _unique_threshold_points(labels: np.ndarray, scores: np.ndarray):
    """Return operating points for thresholds equal to each distinct score.

    Rows are ordered from highest threshold to lowest.  Each row is the set of
    predictions with ``score >= threshold``; ties are therefore kept together.
    """
    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = labels[order]
    # End index (exclusive) of each group of equal scores.
    boundaries = np.r_[0, np.flatnonzero(np.diff(sorted_scores) != 0) + 1, len(sorted_scores)]
    group_ends = np.unique(boundaries[1:])
    group_ends = group_ends[group_ends > 0]
    tp = np.cumsum(sorted_labels, dtype=np.int64)[group_ends - 1]
    fp = group_ends - tp
    thresholds = sorted_scores[group_ends - 1]
    return tp, fp, thresholds


def roc_curve(labels: Iterable[Any], scores: Iterable[float]) -> dict[str, np.ndarray]:
    """Compute a full ROC curve including ``(0, 0)`` and ``(1, 1)`` endpoints.

    Returns arrays ``fpr``, ``tpr`` and ``thresholds`` (the endpoint thresholds
    are ``inf`` and ``-inf`` respectively).  The returned arrays are ordered by
    increasing false positive rate.
    """
    label_array, score_array = validate_pairs(labels, scores)
    n_pos = int(label_array.sum())
    n_neg = int(len(label_array) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC analysis requires both positive and negative pairs")
    tp, fp, thresholds = _unique_threshold_points(label_array, score_array)
    fpr = np.r_[0.0, fp / n_neg, 1.0]
    tpr = np.r_[0.0, tp / n_pos, 1.0]
    thresholds = np.r_[np.inf, thresholds, -np.inf]
    return {"fpr": fpr, "tpr": tpr, "thresholds": thresholds}


def pr_curve(labels: Iterable[Any], scores: Iterable[float]) -> dict[str, np.ndarray]:
    """Compute a full precision-recall curve.

    Arrays start with the (recall=0, precision=1) endpoint, then each distinct
    score threshold in descending order.  Precision is ``TP / (TP + FP)`` at
    that threshold; recall is ``TP / P``.  ``average_precision`` is the
    step-wise area under this curve, matching the usual face-verification and
    scikit-learn definition.
    """
    label_array, score_array = validate_pairs(labels, scores)
    n_pos = int(label_array.sum())
    if n_pos == 0:
        raise ValueError("PR analysis requires at least one positive pair")
    tp, fp, thresholds = _unique_threshold_points(label_array, score_array)
    recall = tp / n_pos
    precision = tp / (tp + fp)
    recall = np.r_[0.0, recall]
    precision = np.r_[1.0, precision]
    thresholds = np.r_[np.inf, thresholds]
    return {
        "recall": recall,
        "precision": precision,
        "thresholds": thresholds,
        "average_precision": float(np.sum(np.diff(recall) * precision[1:])),
    }


def roc_auc(labels: Iterable[Any], scores: Iterable[float]) -> float:
    """Area under the ROC curve computed by trapezoidal integration."""
    curve = roc_curve(labels, scores)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    return float(trapz(curve["tpr"], curve["fpr"]))


def equal_error_rate(labels: Iterable[Any], scores: Iterable[float]) -> dict[str, Any]:
    """Return EER (nearest ROC point to ``FPR == FNR``) and its threshold.

    Matches the historical evaluation convention: the ROC curve from the
    distinct score thresholds is scanned for the point minimising
    ``|FPR - FNR|`` and EER is ``(FPR + FNR) / 2``.  Endpoints with infinite
    thresholds are only used if there are no finite operating points.
    """
    curve = roc_curve(labels, scores)
    fpr = curve["fpr"]
    fnr = 1.0 - curve["tpr"]
    thresholds = curve["thresholds"]
    finite = np.isfinite(thresholds)
    candidate_indices = np.flatnonzero(finite)
    if len(candidate_indices) == 0:
        candidate_indices = np.arange(len(fpr))
    differences = np.abs(fpr[candidate_indices] - fnr[candidate_indices])
    best_local = int(np.argmin(differences))
    index = int(candidate_indices[best_local])
    threshold = float(thresholds[index])
    if not math.isfinite(threshold):
        threshold_out: float | None = None
    else:
        threshold_out = threshold
    return {
        "eer": float((fpr[index] + fnr[index]) / 2.0),
        "threshold": threshold_out,
        "fpr": float(fpr[index]),
        "fnr": float(fnr[index]),
        "index": index,
    }


def tar_at_far(
    labels: Iterable[Any],
    scores: Iterable[float],
    target_far: float,
) -> dict[str, Any]:
    """Compute the observed TAR at a target false-accept rate.

    The operating point is the largest true-accept rate among ROC points with
    ``FPR <= target_far``.  When ``target_far * n_negative < 1`` the empirical
    resolution ``1 / n_negative`` is coarser than the requested target; the
    observed value is still reported (a zero observed FPR is possible) but is
    flagged ``supported: False`` with an explicit caveat so it is not
    overinterpreted as statistical evidence.
    """
    if not 0.0 < target_far <= 1.0:
        raise ValueError("target_far must be in (0, 1]")
    label_array, score_array = validate_pairs(labels, scores)
    n_pos = int(label_array.sum())
    n_neg = int(len(label_array) - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("TAR@FAR requires both positive and negative pairs")
    curve = roc_curve(label_array, score_array)
    fpr = curve["fpr"]
    tpr = curve["tpr"]
    thresholds = curve["thresholds"]
    eligible = np.flatnonzero(fpr <= target_far + 1e-15)
    if len(eligible) == 0:
        best_index = 0
    else:
        # Highest TAR; among ties take the lowest FPR (conservative threshold).
        max_tpr = float(np.max(tpr[eligible]))
        tied = eligible[np.isclose(tpr[eligible], max_tpr, rtol=0.0, atol=1e-15)]
        best_index = int(tied[np.argmin(fpr[tied])])
    threshold = float(thresholds[best_index])
    if not math.isfinite(threshold):
        threshold_out: float | None = None
    else:
        threshold_out = threshold
    supported = bool(n_neg * target_far >= 1.0 - 1e-12)
    resolution = 1.0 / n_neg
    required_negatives = int(math.ceil(1.0 / target_far))
    result: dict[str, Any] = {
        "target_far": float(target_far),
        "tar": float(tpr[best_index]),
        "observed_far": float(fpr[best_index]),
        "threshold": threshold_out,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "empirical_far_resolution": resolution,
        "required_negative_pairs": required_negatives,
        "supported": supported,
    }
    if not supported:
        result["caveat"] = (
            f"Only {n_neg} negative pairs are available (empirical FAR resolution "
            f"{resolution:.6g}); target FAR {target_far:.6g} needs at least "
            f"{required_negatives} negative pairs. The observed operating point is "
            "reported for completeness but is not statistically resolved."
        )
    return result


def threshold_sweep(
    labels: Iterable[Any],
    scores: Iterable[float],
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Evaluate accuracy, TAR and FAR at every supplied cosine threshold."""
    label_array, score_array = validate_pairs(labels, scores)
    same = label_array
    different = ~label_array
    n_same = int(same.sum())
    n_different = int(different.sum())
    rows: list[dict[str, Any]] = []
    for threshold in thresholds:
        accepted = score_array >= float(threshold)
        accepted_same = int(np.count_nonzero(accepted & same))
        accepted_different = int(np.count_nonzero(accepted & different))
        tar = accepted_same / n_same if n_same else None
        far = accepted_different / n_different if n_different else None
        accuracy = float(np.mean(accepted == label_array)) if len(label_array) else None
        if tar is not None and far is not None:
            balanced_accuracy = (tar + (1.0 - far)) / 2.0
            if accepted_same + accepted_different:
                precision = accepted_same / (accepted_same + accepted_different)
                if precision + tar > 0.0:
                    f1 = 2.0 * precision * tar / (precision + tar)
                else:
                    f1 = 0.0
            else:
                precision = None
                f1 = 0.0
        else:
            balanced_accuracy = None
            precision = None
            f1 = None
        rows.append(
            {
                "cosine_threshold": float(threshold),
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
                "true_accept_rate": tar,
                "false_accept_rate": far,
                "false_reject_rate": (1.0 - tar) if tar is not None else None,
                "precision": precision,
                "f1": f1,
                "accepted_same": accepted_same,
                "same_pairs": n_same,
                "accepted_different": accepted_different,
                "different_pairs": n_different,
            }
        )
    return rows


def score_summary(labels: Iterable[Any], scores: Iterable[float]) -> dict[str, Any]:
    """Summary statistics for same-person and different-person score sets."""
    label_array, score_array = validate_pairs(labels, scores)
    same = score_array[label_array]
    different = score_array[~label_array]

    def describe(values: np.ndarray) -> dict[str, Any]:
        if len(values) == 0:
            return {"count": 0}
        return {
            "count": int(len(values)),
            "mean": float(np.mean(values)),
            "std": float(np.std(values)),
            "min": float(np.min(values)),
            "p05": float(np.percentile(values, 5)),
            "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)),
            "max": float(np.max(values)),
        }

    return {
        "total_pairs": int(len(score_array)),
        "same_proportion": float(label_array.mean()) if len(label_array) else None,
        "same": describe(same),
        "different": describe(different),
    }


def evaluate_verification(
    labels: Iterable[Any],
    scores: Iterable[float],
    *,
    thresholds: Sequence[float] = DEFAULT_THRESHOLDS,
    far_targets: Sequence[float] = DEFAULT_FAR_TARGETS,
    include_curves: bool = True,
) -> dict[str, Any]:
    """Compute the complete verification metric bundle for pair labels/scores."""
    label_array, score_array = validate_pairs(labels, scores)
    n_same = int(label_array.sum())
    n_different = int(len(label_array) - n_same)
    result: dict[str, Any] = {
        "pairs_scored": int(len(score_array)),
        "same_pairs": n_same,
        "different_pairs": n_different,
    }
    if n_same == 0 or n_different == 0:
        result["message"] = "Verification metrics require both same and different pairs."
        result["score_summary"] = score_summary(label_array, score_array)
        result["threshold_sweep"] = threshold_sweep(label_array, score_array, thresholds)
        return result

    curve_roc = roc_curve(label_array, score_array)
    curve_pr = pr_curve(label_array, score_array)
    eer = equal_error_rate(label_array, score_array)
    trapz = getattr(np, "trapezoid", None) or np.trapz
    result.update(
        {
            "auc": float(trapz(curve_roc["tpr"], curve_roc["fpr"])),
            "average_precision": curve_pr["average_precision"],
            "eer": eer["eer"],
            "eer_threshold": eer["threshold"],
            "eer_fpr": eer["fpr"],
            "eer_fnr": eer["fnr"],
            "tar_at_far": [tar_at_far(label_array, score_array, target) for target in far_targets],
            "threshold_sweep": threshold_sweep(label_array, score_array, thresholds),
            "score_summary": score_summary(label_array, score_array),
        }
    )
    if include_curves:
        result["curves"] = {
            "roc": {
                "fpr": curve_roc["fpr"].tolist(),
                "tpr": curve_roc["tpr"].tolist(),
                "thresholds": [_json_float(value) for value in curve_roc["thresholds"]],
            },
            "pr": {
                "recall": curve_pr["recall"].tolist(),
                "precision": curve_pr["precision"].tolist(),
                "thresholds": [_json_float(value) for value in curve_pr["thresholds"]],
            },
        }
    return result


def _json_float(value: float) -> float | None:
    value = float(value)
    return value if math.isfinite(value) else None


def bootstrap_verification(
    labels: Iterable[Any],
    scores: Iterable[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
    confidence: float = 0.95,
    threshold: float = 0.5,
    groups: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Bootstrap confidence intervals for AUC, EER and TAR/FAR at a threshold.

    Resampling is deterministic for a given seed.  When ``groups`` is given,
    whole groups (for example identities or folds) are resampled together to
    preserve within-group pair correlation; otherwise individual pairs are
    resampled (a naive interval that ignores shared images).
    """
    label_array, score_array = validate_pairs(labels, scores)
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1")
    n = len(label_array)
    rng = np.random.default_rng(seed)
    group_codes: np.ndarray | None = None
    unit_count = n
    if groups is not None:
        if len(groups) != n:
            raise ValueError("groups must have the same length as labels")
        group_to_code: dict[Any, int] = {}
        codes = np.empty(n, dtype=np.int64)
        for index, group in enumerate(groups):
            code = group_to_code.get(group)
            if code is None:
                code = len(group_to_code)
                group_to_code[group] = code
            codes[index] = code
        group_codes = codes
        unit_count = len(group_to_code)

    auc_values: list[float] = []
    eer_values: list[float] = []
    tar_values: list[float] = []
    far_values: list[float] = []
    base_indices = np.arange(n, dtype=np.int64)
    for _ in range(n_bootstrap):
        if group_codes is None:
            sample_indices = rng.integers(0, n, size=n)
        else:
            chosen = rng.integers(0, unit_count, size=unit_count)
            counts = np.bincount(chosen, minlength=unit_count)
            sample_indices = np.repeat(base_indices, counts[group_codes])
        sample_labels = label_array[sample_indices]
        sample_scores = score_array[sample_indices]
        if not np.any(sample_labels) or np.all(sample_labels):
            continue
        try:
            auc_values.append(roc_auc(sample_labels, sample_scores))
            eer_values.append(float(equal_error_rate(sample_labels, sample_scores)["eer"]))
        except ValueError:
            continue
        accepted = sample_scores >= threshold
        tar_values.append(float(np.mean(accepted[sample_labels])))
        far_values.append(float(np.mean(accepted[~sample_labels])))

    alpha = (1.0 - confidence) / 2.0 * 100.0
    lower, upper = alpha, 100.0 - alpha

    def interval(values: list[float]) -> list[float] | None:
        if not values:
            return None
        low, high = np.percentile(values, [lower, upper])
        return [float(low), float(high)]

    return {
        "n_bootstrap_requested": int(n_bootstrap),
        "n_bootstrap_valid": len(auc_values),
        "seed": int(seed),
        "confidence": float(confidence),
        "unit": "groups" if group_codes is not None else "pairs",
        "group_count": int(unit_count) if group_codes is not None else None,
        "threshold": float(threshold),
        "auc_ci": interval(auc_values),
        "eer_ci": interval(eer_values),
        "tar_at_threshold_ci": interval(tar_values),
        "far_at_threshold_ci": interval(far_values),
        "note": (
            "Pair-level bootstrap intervals ignore correlated errors from shared images; "
            "use group bootstrap where an independent grouping is available."
            if group_codes is None
            else "Group-level bootstrap resamples the supplied groups with replacement."
        ),
    }
