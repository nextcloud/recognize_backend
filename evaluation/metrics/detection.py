# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Face detection evaluation metrics, including the WIDER FACE protocol.

The WIDER FACE validation protocol is implemented to follow the official
MATLAB evaluation tools:

* boxes are matched greedily per image in descending detection-score order;
* IoU uses the official pixel-inclusive box overlap formula;
* ground-truth boxes not selected for an easy/medium/hard subset act as
  "ignore" boxes (a detection best-matching one of them is ignored);
* scores are min-max normalised globally and precision/recall are sampled at
  1000 thresholds ``1 - t/1000``;
* AP is computed with the VOC-style monotonic precision envelope used by the
  official ``VOCap.m`` helper.

Ground-truth subset information is read from the official ``wider_*_val.mat``
files when available.  Annotation parsing for scenario/attribute diagnostics
reads the plain-text ``wider_face_val_bbx_gt.txt`` file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass
class GroundTruthImage:
    boxes: np.ndarray  # N x 4, x, y, w, h
    keep_indices: np.ndarray | None = None  # indices of boxes evaluated; None = all
    attributes: list[dict[str, int]] = field(default_factory=list)


@dataclass
class WiderAnnotation:
    image_key: str
    boxes: np.ndarray
    attributes: list[dict[str, int]]


def wider_annotation_key(relative_path: str) -> str:
    """Canonical key for a WIDER image path relative to the images root."""
    return relative_path.replace("\\", "/").lstrip("./")


def wider_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """IoU matrix using the official WIDER pixel-inclusive overlap formula.

    Boxes are ``[x, y, w, h]``.  The official MATLAB code converts to
    ``x2 = x + w`` and ``y2 = y + h`` and adds 1 to the intersection and area
    widths/heights.  Inputs may be empty ``(0, 4)`` arrays.
    """
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    if a.size == 0:
        a = np.zeros((0, 4), dtype=np.float64)
    else:
        a = a.reshape(-1, 4)
    if b.size == 0:
        b = np.zeros((0, 4), dtype=np.float64)
    else:
        b = b.reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1 = a[:, 0][:, None]
    ay1 = a[:, 1][:, None]
    ax2 = (a[:, 0] + a[:, 2])[:, None]
    ay2 = (a[:, 1] + a[:, 3])[:, None]
    bx1 = b[:, 0][None, :]
    by1 = b[:, 1][None, :]
    bx2 = (b[:, 0] + b[:, 2])[None, :]
    by2 = (b[:, 1] + b[:, 3])[None, :]
    inter_w = np.minimum(ax2, bx2) - np.maximum(ax1, bx1) + 1.0
    inter_h = np.minimum(ay2, by2) - np.maximum(ay1, by1) + 1.0
    intersection = np.where((inter_w > 0) & (inter_h > 0), inter_w * inter_h, 0.0)
    area_a = (a[:, 2] + 1.0) * (a[:, 3] + 1.0)
    area_b = (b[:, 2] + 1.0) * (b[:, 3] + 1.0)
    union = area_a[:, None] + area_b[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, intersection / union, 0.0)
    return iou


def standard_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Standard continuous IoU matrix (without the pixel-inclusive +1)."""
    a = np.asarray(boxes_a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(boxes_b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
    ax1, ay1 = a[:, 0][:, None], a[:, 1][:, None]
    ax2, ay2 = (a[:, 0] + a[:, 2])[:, None], (a[:, 1] + a[:, 3])[:, None]
    bx1, by1 = b[:, 0][None, :], b[:, 1][None, :]
    bx2, by2 = (b[:, 0] + b[:, 2])[None, :], (b[:, 1] + b[:, 3])[None, :]
    inter_w = np.maximum(0.0, np.minimum(ax2, bx2) - np.maximum(ax1, bx1))
    inter_h = np.maximum(0.0, np.minimum(ay2, by2) - np.maximum(ay1, by1))
    intersection = inter_w * inter_h
    union = (a[:, 2] * a[:, 3])[:, None] + (b[:, 2] * b[:, 3])[None, :] - intersection
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, intersection / union, 0.0)


def get_box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    return np.maximum(0.0, boxes[:, 2]) * np.maximum(0.0, boxes[:, 3])


def parse_wider_annotations(path: str | Path) -> dict[str, WiderAnnotation]:
    """Parse ``wider_face_val_bbx_gt.txt`` / train annotation file.

    Attribute columns in order: blur, expression, illumination, invalid,
    occlusion, pose (see the WIDER FACE annotation readme).  Returns a dict
    keyed by canonical relative image path (e.g. ``0--Parade/foo.jpg``).
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    annotations: dict[str, WiderAnnotation] = {}
    index = 0
    while index < len(text):
        line = text[index].strip()
        index += 1
        if not line:
            continue
        image_key = wider_annotation_key(line)
        if index >= len(text):
            break
        count_line = text[index].strip()
        index += 1
        try:
            count = int(count_line)
        except ValueError:
            # Tolerate a malformed trailing line instead of crashing a large run.
            continue
        boxes: list[list[float]] = []
        attributes: list[dict[str, int]] = []
        for _ in range(max(0, count)):
            if index >= len(text):
                break
            parts = text[index].strip().split()
            index += 1
            if len(parts) < 10:
                continue
            values = [float(value) for value in parts[:10]]
            boxes.append(values[:4])
            attributes.append(
                {
                    "blur": int(values[4]),
                    "expression": int(values[5]),
                    "illumination": int(values[6]),
                    "invalid": int(values[7]),
                    "occlusion": int(values[8]),
                    "pose": int(values[9]),
                }
            )
        annotations[image_key] = WiderAnnotation(
            image_key=image_key,
            boxes=np.asarray(boxes, dtype=np.float64).reshape(-1, 4),
            attributes=attributes,
        )
    return annotations


def load_wider_mat_ground_truth(gt_dir: str | Path, setting: str) -> dict[str, GroundTruthImage]:
    """Load official WIDER FACE validation ground truth for easy/medium/hard.

    Expects ``wider_{setting}_val.mat`` in ``gt_dir`` (from the official
    ``eval_tools/ground_truth`` directory).  Keys match
    :func:`parse_wider_annotations` (``event/file.jpg``).
    """
    try:
        from scipy.io import loadmat
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("scipy is required to read WIDER FACE .mat files") from exc
    mat_path = Path(gt_dir) / f"wider_{setting}_val.mat"
    if not mat_path.is_file():
        raise FileNotFoundError(f"WIDER FACE ground truth file not found: {mat_path}")
    data = loadmat(str(mat_path), squeeze_me=True, struct_as_record=False)
    events = data["event_list"]
    file_lists = data["file_list"]
    bbx_lists = data["face_bbx_list"]
    gt_lists = data["gt_list"]
    result: dict[str, GroundTruthImage] = {}
    for event_index, event in enumerate(events):
        event_name = str(event)
        files = file_lists[event_index]
        boxes_for_event = bbx_lists[event_index]
        keep_for_event = gt_lists[event_index]
        if not isinstance(files, np.ndarray):
            files = np.asarray([files])
        for image_index, stem in enumerate(files):
            stem_text = str(stem)
            boxes = np.asarray(boxes_for_event[image_index], dtype=np.float64)
            if boxes.size == 0:
                boxes = np.zeros((0, 4), dtype=np.float64)
            else:
                boxes = boxes.reshape(-1, 4)
            keep_raw = keep_for_event[image_index]
            keep = np.asarray(keep_raw)
            if keep.size == 0:
                keep_indices = np.zeros(0, dtype=np.int64)
            else:
                # The official .mat files store MATLAB 1-based indices (the
                # official evaluation.m uses them directly as ``ignore(keep_index)=1``).
                keep_indices = keep.astype(np.int64).ravel() - 1
                keep_indices = keep_indices[(keep_indices >= 0) & (keep_indices < len(boxes))]
            # WIDER .mat stores file stems without ".jpg"; images use ".jpg".
            if stem_text.lower().endswith((".jpg", ".jpeg", ".png")):
                key = wider_annotation_key(f"{event_name}/{stem_text}")
            else:
                key = wider_annotation_key(f"{event_name}/{stem_text}.jpg")
            result[key] = GroundTruthImage(boxes=boxes, keep_indices=keep_indices)
    return result


def voc_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    """VOC-style AP with monotonic precision envelope (matches ``VOCap.m``)."""
    recall = np.asarray(recall, dtype=np.float64)
    precision = np.asarray(precision, dtype=np.float64)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    for index in range(len(mpre) - 2, -1, -1):
        mpre[index] = max(mpre[index], mpre[index + 1])
    change_indices = np.flatnonzero(mrec[1:] != mrec[:-1]) + 1
    return float(np.sum((mrec[change_indices] - mrec[change_indices - 1]) * mpre[change_indices]))


def _match_predictions_official(
    gt_boxes: np.ndarray,
    keep_indices: np.ndarray,
    predictions: np.ndarray,
    iou_threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Run official image_evaluation matching.

    Returns ``(is_ignored_prediction, is_new_true_positive)`` arrays aligned
    with predictions sorted descending by raw score (ties keep input order).
    """
    pred = np.asarray(predictions, dtype=np.float64)
    if pred.size == 0:
        return np.zeros(0, dtype=bool), np.zeros(0, dtype=bool)
    pred = pred.reshape(-1, 5)
    order = np.argsort(-pred[:, 4], kind="mergesort")
    pred = pred[order]
    gt = np.asarray(gt_boxes, dtype=np.float64).reshape(-1, 4)
    if len(gt) == 0:
        # The official MATLAB loop skips images with no GT boxes entirely.
        return np.ones(len(pred), dtype=bool), np.zeros(len(pred), dtype=bool)
    ignore = np.zeros(len(gt), dtype=np.int8)
    keep = np.asarray(keep_indices, dtype=np.int64).ravel()
    if len(keep):
        valid = keep[(keep >= 0) & (keep < len(gt))]
        ignore[valid] = 1
    # MATLAB recall_list: 0 = not recalled, 1 = valid GT recalled, -1 = ignored GT
    recall_list = np.zeros(len(gt), dtype=np.int8)
    ignored_pred = np.zeros(len(pred), dtype=bool)
    new_tp = np.zeros(len(pred), dtype=bool)
    overlaps = wider_iou_matrix(gt, pred[:, :4])  # GT x pred
    for prediction_index in range(len(pred)):
        overlap_column = overlaps[:, prediction_index]
        best_gt = int(np.argmax(overlap_column))
        if float(overlap_column[best_gt]) >= iou_threshold:
            if ignore[best_gt] == 0:
                recall_list[best_gt] = -1
                ignored_pred[prediction_index] = True
            elif recall_list[best_gt] == 0:
                recall_list[best_gt] = 1
                new_tp[prediction_index] = True
    return ignored_pred, new_tp


def evaluate_detection(
    ground_truth: Mapping[str, GroundTruthImage],
    predictions: Mapping[str, Sequence[Sequence[float]] | np.ndarray],
    *,
    iou_threshold: float = 0.5,
    threshold_grid_size: int = 1000,
    include_full_curve: bool = False,
) -> dict[str, Any]:
    """Evaluate detections with the official WIDER-style protocol.

    ``predictions[image_key]`` is an array/list of ``[x, y, w, h, score]``
    rows in pixel coordinates of the original image.  Images present in the
    predictions but absent from ground truth are ignored with a count
    reported under ``predictions_for_unknown_images``.
    """
    total_gt = 0
    image_count = 0
    images_with_predictions = 0
    images_skipped_no_gt_boxes = 0
    prediction_count = 0
    ignored_prediction_count = 0
    matched_rows: list[tuple[float, int, int]] = []  # raw score, is_tp, image_index

    # First pass to collect raw score range for global min-max normalisation.
    raw_min = float("inf")
    raw_max = float("-inf")
    prepared: list[tuple[str, GroundTruthImage, np.ndarray | None, np.ndarray, np.ndarray]] = []
    unknown_prediction_images = 0
    for key in sorted(ground_truth):
        gt_image = ground_truth[key]
        boxes = np.asarray(gt_image.boxes, dtype=np.float64).reshape(-1, 4)
        keep = (
            np.arange(len(boxes), dtype=np.int64)
            if gt_image.keep_indices is None
            else np.asarray(gt_image.keep_indices, dtype=np.int64).ravel()
        )
        image_count += 1
        total_gt += len(keep)
        raw_predictions = predictions.get(key)
        if raw_predictions is None or len(raw_predictions) == 0:
            prepared.append((key, gt_image, None, boxes, keep))
            continue
        array = np.asarray(raw_predictions, dtype=np.float64).reshape(-1, 5)
        prediction_count += len(array)
        images_with_predictions += 1
        if len(boxes) == 0:
            images_skipped_no_gt_boxes += 1
        if len(array):
            raw_min = min(raw_min, float(np.min(array[:, 4])))
            raw_max = max(raw_max, float(np.max(array[:, 4])))
        prepared.append((key, gt_image, array, boxes, keep))
    for key in predictions:
        if key not in ground_truth:
            unknown_prediction_images += 1

    # Second pass: official per-image matching (uses raw score ordering).
    flat_scores: list[np.ndarray] = []
    flat_tp: list[np.ndarray] = []
    for key, gt_image, array, boxes, keep in prepared:
        if array is None or len(boxes) == 0:
            if array is not None and len(boxes) == 0:
                ignored_prediction_count += len(array)
            continue
        ignored, new_tp = _match_predictions_official(boxes, keep, array, iou_threshold)
        ignored_prediction_count += int(ignored.sum())
        # Preserve raw score for each prediction sorted descending inside the
        # matcher (it sorts internally).  Re-sort here for aligned arrays.
        order = np.argsort(-array[:, 4], kind="mergesort")
        scores_sorted = array[order, 4]
        keep_mask = ~ignored
        if np.any(keep_mask):
            flat_scores.append(scores_sorted[keep_mask])
            flat_tp.append(new_tp[keep_mask].astype(np.int64))

    if flat_scores:
        all_scores = np.concatenate(flat_scores)
        all_tp = np.concatenate(flat_tp)
    else:
        all_scores = np.zeros(0, dtype=np.float64)
        all_tp = np.zeros(0, dtype=np.int64)

    if len(all_scores):
        if raw_max > raw_min:
            norm_scores = (all_scores - raw_min) / (raw_max - raw_min)
        else:
            norm_scores = np.zeros_like(all_scores)
    else:
        norm_scores = np.zeros(0, dtype=np.float64)

    # Sort non-ignored predictions ascending by normalised score for lookup.
    if len(norm_scores):
        sort_order = np.argsort(norm_scores, kind="mergesort")
        scores_asc = norm_scores[sort_order]
        tp_asc = all_tp[sort_order]
        tp_cumulative = np.concatenate(([0], np.cumsum(tp_asc)))
        predictions_asc = len(scores_asc)
    else:
        scores_asc = np.zeros(0, dtype=np.float64)
        tp_cumulative = np.zeros(1, dtype=np.int64)
        predictions_asc = 0

    # Official thresholds: threshold = 1 - t / threshold_grid_size for t=1..N.
    t_values = np.arange(1, threshold_grid_size + 1, dtype=np.float64)
    thresholds = 1.0 - t_values / float(threshold_grid_size)
    precisions = np.zeros(len(thresholds), dtype=np.float64)
    recalls = np.zeros(len(thresholds), dtype=np.float64)
    for index, threshold in enumerate(thresholds):
        start = int(np.searchsorted(scores_asc, threshold, side="left"))
        included = predictions_asc - start
        tp_included = int(tp_cumulative[-1] - tp_cumulative[start])
        precisions[index] = tp_included / included if included > 0 else 0.0
        recalls[index] = tp_included / total_gt if total_gt > 0 else 0.0
    ap = voc_ap(recalls, precisions) if total_gt > 0 else 0.0

    result: dict[str, Any] = {
        "images": image_count,
        "images_with_predictions": images_with_predictions,
        "images_skipped_no_gt_boxes": images_skipped_no_gt_boxes,
        "predictions_for_unknown_images": unknown_prediction_images,
        "total_ground_truth_faces": int(total_gt),
        "predictions_total": int(prediction_count),
        "predictions_ignored": int(ignored_prediction_count),
        "predictions_evaluated": int(len(all_scores)),
        "iou_threshold": float(iou_threshold),
        "threshold_grid_size": int(threshold_grid_size),
        "score_normalisation": {
            "raw_min": raw_min if np.isfinite(raw_min) else None,
            "raw_max": raw_max if np.isfinite(raw_max) else None,
        },
        "ap": float(ap),
        "precision": precisions.tolist(),
        "recall": recalls.tolist(),
        "thresholds": thresholds.tolist(),
        "full_pr_curve": None,
    }
    if include_full_curve:
        # Full unique-score PR curve for plots/diagnostics (can be large).
        if len(norm_scores):
            order_desc = np.argsort(-norm_scores, kind="mergesort")
            scores_desc = norm_scores[order_desc]
            tp_desc = all_tp[order_desc]
            boundaries = np.r_[
                0, np.flatnonzero(np.diff(scores_desc) != 0) + 1, len(scores_desc)
            ]
            group_ends = boundaries[1:]
            tp_groups = np.cumsum(tp_desc)[group_ends - 1]
            total_groups = group_ends
            full_precision = tp_groups / total_groups
            full_recall = tp_groups / total_gt if total_gt > 0 else np.zeros_like(full_precision)
            full_thresholds = scores_desc[group_ends - 1]
            result["full_pr_curve"] = {
                "threshold": full_thresholds.tolist(),
                "precision": full_precision.tolist(),
                "recall": full_recall.tolist(),
            }
        else:
            result["full_pr_curve"] = {
                "threshold": [],
                "precision": [],
                "recall": [],
            }
    return result


def _attribute_bucket(attribute_name: str, value: int) -> str:
    mapping = {
        "blur": {0: "clear", 1: "normal_blur", 2: "heavy_blur"},
        "expression": {0: "typical_expression", 1: "exaggerated_expression"},
        "illumination": {0: "normal_illumination", 1: "extreme_illumination"},
        "occlusion": {0: "no_occlusion", 1: "partial_occlusion", 2: "heavy_occlusion"},
        "pose": {0: "typical_pose", 1: "atypical_pose"},
    }
    return mapping.get(attribute_name, {}).get(value, f"{attribute_name}_{value}")


def detection_scenario_diagnostics(
    annotations: Mapping[str, WiderAnnotation],
    predictions: Mapping[str, Sequence[Sequence[float]] | np.ndarray],
    *,
    score_threshold: float = 0.5,
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Detection recall broken down by WIDER FACE attributes.

    Ground-truth boxes with ``invalid == 1`` are excluded.  Predictions below
    ``score_threshold`` (raw detector score, the production app filters at
    0.5) are dropped.  Each GT box is matched at most once; each prediction
    matches at most one GT, greedily by descending prediction score.
    """
    scenarios: dict[str, dict[str, dict[str, int]]] = {}

    def ensure(category: str, bucket: str) -> dict[str, int]:
        return scenarios.setdefault(category, {}).setdefault(bucket, {"total": 0, "matched": 0})

    matched_total = 0
    gt_total = 0
    predictions_considered = 0
    true_positive_predictions = 0
    for image_key, annotation in sorted(annotations.items()):
        boxes = annotation.boxes
        attributes = annotation.attributes
        if len(boxes) == 0:
            continue
        valid_indices = [
            index
            for index, attrs in enumerate(attributes)
            if int(attrs.get("invalid", 0)) == 0
        ]
        valid_box_array = boxes[valid_indices] if valid_indices else np.zeros((0, 4))
        preds_raw = predictions.get(image_key)
        if preds_raw is None or len(preds_raw) == 0:
            preds = np.zeros((0, 5), dtype=np.float64)
        else:
            preds = np.asarray(preds_raw, dtype=np.float64).reshape(-1, 5)
            preds = preds[preds[:, 4] >= score_threshold]
        predictions_considered += len(preds)
        matched_valid: set[int] = set()
        if len(preds) and len(valid_box_array):
            order = np.argsort(-preds[:, 4], kind="mergesort")
            overlaps = wider_iou_matrix(valid_box_array, preds[:, :4])
            for pred_index in order:
                if preds[pred_index, 4] < score_threshold:
                    continue
                overlaps_col = overlaps[:, pred_index]
                best = int(np.argmax(overlaps_col))
                if float(overlaps_col[best]) >= iou_threshold and best not in matched_valid:
                    matched_valid.add(best)
                    true_positive_predictions += 1
        for local_index, original_index in enumerate(valid_indices):
            attrs = attributes[original_index]
            is_matched = local_index in matched_valid
            gt_total += 1
            if is_matched:
                matched_total += 1
            for attribute_name in ("blur", "expression", "illumination", "occlusion", "pose"):
                bucket = _attribute_bucket(attribute_name, int(attrs.get(attribute_name, 0)))
                entry = ensure(attribute_name, bucket)
                entry["total"] += 1
                entry["matched"] += int(is_matched)
            area = float(max(0.0, boxes[original_index, 2]) * max(0.0, boxes[original_index, 3]))
            side = area ** 0.5
            if side < 10:
                size_bucket = "lt_10px"
            elif side < 20:
                size_bucket = "10_to_20px"
            elif side < 40:
                size_bucket = "20_to_40px"
            elif side < 80:
                size_bucket = "40_to_80px"
            elif side < 160:
                size_bucket = "80_to_160px"
            else:
                size_bucket = "ge_160px"
            entry = ensure("face_size", size_bucket)
            entry["total"] += 1
            entry["matched"] += int(is_matched)

    output_scenarios: dict[str, dict[str, Any]] = {}
    for category, buckets in scenarios.items():
        output_scenarios[category] = {}
        for bucket, counts in buckets.items():
            output_scenarios[category][bucket] = {
                "ground_truth_faces": counts["total"],
                "matched_faces": counts["matched"],
                "recall": counts["matched"] / counts["total"] if counts["total"] else None,
            }
    overall_precision = (
        true_positive_predictions / predictions_considered if predictions_considered else None
    )
    return {
        "score_threshold": float(score_threshold),
        "iou_threshold": float(iou_threshold),
        "valid_ground_truth_faces": int(gt_total),
        "matched_ground_truth_faces": int(matched_total),
        "recall": matched_total / gt_total if gt_total else None,
        "predictions_at_threshold": int(predictions_considered),
        "precision": overall_precision,
        "scenarios": output_scenarios,
        "note": (
            "Scenario recall uses all valid annotation boxes (invalid=0) and raw "
            "detector scores at score_threshold; it is a diagnostic breakdown, "
            "not the official easy/medium/hard AP protocol."
        ),
    }
