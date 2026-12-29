# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import numpy as np
import pytest

from evaluation.metrics.detection import (
    GroundTruthImage,
    WiderAnnotation,
    detection_scenario_diagnostics,
    evaluate_detection,
    parse_wider_annotations,
    standard_iou_matrix,
    voc_ap,
    wider_iou_matrix,
)


def test_pixel_inclusive_iou_matches_official_formula():
    box = np.asarray([[0.0, 0.0, 9.0, 9.0]])
    iou = wider_iou_matrix(box, box)
    assert iou.shape == (1, 1)
    assert iou[0, 0] == pytest.approx(1.0)
    # Boxes [0,0,9,9] and [0,0,4,9]: official coordinates x2 = x+w etc with +1
    # intersection width = 5, height = 10, area_a = 10*10 = 100, area_b=5*10=50
    # union = 100+50-50=100 -> IoU = 0.5.
    other = np.asarray([[0.0, 0.0, 4.0, 9.0]])
    assert wider_iou_matrix(box, other)[0, 0] == pytest.approx(0.5)
    # Standard continuous boxes [0, 9] x [0, 9] and [0, 4] x [0, 9]:
    # intersection 4*9=36, union 81+36-36=81 -> 36/81 = 4/9.
    assert standard_iou_matrix(box, other)[0, 0] == pytest.approx(4 / 9)
    assert wider_iou_matrix(np.zeros((0, 4)), box).shape == (0, 1)


def test_voc_ap_monotonic_envelope():
    recall = np.asarray([0.0, 0.25, 0.5, 1.0])
    precision = np.asarray([0.0, 1.0, 0.5, 0.25])
    # Envelope precision = [1,1,1,0.5,0.25,0] over mrec=[0,0,0.25,0.5,1,1]:
    # 0.25*1 + 0.25*0.5 + 0.5*0.25 = 0.5.
    assert voc_ap(recall, precision) == pytest.approx(0.5)
    assert voc_ap(np.asarray([0.0]), np.asarray([1.0])) == pytest.approx(0.0)


def test_parse_wider_annotations_attributes(tmp_path):
    annotation_file = tmp_path / "wider_face_val_bbx_gt.txt"
    annotation_file.write_text(
        "0--Parade/0_Parade_marchingband_1_849.jpg\n"
        "2\n"
        "449 330 122 149 0 0 0 0 0 0\n"
        "10 20 30 40 2 1 1 0 1 1\n"
        "0--Parade/empty.jpg\n"
        "0\n",
        encoding="utf-8",
    )
    parsed = parse_wider_annotations(annotation_file)
    assert set(parsed) == {
        "0--Parade/0_Parade_marchingband_1_849.jpg",
        "0--Parade/empty.jpg",
    }
    entry = parsed["0--Parade/0_Parade_marchingband_1_849.jpg"]
    assert entry.boxes.shape == (2, 4)
    assert entry.boxes[0].tolist() == [449, 330, 122, 149]
    assert entry.attributes[0]["blur"] == 0
    assert entry.attributes[1] == {
        "blur": 2,
        "expression": 1,
        "illumination": 1,
        "invalid": 0,
        "occlusion": 1,
        "pose": 1,
    }
    assert parsed["0--Parade/empty.jpg"].boxes.shape == (0, 4)


def test_official_matching_ignore_and_ap():
    gt = {
        "img1": GroundTruthImage(
            boxes=np.asarray([[0.0, 0.0, 9.0, 9.0], [20.0, 20.0, 9.0, 9.0]]),
            keep_indices=np.asarray([0]),
        ),
        "img2": GroundTruthImage(
            boxes=np.asarray([[5.0, 5.0, 9.0, 9.0]]),
            keep_indices=np.asarray([0]),
        ),
    }
    predictions = {
        "img1": [
            [20.0, 20.0, 9.0, 9.0, 0.99],  # matches ignored GT box -> ignored
            [0.0, 0.0, 9.0, 9.0, 0.9],  # matches kept GT -> TP
            [0.0, 0.0, 9.0, 9.0, 0.8],  # duplicate -> FP
        ],
        "img2": [[5.0, 5.0, 9.0, 9.0, 0.7]],  # TP
    }
    result = evaluate_detection(gt, predictions, include_full_curve=False)
    assert result["images"] == 2
    assert result["total_ground_truth_faces"] == 2
    assert result["predictions_total"] == 4
    assert result["predictions_ignored"] == 1
    assert result["predictions_evaluated"] == 3
    assert result["score_normalisation"]["raw_min"] == pytest.approx(0.7)
    assert result["score_normalisation"]["raw_max"] == pytest.approx(0.99)
    assert len(result["thresholds"]) == 1000
    assert result["thresholds"][0] == pytest.approx(0.999)
    assert result["thresholds"][-1] == pytest.approx(0.0)
    # All GT recalled at low thresholds with precision 2/3; VOC-envelope AP
    # is 0.5*1.0 + 0.5*(2/3) = 0.8333.
    assert result["recall"][-1] == pytest.approx(1.0)
    assert result["precision"][-1] == pytest.approx(2 / 3)
    assert result["ap"] == pytest.approx(5 / 6, abs=0.01)
    assert result["full_pr_curve"] is None
    full = evaluate_detection(gt, predictions, include_full_curve=True)
    # The highest evaluated (non-ignored) prediction score is 0.9, globally
    # normalised against raw min=0.7 and raw max=0.99 (from the ignored box).
    assert full["full_pr_curve"]["threshold"][0] == pytest.approx((0.9 - 0.7) / (0.99 - 0.7))


def test_empty_ground_truth_image_is_skipped():
    gt = {
        "empty": GroundTruthImage(boxes=np.zeros((0, 4)), keep_indices=np.zeros(0, dtype=np.int64)),
        "img": GroundTruthImage(
            boxes=np.asarray([[1.0, 1.0, 5.0, 5.0]]),
            keep_indices=np.asarray([0]),
        ),
    }
    predictions = {
        "empty": [[0.0, 0.0, 5.0, 5.0, 0.95]],
        "img": [[1.0, 1.0, 5.0, 5.0, 0.9]],
    }
    result = evaluate_detection(gt, predictions)
    assert result["images_skipped_no_gt_boxes"] == 1
    assert result["total_ground_truth_faces"] == 1
    assert result["predictions_ignored"] == 1
    assert result["recall"][-1] == pytest.approx(1.0)
    assert result["precision"][-1] == pytest.approx(1.0)


def test_detection_scenario_diagnostics_buckets():
    annotation = WiderAnnotation(
        image_key="x.jpg",
        boxes=np.asarray(
            [
                [0.0, 0.0, 20.0, 20.0],
                [100.0, 100.0, 5.0, 5.0],
                [200.0, 200.0, 50.0, 50.0],
            ]
        ),
        attributes=[
            {"blur": 0, "expression": 0, "illumination": 0, "invalid": 0, "occlusion": 0, "pose": 0},
            {"blur": 2, "expression": 1, "illumination": 1, "invalid": 1, "occlusion": 2, "pose": 1},
            {"blur": 0, "expression": 0, "illumination": 0, "invalid": 0, "occlusion": 0, "pose": 0},
        ],
    )
    predictions = {
        "x.jpg": [
            [0.0, 0.0, 20.0, 20.0, 0.95],
            [200.0, 200.0, 50.0, 50.0, 0.4],  # below threshold 0.5
        ]
    }
    diagnostics = detection_scenario_diagnostics(
        {"x.jpg": annotation}, predictions, score_threshold=0.5
    )
    assert diagnostics["valid_ground_truth_faces"] == 2
    assert diagnostics["matched_ground_truth_faces"] == 1
    assert diagnostics["recall"] == pytest.approx(0.5)
    assert diagnostics["predictions_at_threshold"] == 1
    assert diagnostics["precision"] == pytest.approx(1.0)
    assert diagnostics["scenarios"]["blur"]["clear"]["recall"] == pytest.approx(0.5)
    assert "heavy_blur" not in diagnostics["scenarios"]["blur"]  # invalid excluded
    assert diagnostics["scenarios"]["face_size"]["20_to_40px"]["ground_truth_faces"] == 1
    assert diagnostics["scenarios"]["face_size"]["20_to_40px"]["matched_faces"] == 1
    assert diagnostics["scenarios"]["face_size"]["40_to_80px"]["ground_truth_faces"] == 1
    assert diagnostics["scenarios"]["face_size"]["40_to_80px"]["matched_faces"] == 0
