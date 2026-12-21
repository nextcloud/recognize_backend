# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Model-free tests for the offline detection/filter benchmark helpers."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = (
    ROOT
    / "docs"
    / "benchmarks"
    / "nextcloud_face_benchmark_2026"
    / "scripts"
    / "detection_filter_benchmark.py"
)


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("detection_filter_benchmark", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


benchmark = _load_benchmark_module()


def _manifest():
    return {
        "files": [
            {
                "file": "main.jpg",
                "subject": "subject_1",
                "expected_face_x": 0.1,
                "expected_face_y": 0.1,
                "expected_face_width": 0.2,
                "expected_face_height": 0.2,
            },
            {
                "file": "missed.jpg",
                "subject": "subject_2",
                "expected_face_x": 0.4,
                "expected_face_y": 0.4,
                "expected_face_width": 0.2,
                "expected_face_height": 0.2,
            },
        ]
    }


def _result(file_name, accepted, decisions):
    return {
        "file": file_name,
        "width": 1000.0,
        "height": 800.0,
        "seconds": 1.0,
        "error": None,
        "accepted": accepted,
        "decisions": decisions,
    }


def test_self_test_passes(capsys):
    assert benchmark.run_self_test() == 0
    assert "self-test passed" in capsys.readouterr().out


def test_evaluate_results_matches_main_by_iou_and_counts_extras():
    results = [
        _result(
            "main.jpg",
            [
                {"box": [0.1, 0.1, 0.2, 0.2], "score": 0.95, "clipped": True},
                {"box": [0.6, 0.6, 0.1, 0.1], "score": 0.71, "clipped": False},
            ],
            [
                {"decision": "accepted", "reason": "accepted"},
                {"decision": "accepted", "reason": "accepted"},
                {
                    "decision": "rejected",
                    "reason": "all_landmarks_outside_image",
                    "detection_confidence": 0.9,
                },
            ],
        ),
        _result("missed.jpg", [], []),
    ]

    report = benchmark.evaluate_results(results, _manifest())

    assert report["images_processed"] == 2
    assert report["main_faces_detected"] == 1
    assert report["main_faces_missed"] == 1
    assert report["main_detection_recall"] == 0.5
    assert report["extra_detections"] == 1
    assert report["accepted_detections"] == 2
    assert report["raw_candidates"] == 3
    assert report["rejected_candidates"] == 1
    assert report["rejection_reasons"] == {"all_landmarks_outside_image": 1}
    assert report["landmark_rejected_files"] == ["main.jpg"]
    assert report["missed_main_faces"][0]["file"] == "missed.jpg"
    assert report["boxes_clamped"] == 1
    assert report["boxes_out_of_normalized_bounds"] == 0
    assert report["files_with_multiple_detections"] == 1
    assert report["extra_detection_files"][0]["file"] == "main.jpg"


def test_evaluate_results_rejects_wrong_box_as_missed_with_extra():
    results = [
        _result(
            "main.jpg",
            [{"box": [0.8, 0.8, 0.1, 0.1], "score": 0.8, "clipped": False}],
            [{"decision": "accepted", "reason": "accepted"}],
        )
    ]

    report = benchmark.evaluate_results(results, _manifest())

    assert report["main_faces_detected"] == 0
    assert report["extra_detections"] == 1
    assert report["missed_main_faces"][0]["best_iou"] == 0.0
    assert report["unprocessed_files"] == 1


def test_threshold_hard_cases_include_multi_extra_and_missed():
    results = [
        _result(
            "main.jpg",
            [
                {"box": [0.1, 0.1, 0.2, 0.2], "score": 0.95, "clipped": False},
                {"box": [0.6, 0.6, 0.1, 0.1], "score": 0.71, "clipped": False},
            ],
            [],
        ),
        _result("missed.jpg", [], []),
    ]

    assert benchmark.threshold_hard_cases(results, _manifest()) == ["main.jpg", "missed.jpg"]


def test_build_snapshot_rows_assigns_only_groups_with_minimum_size():
    results = [
        _result(
            "main.jpg",
            [
                {"box": [0.1, 0.1, 0.2, 0.2], "score": 0.95, "vector": [1.0, 0.0]},
                {"box": [0.6, 0.6, 0.1, 0.1], "score": 0.71, "vector": [0.0, 1.0]},
            ],
            [],
        )
    ]

    rows = benchmark.build_snapshot_rows(
        results,
        [
            {"face_ids": ["main.jpg::0", "main.jpg::1"]},
            {"face_ids": ["missing.jpg::0"]},
        ],
        min_cluster_size=2,
    )

    assert [(row["detection_id"], row["cluster_id"]) for row in rows] == [
        ("main.jpg::0", 1),
        ("main.jpg::1", 1),
    ]


def test_evaluator_rows_match_evaluate_grouping_contract():
    data_dir = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "data"
    )
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    subset = {
        "benchmark": manifest["benchmark"],
        "selection": manifest["selection"],
        "files": manifest["files"][:3],
    }
    ground_truth = {item["file"]: item for item in subset["files"]}
    rows = []
    for item in subset["files"]:
        rows.append(
            {
                "file": item["file"],
                "cluster_id": 1,
                "detection_id": f"{item['file']}::0",
                "x": item["expected_face_x"],
                "y": item["expected_face_y"],
                "width": item["expected_face_width"],
                "height": item["expected_face_height"],
            }
        )
    evaluator_path = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "scripts"
        / "evaluate_grouping.py"
    )
    spec = importlib.util.spec_from_file_location("evaluate_grouping_contract", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(evaluator)
    report, _ = evaluator.evaluate(
        benchmark.evaluator_rows(rows),
        subset,
        ground_truth,
    )
    assert report["detections_total"] == len(subset["files"])
    assert report["unexpected_files"] == []


def test_box_helpers():
    assert benchmark.bbox_iou((0, 0, 1, 1), (0, 0, 1, 1)) == 1.0
    assert benchmark.bbox_iou((0, 0, 1, 1), (2, 2, 1, 1)) == 0.0
    width, height = 800.0, 600.0
    assert benchmark.box_was_clipped(
        {"left": -5.0, "top": 10.0, "right": 100.0, "bottom": 100.0}, width, height
    )
    assert benchmark.box_was_clipped(
        {"left": 10.0, "top": 10.0, "right": width + 5.0, "bottom": 100.0}, width, height
    )
    assert not benchmark.box_was_clipped(
        {"left": 0.0, "top": 0.0, "right": width, "bottom": height}, width, height
    )
    assert benchmark.box_within_normalized_bounds((0.0, 0.0, 1.0, 1.0))
    assert not benchmark.box_within_normalized_bounds((-0.01, 0.0, 0.1, 0.1))
    assert not benchmark.box_within_normalized_bounds((0.0, 0.0, 0.0, 0.1))


def test_cli_self_test_returns_zero():
    assert benchmark.main(["--self-test"]) == 0


def test_committed_benchmark_artifact_has_required_keys():
    path = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "data"
        / "detection_filter_benchmark.json"
    )
    if not path.exists():
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    assert report["detection"]["images_total"] == 1383
    assert report["detection"]["errors"] == []
    assert report["detection"]["main_faces_detected"] == 1381
    assert report["detection"]["main_faces_missed"] == 2
    assert report["detection"]["extra_detections"] == 23
    assert report["detection"]["rejection_reasons"] == {"all_landmarks_outside_image": 2}
    assert report["detection"]["landmark_rejected_files"] == [
        "face_0352.jpg",
        "face_0508.jpg",
    ]
    assert report["detection"]["boxes_out_of_normalized_bounds"] == 0
    assert report["grouping"]["result"]["detections_total"] == 1404
    assert report["grouping"]["result"]["extra_unlabelled_detections"] == 23
    assert report["grouping"]["result"]["pairwise_precision"] == 1.0
    assert report["grouping"]["result"]["mixed_clusters"] == 0
    snapshot = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "data"
        / "offline_post_filter_snapshot.csv"
    )
    with snapshot.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1404


def test_offline_snapshot_reproduces_committed_grouping_metrics():
    data_dir = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "data"
    )
    artifact = data_dir / "detection_filter_benchmark.json"
    snapshot = data_dir / "offline_post_filter_snapshot.csv"
    if not artifact.exists() or not snapshot.exists():
        return
    report = json.loads(artifact.read_text(encoding="utf-8"))
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    ground_truth = {item["file"]: item for item in manifest["files"]}
    rows = []
    with snapshot.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cluster_id = int(row["cluster_id"]) if row["cluster_id"] not in ("", "NULL", "null") else -1
            rows.append(
                {
                    "file": row["file"],
                    "cluster_id": cluster_id,
                    "detection_id": row["detection_id"],
                    "bbox": (
                        float(row["x"]),
                        float(row["y"]),
                        float(row["width"]),
                        float(row["height"]),
                    ),
                }
            )
    evaluator_path = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "scripts"
        / "evaluate_grouping.py"
    )
    spec = importlib.util.spec_from_file_location("evaluate_grouping_test", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(evaluator)
    recomputed, _outcomes = evaluator.evaluate(rows, manifest, ground_truth)
    committed = report["grouping"]["result"]
    for key in (
        "detections_total",
        "labelled_detections",
        "extra_unlabelled_detections",
        "assigned_detections",
        "ungrouped_detections",
        "clusters_created",
        "identities_fully_intact",
        "identities_split",
        "identities_all_noise",
        "pairwise_precision",
        "pairwise_recall",
        "pairwise_f1",
        "mixed_clusters",
    ):
        assert recomputed[key] == committed[key], key


def _load_grouping_evaluator():
    evaluator_path = (
        ROOT
        / "docs"
        / "benchmarks"
        / "nextcloud_face_benchmark_2026"
        / "scripts"
        / "evaluate_grouping.py"
    )
    spec = importlib.util.spec_from_file_location("evaluate_grouping_extension", evaluator_path)
    evaluator = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(evaluator)
    return evaluator


def test_grouping_evaluator_identity_bucket_boundaries():
    evaluator = _load_grouping_evaluator()
    assert [evaluator.identity_bucket(n) for n in (1, 2, 3, 4, 8, 9, 15, 16, 20)] == [
        "1", "2", "3", "4-8", "4-8", "9-15", "9-15", "16+", "16+",
    ]


def test_grouping_evaluator_accepts_manifest_override_and_large_bucket(tmp_path):
    evaluator = _load_grouping_evaluator()
    files = [
        {
            "file": f"ext_{i:04d}.jpg",
            "subject": "lfw_subject_001",
            "expected_face_x": 0.1,
            "expected_face_y": 0.1,
            "expected_face_width": 0.2,
            "expected_face_height": 0.2,
        }
        for i in range(9)
    ]
    manifest = {
        "benchmark": "extension-test",
        "selection": {"identity_count": 1},
        "files": files,
    }
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    loaded, gt = evaluator.load_ground_truth(manifest_path)
    assert loaded["benchmark"] == "extension-test"
    rows = [
        {
            "file": item["file"],
            "cluster_id": 1,
            "detection_id": f"det-{i}",
            "bbox": (0.1, 0.1, 0.2, 0.2),
        }
        for i, item in enumerate(files)
    ]
    report, _outcomes = evaluator.evaluate(rows, loaded, gt)
    assert list(report["by_identity_size"]) == ["9-15"]
    assert report["by_identity_size"]["9-15"]["identities"] == 1
    assert report["identities_fully_intact"] == 1
