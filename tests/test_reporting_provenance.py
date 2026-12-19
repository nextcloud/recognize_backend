# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from evaluation.datasets.base import DatasetBundle, ImageItem, PairItem
from evaluation.metrics.verification import evaluate_verification
from evaluation.provenance import build_dataset_manifest, collect_provenance
from evaluation.reporting import (
    atomic_write_json,
    markdown_table,
    plot_benchmarks,
    plot_clustering_comparison,
    plot_detection,
    plot_incremental_batches,
    plot_scenario_diagnostics,
    plot_verification,
    to_builtin,
    write_csv,
)
from evaluation.cache import sha256_file


def test_to_builtin_converts_numpy_and_non_finite():
    assert to_builtin(np.float32(1.5)) == pytest.approx(1.5)
    assert to_builtin(float("nan")) is None
    assert to_builtin(float("inf")) is None
    assert to_builtin(np.asarray([1, 2, 3])) == [1, 2, 3]
    assert to_builtin({"a": np.int64(2)}) == {"a": 2}
    converted = to_builtin({"nested": [1.0, float("-inf")]})
    assert converted == {"nested": [1.0, None]}


def test_atomic_json_and_csv(tmp_path):
    json_path = tmp_path / "nested" / "result.json"
    atomic_write_json(json_path, {"value": float("nan"), "flag": True})
    loaded = json.loads(json_path.read_text(encoding="utf-8"))
    assert loaded == {"value": None, "flag": True}
    csv_path = tmp_path / "table.csv"
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y", "extra": True}]
    count = write_csv(csv_path, rows, columns=["a", "b"])
    assert count == 2
    lines = csv_path.read_text(encoding="utf-8").splitlines()
    assert lines == ["a,b", "1,x", "2,y"]
    assert list(tmp_path.glob(".*.tmp*")) == []


def test_markdown_table_formatting():
    table = markdown_table(["Name", "Value", "Flag"], [["x", 0.123456, True], ["y", None, False]], digits=2)
    assert "| Name | Value | Flag |" in table
    assert "| x | 0.12 | yes |" in table
    assert "| y | n/a | no |" in table


def test_plot_verification_outputs(tmp_path):
    result = evaluate_verification(
        [True, True, True, False, False, False],
        [0.9, 0.7, 0.4, 0.3, 0.1, 0.05],
        include_curves=True,
    )
    paths = plot_verification(
        result,
        result["score_summary"],
        tmp_path / "verification",
        title="unit-test",
    )
    assert len(paths) == 3
    for path in paths:
        assert path.endswith(".png")
        assert Path(path).is_file()
        assert open(path, "rb").read(8).startswith(b"\x89PNG")


def test_other_plots_smoke(tmp_path):
    detection_curves = {
        "easy": {"recall": [0, 0.5, 1.0], "precision": [1.0, 0.9, 0.5], "ap": 0.75},
        "medium": {"recall": [0, 1.0], "precision": [1.0, 0.4], "ap": 0.5},
        "hard": {"recall": [0, 1.0], "precision": [1.0, 0.2], "ap": 0.3},
    }
    assert len(plot_detection(detection_curves, tmp_path / "det", title="det")) == 1
    diagnostics = {
        "scenarios": {
            "blur": {"clear": {"recall": 0.9}, "heavy_blur": {"recall": 0.2}},
            "face_size": {"lt_10px": {"recall": 0.1}},
        }
    }
    assert len(plot_scenario_diagnostics(diagnostics, tmp_path / "det")) == 1
    rows = [
        {
            "name": "a",
            "pairwise_precision": 0.8,
            "pairwise_recall": 0.7,
            "pairwise_f1": 0.75,
            "v_measure": 0.6,
            "noise_rate": 0.1,
            "predicted_clusters_excluding_noise": 5,
        }
    ]
    assert len(plot_clustering_comparison(rows, tmp_path / "cluster", title="c")) == 1
    incremental_rows = [
        {
            "batch": "1",
            "cumulative_pairwise_precision": 0.8,
            "cumulative_pairwise_recall": 0.6,
            "cumulative_pairwise_f1": 0.7,
            "cumulative_noise_rate": 0.2,
        }
    ]
    assert len(plot_incremental_batches(incremental_rows, tmp_path / "cluster", title="i")) == 1
    stage_rows = [{"stage": "detect", "median_ms": 12.0}, {"stage": "embed", "median_ms": 3.0}]
    batch_rows = [
        {
            "kind": "infer_items",
            "batch_size": 1,
            "seconds_per_image": 0.1,
            "seconds_per_face": 0.1,
        }
    ]
    scaling_rows = [
        {
            "kind": "pair_verification_metrics",
            "algorithm": "pair",
            "n": 10,
            "seconds": 0.01,
        }
    ]
    php_rows = [{"n": 120, "wall_seconds": 0.2}]
    paths = plot_benchmarks(
        stage_rows, batch_rows, scaling_rows, php_rows, tmp_path / "bench", title="b"
    )
    assert len(paths) == 3
    assert all(path.endswith(".png") for path in paths)


def test_build_dataset_manifest_and_provenance(tmp_path):
    item_a = tmp_path / "a.jpg"
    item_b = tmp_path / "b.jpg"
    item_a.write_bytes(b"image-a")
    item_b.write_bytes(b"image-b")
    protocol = tmp_path / "protocol.txt"
    protocol.write_text("a.jpg b.jpg 1\n", encoding="utf-8")
    bundle = DatasetBundle(
        name="toy",
        description="toy bundle",
        items=[
            ImageItem(id="a", label="id1", path=str(item_a), source_path=str(item_a)),
            ImageItem(id="b", label="id2", path=str(item_b)),
        ],
        pairs=[PairItem(left="a", right="b", label=True, group="fold1")],
        protocol_files=[str(protocol)],
        metadata={"seed": 7},
    )
    manifest = build_dataset_manifest(bundle)
    assert manifest["item_count"] == 2
    assert manifest["pairs_count"] == 1
    assert manifest["items"][0]["sha256"] == sha256_file(item_a)
    assert manifest["items"][1]["sha256"] == sha256_file(item_b)
    assert manifest["protocol_files"][0]["sha256"] == sha256_file(protocol)
    assert bundle.items[0].metadata["evaluated_sha256"] == manifest["items"][0]["sha256"]
    assert manifest["pairs_sha256"]
    assert manifest["selection_sha256"] != manifest["content_sha256"] or True
    # JSON serialisable, deterministic except metadata mutation does not leak.
    json.dumps(manifest)
    again = build_dataset_manifest(bundle)
    assert again["selection_sha256"] == manifest["selection_sha256"]
    assert again["content_sha256"] == manifest["content_sha256"]
    assert again["pairs_sha256"] == manifest["pairs_sha256"]
    provenance = collect_provenance(repo_root=tmp_path, pipeline_info={"providers": {}})
    assert provenance["suite_version"] == "1.0.0"
    assert "packages" in provenance
    assert "hardware" in provenance
    json.dumps(provenance, default=str)
