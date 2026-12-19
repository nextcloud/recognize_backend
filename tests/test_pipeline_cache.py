# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import json

import numpy as np
import pytest

from evaluation.cache import EmbeddingCache
from evaluation.datasets.base import ImageItem
from evaluation.pipeline import ProductionFacePipeline, extract_dataset_items


class FakeFacePipeline:
    """Minimal stand-in implementing the production FacePipeline methods."""

    def __init__(self, outputs_by_path=None, *, load_failure=None, detect_result=None):
        self.outputs_by_path = outputs_by_path or {}
        self.load_failure = load_failure
        self.detect_result = detect_result
        self.detector = type("Detector", (), {"det_thresh": 0.5})()
        self.calls = 0
        self.current_path = None
        self.last_batch_shapes = []

    def load(self, path):
        if self.load_failure == "return-none":
            return None
        if self.load_failure == "raise":
            raise OSError("cannot decode")
        self.current_path = path
        return np.zeros((10, 10, 3), dtype=np.uint8)

    def infer_items(self, images):
        self.calls += 1
        # The adapter evaluates one image per call.
        assert len(images) == 1
        self.last_batch_shapes.append(np.asarray(images[0]).shape)
        return [self.outputs_by_path.get(self.current_path, "")]

    def detect(self, image):
        if isinstance(self.detect_result, Exception):
            raise self.detect_result
        if callable(self.detect_result):
            return self.detect_result(self.detector.det_thresh)
        if self.detect_result is not None:
            return self.detect_result
        return np.zeros((0, 5), dtype=np.float32), None


def test_extract_path_statuses():
    pipeline = ProductionFacePipeline(FakeFacePipeline(load_failure="raise"))
    result = pipeline.extract_path("/nonexistent")
    assert result["status"] == "unreadable"
    assert result["vector"] is None

    pipeline = ProductionFacePipeline(FakeFacePipeline(load_failure="return-none"))
    assert pipeline.extract_path("x")["status"] == "unreadable"

    pipeline = ProductionFacePipeline(
        FakeFacePipeline(
            outputs_by_path={
                "no-face": "",
                "broken": "not json",
                "bad-vector": json.dumps({"x": 0, "y": 0, "width": 0.5, "height": 0.5, "score": 0.9, "angle": 0, "vector": [0, 0]}),
            }
        )
    )
    assert pipeline.extract_path("no-face")["status"] == "no_face"
    assert pipeline.extract_path("broken")["status"] == "no_face"
    assert pipeline.extract_path("bad-vector")["status"] == "embedding_error"


def test_extract_path_selects_largest_face_and_normalizes():
    faces = [
        {
            "x": 0.1,
            "y": 0.1,
            "width": 0.2,
            "height": 0.2,
            "score": 0.8,
            "angle": 1.0,
            "vector": [3.0, 4.0],
        },
        {
            "x": 0.5,
            "y": 0.5,
            "width": 0.4,
            "height": 0.3,
            "score": 0.95,
            "angle": 2.0,
            "vector": [6.0, 8.0],
        },
    ]
    output = "\n".join(json.dumps(face) for face in faces)
    fake = FakeFacePipeline()
    fake.outputs_by_path["multi"] = output
    pipeline = ProductionFacePipeline(fake)
    result = pipeline.extract_path("multi")
    assert result["status"] == "ok"
    assert result["face_count"] == 2
    assert result["multiple_faces"] is True
    assert result["selected_face"]["selected_index"] == 1
    assert result["selected_face"]["score"] == 0.95
    assert np.allclose(result["vector"], [0.6, 0.8])
    assert result["face_scores"] == [0.8, 0.95]


def test_extract_dataset_items_uses_cache_and_counts():
    class PathAwareFake(FakeFacePipeline):
        def infer_items(self, images):
            raise AssertionError("Should be served from cache on second pass")

    first_fake = FakeFacePipeline()
    # write files and point outputs by path
    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        files = {}
        for name, content in (("a", b"aaa"), ("b", b"bbb"), ("c", b"ccc")):
            path = root / name
            path.write_bytes(content)
            files[name] = str(path)
        first_fake.outputs_by_path[files["a"]] = json.dumps(
            {
                "x": 0.1,
                "y": 0.1,
                "width": 0.2,
                "height": 0.2,
                "score": 0.9,
                "angle": 0.0,
                "vector": [2.0, 0.0],
            }
        )
        first_fake.outputs_by_path[files["b"]] = ""
        first_fake.outputs_by_path[files["c"]] = json.dumps(
            {"x": 0, "y": 0, "width": 0.2, "height": 0.2, "score": 0.9, "angle": 0, "vector": [0, 0]}
        )
        items = [
            ImageItem(id="a", label="id1", path=files["a"]),
            ImageItem(id="b", label="id2", path=files["b"]),
            ImageItem(id="c", label="id3", path=files["c"]),
            ImageItem(id="missing", label="id4", path=str(root / "missing")),
        ]
        cache_path = root / "cache.npz"
        cache = EmbeddingCache(cache_path, "test-signature")
        pipeline = ProductionFacePipeline(first_fake)
        records, counts = extract_dataset_items(pipeline, items, cache=cache)
        assert records["a"]["status"] == "ok"
        assert records["a"]["vector"].tolist() == [1.0, 0.0]
        assert records["a"]["multiple_faces"] is False
        assert records["b"]["status"] == "no_face"
        assert records["c"]["status"] == "embedding_error"
        assert records["missing"]["status"] == "unreadable"
        assert counts["images_considered"] == 4
        assert counts["images_embedded"] == 1
        assert counts["identities_embedded"] == 1
        assert counts["no_face"] == 1
        assert counts["embedding_errors"] == 1
        assert counts["unreadable"] == 1
        assert counts["images_loaded_from_cache"] == 0
        assert cache_path.is_file()

        second_cache = EmbeddingCache(cache_path, "test-signature")
        pipeline2 = ProductionFacePipeline(PathAwareFake())
        items2 = [ImageItem(id=item.id, label=item.label, path=item.path) for item in items[:3]]
        records2, counts2 = extract_dataset_items(pipeline2, items2, cache=second_cache)
        assert counts2["images_loaded_from_cache"] == 3
        assert counts2["images_processed"] == 0
        assert records2["a"]["vector"].tolist() == [1.0, 0.0]
        assert records2["b"]["status"] == "no_face"
        assert records2["c"]["status"] == "embedding_error"
        assert all(record["from_cache"] for record in records2.values())


def test_detect_path_threshold_override_restores_value():
    seen_thresholds = []

    def detect_factory(threshold):
        seen_thresholds.append(threshold)
        return (
            np.asarray([[1.0, 2.0, 11.0, 22.0, 0.9], [5.0, 6.0, 15.0, 16.0, 0.03]], dtype=np.float32),
            np.zeros((2, 5, 2), dtype=np.float32),
        )

    fake = FakeFacePipeline(detect_result=detect_factory)
    pipeline = ProductionFacePipeline(fake)
    result = pipeline.detect_path("x", score_threshold=0.02)
    assert result["status"] == "ok"
    assert result["image_width"] == 10 and result["image_height"] == 10
    assert np.allclose(
        result["boxes"],
        [
            [1.0, 2.0, 10.0, 20.0, 0.9],
            [5.0, 6.0, 10.0, 10.0, 0.03],
        ],
    )
    assert seen_thresholds == [0.02]
    assert fake.detector.det_thresh == 0.5
    # A second call without override must keep the production value.
    result2 = pipeline.detect_path("x")
    assert seen_thresholds == [0.02, 0.5]
    assert fake.detector.det_thresh == 0.5
    assert result2["status"] == "ok"


def test_detect_path_error_and_unreadable():
    fake = FakeFacePipeline(detect_result=RuntimeError("boom"))
    pipeline = ProductionFacePipeline(fake)
    result = pipeline.detect_path("x", score_threshold=0.1)
    assert result["status"] == "detection_error"
    assert result["boxes"] == []
    assert "boom" in result["error"]
    assert fake.detector.det_thresh == 0.5

    unreadable_pipeline = ProductionFacePipeline(FakeFacePipeline(load_failure="raise"))
    assert unreadable_pipeline.detect_path("x")["status"] == "unreadable"


def test_diagnostic_image_padding_is_opt_in_and_affects_signature():
    fake_default = FakeFacePipeline()
    default_pipeline = ProductionFacePipeline(fake_default)
    default_result = default_pipeline.extract_path("x")
    assert default_result["status"] == "no_face"
    assert fake_default.last_batch_shapes == [(10, 10, 3)]

    fake_padded = FakeFacePipeline()
    padded_pipeline = ProductionFacePipeline(fake_padded, image_padding=4)
    padded_result = padded_pipeline.extract_path("x")
    assert padded_result["status"] == "no_face"
    assert fake_padded.last_batch_shapes == [(18, 18, 3)]
    metadata = padded_pipeline.metadata()
    assert metadata["evaluation_image_padding_pixels"] == 4
    assert "diagnostic_only" in metadata["evaluation_preprocessing"]

    zero_padding_pipeline = ProductionFacePipeline(FakeFacePipeline(), image_padding=0)
    assert default_pipeline.cache_signature() == zero_padding_pipeline.cache_signature()
    assert padded_pipeline.cache_signature() != default_pipeline.cache_signature()
    with pytest.raises(ValueError):
        ProductionFacePipeline(FakeFacePipeline(), image_padding=-1)
