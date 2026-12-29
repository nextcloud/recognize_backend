# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Contract and coordinate tests for the smart-face-recognition integration.

The tests use a fake FaceService so they run without model weights. They cover
the Recognize TaskProcessing output contract: normalised x/y/width/height
fractions in [0, 1], detector filtering, malformed package output and the
round trip from original-image pixels to stored fractions and back.
"""
from __future__ import annotations

import importlib
import json
import math
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest

LIB_DIR = Path(__file__).resolve().parents[1] / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))

# Import smart_face without executing classifiers/__init__.py, which eagerly
# imports the torch-based audio/image/video classifiers.
if "classifiers" not in sys.modules:
    package = types.ModuleType("classifiers")
    package.__path__ = [str(LIB_DIR / "classifiers")]
    sys.modules["classifiers"] = package
smart_face = importlib.import_module("classifiers.smart_face")


def _embedding() -> list[float]:
    return [1.0] + [0.0] * 511


def _face(
    box: object = None,
    *,
    backend: str = "scrfd",
    score: object = 0.95,
    embedding: object = None,
    landmarks: object = None,
) -> dict:
    face = {
        "box": {"left": 10.0, "top": 20.0, "right": 110.0, "bottom": 120.0} if box is None else box,
        "detector_backend": backend,
        "detection_confidence": score,
        "embedding": _embedding() if embedding is None else embedding,
    }
    if landmarks is not None:
        face["landmarks"] = landmarks
    return face


@dataclass
class _AttrBox:
    left: float
    top: float
    right: float
    bottom: float


class _FakeService:
    def __init__(self, result):
        self.result = result
        self.calls: list[tuple[bytes, bool]] = []

    def detect_faces_detailed(self, data: bytes, *, include_embeddings: bool = False):
        self.calls.append((data, include_embeddings))
        return self.result


def _use_service(monkeypatch, result) -> _FakeService:
    service = _FakeService(result)
    monkeypatch.setattr(smart_face, "_load_service", lambda: service)
    return service


def _single_face(result: str) -> dict:
    lines = [line for line in result.split("\n") if line]
    assert len(lines) == 1
    return json.loads(lines[0])


@pytest.mark.parametrize(
    ("width", "height", "box", "expected"),
    [
        (4000, 3000, (1000.0, 750.0, 1800.0, 1350.0), (1000.0, 750.0, 1800.0, 1350.0)),
        (3000, 4000, (300.0, 1000.0, 900.0, 2200.0), (300.0, 1000.0, 900.0, 2200.0)),
        (1024, 1024, (0.0, 0.0, 512.0, 512.0), (0.0, 0.0, 512.0, 512.0)),
        (12000, 9000, (11400.0, 8600.0, 12000.0, 9000.0), (11400.0, 8600.0, 12000.0, 9000.0)),
    ],
)
def test_coordinate_roundtrip(monkeypatch, width, height, box, expected):
    left, top, right, bottom = box
    face = _face(
        box={"left": left, "top": top, "right": right, "bottom": bottom}
    )
    service = _use_service(
        monkeypatch,
        {"width": width, "height": height, "faces": [face]},
    )

    output = smart_face.detect_image_bytes(b"image")

    assert service.calls == [(b"image", True)]
    parsed = _single_face(output)
    assert set(parsed) == {"x", "y", "width", "height", "score", "angle", "vector"}
    for key in ("x", "y", "width", "height"):
        assert 0.0 <= parsed[key] <= 1.0
    assert parsed["x"] + parsed["width"] <= 1.0 + 1e-12
    assert parsed["y"] + parsed["height"] <= 1.0 + 1e-12

    # Round trip back to the original pixel box used to generate the crop.
    restored = (
        parsed["x"] * width,
        parsed["y"] * height,
        (parsed["x"] + parsed["width"]) * width,
        (parsed["y"] + parsed["height"]) * height,
    )
    for actual, wanted in zip(restored, expected):
        assert actual == pytest.approx(wanted, abs=1e-6)

    assert parsed["score"] == pytest.approx(0.95)
    assert parsed["angle"] == 0.0
    assert len(parsed["vector"]) == 512
    assert math.sqrt(sum(v * v for v in parsed["vector"])) == pytest.approx(1.0)


def test_box_is_clipped_to_image_bounds_and_attr_box_supported(monkeypatch):
    _use_service(
        monkeypatch,
        {
            "width": 1000,
            "height": 800,
            "faces": [
                _face(box=_AttrBox(-100.0, -50.0, 500.0, 400.0)),
                _face(box={"left": 1200.0, "top": 100.0, "right": 1400.0, "bottom": 300.0}),
            ],
        },
    )

    output = smart_face.detect_image_bytes(b"image")

    parsed = _single_face(output)
    assert (parsed["x"], parsed["y"], parsed["width"], parsed["height"]) == pytest.approx(
        (0.0, 0.0, 0.5, 0.5)
    )


def test_face_free_image_returns_empty_output(monkeypatch):
    _use_service(monkeypatch, {"width": 800, "height": 600, "faces": []})

    assert smart_face.detect_image_bytes(b"image") == ""


@pytest.mark.parametrize(
    "result",
    [
        None,
        {"faces": [_face()]},
        {"width": 0, "height": 600, "faces": [_face()]},
        {"width": 800, "height": -1, "faces": [_face()]},
        {"width": float("nan"), "height": 600, "faces": [_face()]},
        {"width": 800, "height": float("inf"), "faces": [_face()]},
        {"width": "bad", "height": 600, "faces": [_face()]},
    ],
)
def test_invalid_image_dimensions_return_empty_output(monkeypatch, result):
    _use_service(monkeypatch, result)

    assert smart_face.detect_image_bytes(b"image") == ""


def test_rejects_tiny_faces_below_minimum_size(monkeypatch):
    monkeypatch.setattr(smart_face, "MIN_FACE_SIZE", 0.03)
    normal = _face()
    tiny_logo = _face(
        box={"left": 10.0, "top": 10.0, "right": 14.0, "bottom": 16.0},
        score=0.99,
    )
    _use_service(
        monkeypatch,
        {"width": 400, "height": 300, "faces": [normal, tiny_logo]},
    )

    report = smart_face.diagnose_image_bytes(b"image")

    assert report["accepted_count"] == 1
    assert report["config"]["min_face_size"] == pytest.approx(0.03)
    assert report["faces"][0]["decision"] == "accepted"
    assert report["faces"][1]["decision"] == "rejected"
    assert report["faces"][1]["reason"] == "face_too_small"


def test_filters_backend_score_and_malformed_candidates(monkeypatch):
    valid = _face(score=smart_face.MIN_SCORE)
    faces = [
        valid,
        _face(backend="mtcnn"),
        _face(backend="opencv"),
        _face(backend=""),
        _face(score=smart_face.MIN_SCORE - 0.001),
        _face(score=float("nan")),
        _face(score="not-a-number"),
        _face(score=None),
        _face(box={"left": 0, "top": 0, "right": 0, "bottom": 10}),
        _face(box={"left": 10, "top": 10, "right": 5, "bottom": 20}),
        _face(box={"left": float("nan"), "top": 0, "right": 10, "bottom": 10}),
        _face(box={"left": 0, "top": 0}),
        _face(box="not-a-box"),
        _face(embedding=[]),
        _face(embedding=[0.0] * 512),
        _face(embedding=[float("nan")] + [0.0] * 511),
        _face(embedding=["not", "numbers"]),
        "not-a-dict",
    ]
    _use_service(monkeypatch, {"width": 800, "height": 600, "faces": faces})

    parsed = _single_face(smart_face.detect_image_bytes(b"image"))

    assert parsed["score"] == pytest.approx(smart_face.MIN_SCORE)
    assert parsed["x"] == pytest.approx(10.0 / 800.0)
    assert parsed["y"] == pytest.approx(20.0 / 600.0)
    assert parsed["width"] == pytest.approx(100.0 / 800.0)
    assert parsed["height"] == pytest.approx(100.0 / 600.0)


def test_rejects_faces_with_all_landmarks_outside_the_image(monkeypatch):
    outside_left = _face(landmarks=[(-60.0, 671.0), (-31.0, 675.0), (-59.0, 741.0), (-28.0, 784.0), (-9.0, 786.0)])
    outside_right = _face(landmarks=[(801.0, 10.0), (900.0, 10.0), (820.0, 20.0), (850.0, 30.0), (860.0, 40.0)])
    border_visible = _face(landmarks=[(0.0, 0.0), (-20.0, 10.0), (-10.0, 10.0), (-5.0, 20.0), (-2.0, 21.0)])
    visible = _face(landmarks=[(30.0, 45.0), (60.0, 45.0), (45.0, 65.0), (35.0, 85.0), (60.0, 85.0)])
    invalid_points = _face(landmarks=[("bad", 1.0), (None, 2.0)])
    empty_landmarks = _face(landmarks=[])
    _use_service(
        monkeypatch,
        {
            "width": 800,
            "height": 600,
            "faces": [outside_left, outside_right, border_visible, visible, invalid_points, empty_landmarks],
        },
    )

    lines = [json.loads(line) for line in smart_face.detect_image_bytes(b"image").split("\n") if line]

    # All-outside candidates are rejected; a landmark on the image border,
    # malformed/empty landmark lists and candidates with a visible landmark
    # stay compatible.
    assert len(lines) == 4


def test_diagnose_image_bytes_reports_decisions_without_vectors(monkeypatch):
    valid = _face(
        score=0.95,
        landmarks=[(20.0, 30.0), (80.0, 30.0), (50.0, 60.0), (35.0, 90.0), (65.0, 90.0)],
    )
    valid["quality_score"] = 0.9
    valid["quality_flags"] = ["blurry"]
    bad_geometry = _face(
        landmarks=[(30.0, 90.0), (60.0, 90.0), (45.0, 65.0), (30.0, 40.0), (60.0, 40.0)]
    )
    faces = [
        valid,
        _face(backend="mtcnn"),
        _face(score=smart_face.MIN_SCORE - 0.01),
        _face(landmarks=[(-60.0, 671.0), (-31.0, 675.0), (-59.0, 741.0)]),
        _face(box={"left": 0, "top": 0, "right": 0, "bottom": 10}),
        bad_geometry,
        _face(embedding=[]),
        "not-a-dict",
    ]
    service = _use_service(monkeypatch, {"width": 800, "height": 600, "faces": faces})

    report = smart_face.diagnose_image_bytes(b"image")

    assert service.calls == [(b"image", True)]
    assert report["image"] == {"width": 800.0, "height": 600.0}
    assert report["accepted_count"] == 1
    assert report["config"]["min_confidence"] == smart_face.MIN_SCORE
    assert smart_face.MIN_SCORE >= 0.65
    assert report["config"]["detector_backend"] == "scrfd"
    assert report["config"]["decode_size"] == smart_face.DECODE_SIZE
    reasons = [face["reason"] for face in report["faces"]]
    assert reasons == [
        "accepted",
        "unsupported_detector_backend",
        "invalid_or_low_confidence",
        "all_landmarks_outside_image",
        "degenerate_box_after_clipping",
        "implausible_face_geometry",
        "invalid_embedding",
        "malformed_face_entry",
    ]
    accepted = report["faces"][0]
    assert accepted["decision"] == "accepted"
    assert accepted["landmarks_inside_image"] == 5
    assert accepted["landmarks_total"] == 5
    assert accepted["quality_score"] == 0.9
    assert accepted["quality_flags"] == ["blurry"]
    assert accepted["final_box_normalized"]["x"] == pytest.approx(0.0125)
    assert accepted["final_box_normalized"]["y"] == pytest.approx(0.03333333333333333)
    assert accepted["final_box_normalized"]["width"] == pytest.approx(0.125)
    assert accepted["final_box_normalized"]["height"] == pytest.approx(0.16666666666666666)
    assert accepted["embedding_valid"] is True
    assert "vector" not in json.dumps(report)

    _use_service(monkeypatch, None)
    assert smart_face.diagnose_image_bytes(b"image") == {"error": "invalid_detection_result"}


def test_min_score_env_override_and_validation(monkeypatch):
    monkeypatch.delenv("SMARTFACE_MIN_CONFIDENCE", raising=False)
    assert smart_face._min_score_from_env() == pytest.approx(smart_face.PACKAGE_MIN_CONFIDENCE)

    monkeypatch.setenv("SMARTFACE_MIN_CONFIDENCE", "0.72")
    assert smart_face._min_score_from_env() == pytest.approx(0.72)

    for invalid in ("not-a-number", "0.49", "0.96", "nan", "inf"):
        monkeypatch.setenv("SMARTFACE_MIN_CONFIDENCE", invalid)
        assert smart_face._min_score_from_env() == pytest.approx(smart_face.PACKAGE_MIN_CONFIDENCE)


def test_normalise_vector_rejects_invalid_values():
    assert smart_face._normalise_vector([]) is None
    assert smart_face._normalise_vector([0.0, 0.0]) is None
    assert smart_face._normalise_vector([float("nan"), 1.0]) is None
    assert smart_face._normalise_vector([float("inf"), 1.0]) is None
    assert smart_face._normalise_vector(["bad"]) is None
    assert smart_face._normalise_vector(None) is None

    normalised = smart_face._normalise_vector([3.0, 4.0])
    assert normalised == pytest.approx([0.6, 0.8])


def test_infer_isolates_failures_and_keeps_order(monkeypatch):
    def fake_detect(data: bytes) -> str:
        if data == b"ok":
            return '{"x":0.1}'
        raise RuntimeError("broken image")

    monkeypatch.setattr(smart_face, "detect_image_bytes", fake_detect)

    assert smart_face._infer([b"ok", b"broken", None]) == ['{"x":0.1}', "", ""]


def test_load_missing_file_returns_none(tmp_path):
    assert smart_face._load(str(tmp_path / "missing.jpg")) is None


def test_decode_image_bytes_downscales_to_limit():
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (200, 100), (255, 0, 0)).save(buffer, format="PNG")

    decoded = smart_face._decode_image_bytes(buffer.getvalue(), max_side=64)

    assert decoded is not None
    assert max(decoded.shape[:2]) == 64
    assert decoded.shape[2] == 3
    assert decoded[..., 0].mean() > 200


def test_decode_image_bytes_applies_exif_orientation():
    import io

    from PIL import Image

    image = Image.new("RGB", (80, 40), "white")
    exif = Image.Exif()
    exif[274] = 6
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)

    decoded = smart_face._decode_image_bytes(buffer.getvalue(), max_side=0)

    assert decoded is not None
    # Orientation 6 rotates the 80x40 stored image to 40x80.
    assert decoded.shape == (80, 40, 3)


def test_decode_image_bytes_rejects_oversized_and_invalid(monkeypatch):
    monkeypatch.setattr(smart_face, "MAX_IMAGE_BYTES", 3)
    assert smart_face._decode_image_bytes(b"1234") is None
    monkeypatch.setattr(smart_face, "MAX_IMAGE_BYTES", 100 * 1024 * 1024)
    assert smart_face._decode_image_bytes(b"not an image") is None


def test_load_decodes_image_file_with_cap(tmp_path, monkeypatch):
    import numpy as np
    from PIL import Image

    path = tmp_path / "photo.png"
    Image.new("RGB", (120, 80), (0, 0, 255)).save(path)
    monkeypatch.setattr(smart_face, "DECODE_SIZE", 60)

    decoded = smart_face._load(str(path))

    assert isinstance(decoded, np.ndarray)
    assert decoded.shape == (40, 60, 3)


def test_detect_image_array_uses_decoded_array(monkeypatch):
    import numpy as np

    service = _use_service(monkeypatch, {"width": 10, "height": 10, "faces": []})
    image = np.zeros((10, 10, 3), dtype=np.uint8)

    assert smart_face.detect_image_array(image) == ""
    assert len(service.calls) == 1
    assert service.calls[0][0] is image
    assert service.calls[0][1] is True


def test_infer_array_isolates_failures_and_keeps_order(monkeypatch):
    import numpy as np

    def fake_detect(image) -> str:
        if isinstance(image, np.ndarray) and image.shape == (2, 2, 3):
            return '{"x":0.2}'
        raise RuntimeError("broken image")

    monkeypatch.setattr(smart_face, "detect_image_array", fake_detect)

    ok = np.zeros((2, 2, 3), dtype=np.uint8)
    broken = np.zeros((3, 3, 3), dtype=np.uint8)
    assert smart_face._infer([ok, broken, None]) == ['{"x":0.2}', "", ""]
