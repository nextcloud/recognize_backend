# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
from __future__ import annotations

import subprocess
import sys

import pytest


SCRIPTS = [
    "scripts/evaluate_face_recognition.py",
    "scripts/evaluate_face_detection.py",
    "scripts/evaluate_face_clustering.py",
    "scripts/benchmark_face_recognition.py",
]


@pytest.mark.parametrize("script", SCRIPTS)
def test_cli_help_exits_zero(repo_root, script):
    completed = subprocess.run(
        [sys.executable, str(repo_root / script), "--help"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    assert "usage:" in completed.stdout.lower()


def test_recognition_cli_parse_defaults(repo_root):
    script_dir = repo_root / "scripts"
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_face_recognition_cli", script_dir / "evaluate_face_recognition.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    args = module.parse_args(["--protocol", "lfw-people"])
    assert module._resolved_seed(args) == 2026
    assert args.lfw_image_variant == "crop"
    assert args.image_pad_pixels == 0
    padded_args = module.parse_args(["--protocol", "cfp-fp", "--image-pad-pixels", "64"])
    assert padded_args.image_pad_pixels == 64
    cfp_args = module.parse_args(["--protocol", "cfp-fp", "--cfp-root", "/tmp/x"])
    assert module._resolved_seed(cfp_args) == 20261123
    lfw_pairs_args = module.parse_args(["--protocol", "lfw-pairs"])
    assert module._resolved_seed(lfw_pairs_args) == 42


def test_detection_cli_parse_defaults(repo_root):
    script_dir = repo_root / "scripts"
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "evaluate_face_detection_cli", script_dir / "evaluate_face_detection.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    args = module.parse_args(["--wider-root", "/tmp/wider"])
    assert args.score_threshold == 0.02
    assert args.production_threshold == 0.5
    assert args.output_dir == "evaluation/results"
