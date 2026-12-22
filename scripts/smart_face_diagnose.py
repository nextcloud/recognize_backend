#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local, read-only diagnostics for one image through the smart-face filter.

No image, landmark or embedding data is uploaded or logged automatically.
Embedding vectors are omitted from the report; only validity and dimension are
reported.  Run inside the ExApp virtual environment:

    python scripts/smart_face_diagnose.py /path/to/image.jpg
"""
from __future__ import annotations

import argparse
import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB_DIR = ROOT / "lib"
if str(LIB_DIR) not in sys.path:
    sys.path.insert(0, str(LIB_DIR))


def _load_smart_face():
    # Avoid classifiers/__init__.py, which eagerly imports torch-based
    # audio/image/video classifiers that this standalone diagnostic does not
    # need.
    if "classifiers" not in sys.modules:
        package = types.ModuleType("classifiers")
        package.__path__ = [str(LIB_DIR / "classifiers")]
        sys.modules["classifiers"] = package
    from classifiers import smart_face

    return smart_face


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Show raw smart-face candidates, filtering decisions and final "
            "normalised boxes for one local image."
        )
    )
    parser.add_argument("image", type=Path, help="Local image file to inspect")
    args = parser.parse_args(argv)

    try:
        size = args.image.stat().st_size
    except OSError as exc:
        print(f"error: cannot read {args.image}: {exc}", file=sys.stderr)
        return 2

    try:
        smart_face = _load_smart_face()
    except Exception as exc:  # noqa: BLE001 - report missing service/package
        print(f"error: cannot load smart-face-recognition: {exc}", file=sys.stderr)
        return 2

    if size > smart_face.MAX_IMAGE_BYTES:
        print(
            f"error: image exceeds the {smart_face.MAX_IMAGE_BYTES} byte limit",
            file=sys.stderr,
        )
        return 2

    try:
        report = smart_face.diagnose_image_file(args.image)
    except Exception as exc:  # noqa: BLE001 - CLI should show the failure clearly
        print(f"error: diagnostics failed: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 1 if report.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
