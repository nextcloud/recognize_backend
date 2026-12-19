# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""WIDER FACE dataset discovery helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class WiderDatasetLayout:
    root: Path
    images_root: Path
    annotations_path: Path
    ground_truth_dir: Path | None

    def summary(self) -> dict[str, Any]:
        images = sorted(
            path
            for path in self.images_root.rglob("*")
            if path.is_file() and path.suffix.lower() == ".jpg"
        ) if self.images_root.is_dir() else []
        return {
            "root": str(self.root.resolve()),
            "images_root": str(self.images_root.resolve()),
            "annotation_file": str(self.annotations_path.resolve()),
            "ground_truth_dir": str(self.ground_truth_dir.resolve())
            if self.ground_truth_dir is not None
            else None,
            "images_found": len(images),
            "official_subset_mats_available": self.ground_truth_dir is not None,
        }


def _find_first(candidates: list[Path], predicate) -> Path | None:
    for candidate in candidates:
        if predicate(candidate):
            return candidate
    return None


def discover_wider_layout(
    wider_root: str | Path,
    *,
    annotations_path: str | Path | None = None,
    ground_truth_dir: str | Path | None = None,
) -> WiderDatasetLayout:
    """Locate WIDER FACE val images, annotations and optional official mats.

    Accepts both the raw archive layout (``WIDER_val/images`` +
    ``wider_face_split/wider_face_val_bbx_gt.txt``) and common unpacked
    layouts (``val/WIDER_val/images``).  Raises a descriptive error when
    files are missing.
    """
    root = Path(wider_root)
    if not root.is_dir():
        raise ValueError(f"WIDER FACE directory does not exist: {root}")
    image_candidates = [
        root / "WIDER_val" / "images",
        root / "val" / "WIDER_val" / "images",
        root / "images",
        root / "WIDER_val",
    ]
    images_root = _find_first(image_candidates, lambda path: path.is_dir())
    if images_root is None:
        # Search shallowly for a directory named images containing event dirs.
        found = sorted(path for path in root.rglob("images") if path.is_dir())
        if found:
            images_root = found[0]
    if images_root is None:
        raise FileNotFoundError(f"Could not find WIDER_val/images under {root}")

    if annotations_path is not None:
        annotations = Path(annotations_path)
    else:
        annotation_candidates = [
            root / "wider_face_split" / "wider_face_val_bbx_gt.txt",
            root / "annotations" / "wider_face_split" / "wider_face_val_bbx_gt.txt",
            root / "wider_face_val_bbx_gt.txt",
        ]
        found_annotations = _find_first(annotation_candidates, lambda path: path.is_file())
        if found_annotations is None:
            found_annotations = _find_first(
                sorted(root.rglob("wider_face_val_bbx_gt.txt")), lambda path: path.is_file()
            )
        if found_annotations is None:
            raise FileNotFoundError(f"Could not find wider_face_val_bbx_gt.txt under {root}")
        annotations = found_annotations

    gt_dir: Path | None = None
    if ground_truth_dir is not None:
        candidate = Path(ground_truth_dir)
        if not (candidate / "wider_easy_val.mat").is_file():
            raise FileNotFoundError(
                f"Official WIDER ground truth mats not found in {candidate}"
            )
        gt_dir = candidate
    else:
        for candidate in (
            root / "eval_tools" / "eval_tools" / "ground_truth",
            root / "eval_tools" / "ground_truth",
            root / "ground_truth",
        ):
            if (candidate / "wider_easy_val.mat").is_file():
                gt_dir = candidate
                break
        if gt_dir is None:
            search_root = root.resolve()
            for candidate in search_root.rglob("wider_easy_val.mat"):
                if (candidate.parent / "wider_medium_val.mat").is_file() and (
                    candidate.parent / "wider_hard_val.mat"
                ).is_file():
                    gt_dir = candidate.parent
                    break
    return WiderDatasetLayout(
        root=root,
        images_root=images_root,
        annotations_path=annotations,
        ground_truth_dir=gt_dir,
    )
