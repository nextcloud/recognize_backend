# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Labeled image-directory dataset loader and deterministic balanced sampling."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from .base import DatasetBundle, ImageItem

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def labeled_images(root: str | Path) -> dict[str, list[Path]]:
    """Return image paths grouped by immediate identity directory (sorted)."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise ValueError(f"Dataset directory does not exist: {root_path}")
    identities: dict[str, list[Path]] = {}
    for directory in sorted(path for path in root_path.iterdir() if path.is_dir()):
        images = sorted(
            path
            for path in directory.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            identities[directory.name] = images
    if not identities:
        raise ValueError("Expected image files in subdirectories named by identity")
    return identities


def select_balanced_subset(
    identities: Mapping[str, Sequence[Any]],
    limit: int,
    seed: int,
) -> dict[str, list[Any]]:
    """Reproducibly cap a dataset while taking round-robin turns per identity.

    This matches the selection algorithm of SchBenedikt/face v1.2.0
    ``_select_images``: ``np.random.default_rng(seed)`` permutes each
    identity's items, shuffles the identity order, then repeatedly draws one
    item per identity until ``limit`` items are selected.
    """
    if limit <= 0 or sum(len(values) for values in identities.values()) <= limit:
        return {identity: list(values) for identity, values in identities.items()}
    rng = np.random.default_rng(seed)
    shuffled = {
        identity: list(rng.permutation(list(values))) for identity, values in identities.items()
    }
    identity_order = list(shuffled)
    rng.shuffle(identity_order)
    selected: dict[str, list[Any]] = defaultdict(list)
    while sum(len(values) for values in selected.values()) < limit:
        added = False
        for identity in identity_order:
            paths = shuffled[identity]
            if paths and sum(len(values) for values in selected.values()) < limit:
                selected[identity].append(paths.pop())
                added = True
        if not added:
            break
    return dict(selected)


def load_labeled_directory(
    root: str | Path,
    *,
    max_images: int = 2000,
    seed: int = 42,
) -> DatasetBundle:
    """Load an identity-labeled directory for retrieval and all-pairs evaluation."""
    root_path = Path(root)
    identities = labeled_images(root_path)
    selected = select_balanced_subset(identities, max_images, seed)
    items: list[ImageItem] = []
    # Sort by identity and filename for a deterministic evaluation order.
    for identity in sorted(selected):
        for path in sorted(selected[identity], key=lambda value: str(value)):
            try:
                relative = path.resolve().relative_to(root_path.resolve())
                item_id = relative.as_posix()
            except ValueError:
                item_id = str(path)
            items.append(
                ImageItem(
                    id=item_id,
                    label=identity,
                    path=str(path),
                    source_path=str(path.resolve()),
                    metadata={"identity": identity, "relative_path": item_id},
                )
            )
    metadata: dict[str, Any] = {
        "dataset": "labeled directory",
        "root": str(root_path.resolve()),
        "seed": int(seed),
        "max_images": int(max_images),
        "identities_available": len(identities),
        "images_available": sum(len(values) for values in identities.values()),
        "selected_images": len(items),
        "selected_identities": len(selected),
    }
    return DatasetBundle(
        name="labeled-dir",
        description="Images in one subdirectory per identity",
        items=items,
        pairs=None,
        metadata=metadata,
    )
