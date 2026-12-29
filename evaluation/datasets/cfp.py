# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CFP (Celebrities in Frontal-Profile) protocol loader.

Supports the official ten-fold FP (frontal-profile) and FF (frontal-frontal)
verification splits.  Pair sampling matches SchBenedikt/face v1.2.0
``scripts/evaluate_cfp_pairs.py``: 50 same and 50 different pairs are sampled
from each fold using ``random.Random(seed + fold * 1009 + int(is_same))``;
pass ``pairs_per_class=0`` to evaluate all 350 pairs per class and fold.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from .base import DatasetBundle, ImageItem, PairItem


def _image_map(dataset_root: Path, list_name: str) -> dict[int, Path]:
    protocol_root = dataset_root / "Protocol"
    list_path = protocol_root / list_name
    if not list_path.is_file():
        raise FileNotFoundError(f"CFP protocol list not found: {list_path}")
    result: dict[int, Path] = {}
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        index, relative_path = line.split(maxsplit=1)
        result[int(index)] = (protocol_root / relative_path).resolve()
    return result


def _subject_from_path(path: Path, dataset_root: Path) -> str:
    try:
        relative = path.resolve().relative_to(dataset_root.resolve())
        parts = relative.parts
        if "Images" in parts:
            index = parts.index("Images")
            if index + 1 < len(parts):
                return parts[index + 1]
    except (ValueError, OSError):
        pass
    return "unknown"


def load_cfp(
    root: str | Path,
    *,
    protocol: str = "FP",
    pairs_per_class: int = 50,
    seed: int = 20261123,
) -> DatasetBundle:
    """Load a reproducible CFP-FP or CFP-FF pair sample."""
    protocol = protocol.upper()
    if protocol not in ("FP", "FF"):
        raise ValueError("protocol must be 'FP' or 'FF'")
    if pairs_per_class < 0:
        raise ValueError("pairs_per_class must be zero or greater")
    dataset_root = Path(root)
    if not dataset_root.is_dir():
        raise ValueError(f"CFP dataset directory does not exist: {dataset_root}")
    protocol_root = dataset_root / "Protocol"
    frontal = _image_map(dataset_root, "Pair_list_F.txt")
    profile = _image_map(dataset_root, "Pair_list_P.txt")

    selected_pairs: list[tuple[Path, Path, bool, int]] = []
    protocol_files: list[str] = [
        str((protocol_root / "Pair_list_F.txt").resolve()),
        str((protocol_root / "Pair_list_P.txt").resolve()),
    ]
    for fold in range(1, 11):
        for is_same, file_name in ((True, "same.txt"), (False, "diff.txt")):
            pair_file = protocol_root / "Split" / protocol / f"{fold:02d}" / file_name
            if not pair_file.is_file():
                raise FileNotFoundError(f"CFP split file not found: {pair_file}")
            protocol_files.append(str(pair_file.resolve()))
            lines = pair_file.read_text(encoding="utf-8").splitlines()
            if pairs_per_class > 0 and len(lines) > pairs_per_class:
                rng = random.Random(seed + fold * 1009 + int(is_same))
                lines = rng.sample(lines, pairs_per_class)
            for line in lines:
                if not line.strip():
                    continue
                first_id, second_id = map(int, line.split(","))
                if protocol == "FP":
                    left = frontal[first_id]
                    right = profile[second_id]
                else:
                    left = frontal[first_id]
                    right = frontal[second_id]
                selected_pairs.append((left, right, is_same, fold))

    # Reference evaluator collects unique images in first-encounter order.
    unique_paths: list[Path] = []
    seen: set[Path] = set()
    for left, right, _, _ in selected_pairs:
        for path in (left, right):
            if path not in seen:
                seen.add(path)
                unique_paths.append(path)
    path_to_id: dict[Path, str] = {}
    items: list[ImageItem] = []
    resolved_root = dataset_root.resolve()
    for path in unique_paths:
        try:
            item_id = path.relative_to(resolved_root).as_posix()
        except ValueError:
            item_id = str(path)
        path_to_id[path] = item_id
        metadata: dict[str, Any] = {
            "subject": _subject_from_path(path, dataset_root),
            "relative_path": item_id,
        }
        if "profile" in path.parts:
            metadata["view"] = "profile"
        elif "frontal" in path.parts:
            metadata["view"] = "frontal"
        items.append(
            ImageItem(
                id=item_id,
                label=_subject_from_path(path, dataset_root),
                path=str(path),
                source_path=str(path),
                metadata=metadata,
            )
        )

    pairs: list[PairItem] = []
    for left, right, is_same, fold in selected_pairs:
        pairs.append(
            PairItem(
                left=path_to_id[left],
                right=path_to_id[right],
                label=is_same,
                group=f"fold_{fold:02d}",
                metadata={"fold": int(fold), "protocol": protocol, "same": bool(is_same)},
            )
        )

    metadata = {
        "dataset": f"CFP {'frontal-profile (FP)' if protocol == 'FP' else 'frontal-frontal (FF)'} verification protocol",
        "root": str(resolved_root),
        "protocol": protocol,
        "seed": int(seed),
        "pairs_per_class_per_fold": int(pairs_per_class) if pairs_per_class else "all",
        "requested_pairs": len(pairs),
        "unique_images": len(items),
        "folds": 10,
    }
    return DatasetBundle(
        name=f"cfp-{protocol.lower()}",
        description=(
            "CFP frontal-profile verification protocol"
            if protocol == "FP"
            else "CFP frontal-frontal verification protocol"
        ),
        items=items,
        pairs=pairs,
        protocol_files=protocol_files,
        metadata=metadata,
    )
