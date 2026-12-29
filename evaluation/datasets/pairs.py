# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generic same/different pair-list loader.

Many face verification datasets (AgeDB-30, CALFW, CPLFW, ...) distribute a
plain-text protocol where each line names two image files and a same/different
label.  This adapter accepts the common whitespace-separated layouts:

* ``image_a image_b 1`` (1 = same, 0 = different)
* ``image_a image_b same`` / ``image_a image_b different``
* comma-separated variants of the above

It is labelled as a generic adapter: confirm the exact official file layout
and licensing before quoting numbers for a specific dataset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .base import DatasetBundle, ImageItem, PairItem


def _parse_label(token: str) -> bool:
    normalized = token.strip().lower()
    if normalized in {"1", "same", "true", "yes"}:
        return True
    if normalized in {"0", "different", "diff", "false", "no", "-1"}:
        return False
    raise ValueError(f"Unrecognized pair label: {token!r}")


def load_pair_list(
    root: str | Path,
    pairs_file: str | Path,
    *,
    image_root: str | Path | None = None,
    name: str = "pair-list",
    description: str = "Generic pair-list verification dataset",
) -> DatasetBundle:
    """Load pairs from a plain-text pair list."""
    dataset_root = Path(root).expanduser().resolve()
    protocol_file = Path(pairs_file)
    if not protocol_file.is_absolute():
        protocol_file = dataset_root / protocol_file
    if not protocol_file.is_file():
        raise FileNotFoundError(f"Pair list not found: {protocol_file}")
    base = Path(image_root).expanduser().resolve() if image_root is not None else dataset_root

    def resolve(token: str) -> Path:
        candidate = Path(token)
        if candidate.is_absolute():
            return candidate.resolve()
        direct = (base / candidate).resolve()
        if direct.exists():
            return direct
        relative_to_protocol = (protocol_file.parent / candidate).resolve()
        if relative_to_protocol.exists():
            return relative_to_protocol
        return direct

    items_by_path: dict[Path, ImageItem] = {}
    items: list[ImageItem] = []
    pairs: list[PairItem] = []
    for line_number, raw_line in enumerate(
        protocol_file.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.replace(",", " ").split()
        if len(tokens) < 3:
            raise ValueError(f"{protocol_file}:{line_number}: expected at least 3 columns")
        left_token, right_token = tokens[0], tokens[1]
        label = _parse_label(tokens[2])
        left_path = resolve(left_token)
        right_path = resolve(right_token)
        ids: list[str] = []
        for path in (left_path, right_path):
            if path not in items_by_path:
                try:
                    item_id = path.relative_to(dataset_root).as_posix()
                except ValueError:
                    item_id = str(path)
                item = ImageItem(
                    id=item_id,
                    label="unlabeled",
                    path=str(path),
                    source_path=str(path),
                    metadata={"relative_path": item_id},
                )
                items_by_path[path] = item
                items.append(item)
            ids.append(items_by_path[path].id)
        pairs.append(
            PairItem(
                left=ids[0],
                right=ids[1],
                label=label,
                group="pair-list",
                metadata={"line_number": line_number},
            )
        )
    if not pairs:
        raise ValueError(f"No pairs parsed from {protocol_file}")
    metadata: dict[str, Any] = {
        "dataset": name,
        "root": str(dataset_root),
        "pairs_file": str(protocol_file.resolve()),
        "pair_count": len(pairs),
        "unique_images": len(items),
        "format_note": "Generic whitespace/comma pair-list adapter; verify official layout.",
    }
    return DatasetBundle(
        name=name,
        description=description,
        items=items,
        pairs=pairs,
        protocol_files=[str(protocol_file.resolve())],
        metadata=metadata,
    )
