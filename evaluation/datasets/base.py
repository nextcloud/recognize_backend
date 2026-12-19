# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Common dataset data structures."""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ImageItem:
    """One image to evaluate.

    ``id`` is a stable dataset-local identifier used to join pairs; ``path``
    is the actual file handed to the production decoder.  ``source_path`` and
    ``metadata`` retain provenance for manifests and diagnostics.
    """

    id: str
    label: str
    path: str
    source_path: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PairItem:
    """A same/different verification pair referencing :class:`ImageItem` ids."""

    left: str
    right: str
    label: bool
    group: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetBundle:
    """Loaded dataset sample plus lifecycle helpers."""

    name: str
    description: str
    items: list[ImageItem]
    pairs: list[PairItem] | None = None
    protocol_files: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    _temp_dir: tempfile.TemporaryDirectory | None = field(default=None, repr=False)

    def close(self) -> None:
        if self._temp_dir is not None:
            try:
                self._temp_dir.cleanup()
            finally:
                self._temp_dir = None

    def __enter__(self) -> "DatasetBundle":
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
