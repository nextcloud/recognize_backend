# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""LFW dataset loaders matching the SchBenedikt/face v1.2.0 protocols.

Two loaders are provided:

``load_lfw_people``
    Reproduces the retrieval/all-pairs sample from
    ``scripts/evaluate_face_search.py --lfw-people --max-images N --seed S``
    (same sklearn identity inclusion and seeded balanced selection).  Two
    input representations are supported:

    * ``image_variant="crop"`` exports the exact sklearn 125x94 center crops
      as quality-95 JPEG files, matching the historical SchBenedikt/face
      v1.2.0 evaluation input construction.
    * ``image_variant="full_frame"`` uses the corresponding original 250x250
      LFW frames (mapped through the same sklearn shuffle order).  This keeps
      the exact production decoder/detector pipeline unchanged: SCRFD with
      the production ``det_size=640`` cutoff does not detect faces that fill
      a tightly cropped 125x94 frame edge-to-edge, so the crop variant is a
      detector diagnostic rather than a usable embedding set for
      ``recognize_backend``.

``load_lfw_pairs``
    Reproduces the additional full-frame LFW test-pair diagnostic from
    ``scripts/evaluate_lfw_pairs.py`` (``fetch_lfw_pairs`` test subset, full
    250x250 frames, seeded pairs-per-class sample).  Images are written
    losslessly as PNG files so the pixels handed to the production pipeline
    are exactly those returned by sklearn.
"""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from .base import DatasetBundle, ImageItem, PairItem
from .labeled import select_balanced_subset

DEFAULT_LFW_DATA_HOME = Path.home() / ".cache" / "face-search" / "lfw"


def _resolve_lfw_paths(data_home: str | Path | None) -> tuple[Path, Path]:
    cache_path = Path(data_home).expanduser() if data_home is not None else DEFAULT_LFW_DATA_HOME
    lfw_home = cache_path / "lfw_home"
    return cache_path, lfw_home


def load_lfw_people(
    *,
    data_home: str | Path | None = None,
    max_images: int = 300,
    seed: int = 2026,
    min_faces_per_person: int = 20,
    download_if_missing: bool = True,
    image_variant: str = "crop",
) -> DatasetBundle:
    """Reproducibly sample LFW identities and export JPEG crops or full frames."""
    if min_faces_per_person < 1:
        raise ValueError("min_faces_per_person must be at least 1")
    if image_variant not in ("crop", "full_frame"):
        raise ValueError("image_variant must be 'crop' or 'full_frame'")
    try:
        from sklearn.datasets import fetch_lfw_people
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Install scikit-learn to load LFW people: pip install scikit-learn"
        ) from exc
    from PIL import Image

    cache_path, lfw_home = _resolve_lfw_paths(data_home)
    data = fetch_lfw_people(
        data_home=str(cache_path),
        funneled=True,
        resize=1.0,
        color=True,
        min_faces_per_person=min_faces_per_person,
        download_if_missing=download_if_missing,
    )
    by_identity = {
        str(name): np.flatnonzero(data.target == index).tolist()
        for index, name in enumerate(data.target_names)
    }
    selected = select_balanced_subset(by_identity, max_images, seed)

    # Map sklearn dataset indices back to the original source files for error
    # provenance, exactly as the reference evaluator does.
    source_path_for_index: dict[int, str] = {}
    source_root = lfw_home / "lfw_funneled"
    if source_root.is_dir():
        source_files: list[Path] = []
        for person_directory in sorted(path for path in source_root.iterdir() if path.is_dir()):
            person_files = sorted(path for path in person_directory.iterdir() if path.is_file())
            if len(person_files) >= min_faces_per_person:
                source_files.extend(person_files)
        if len(source_files) == len(data.images):
            source_order = np.arange(len(source_files))
            np.random.RandomState(42).shuffle(source_order)
            source_path_for_index = {
                index: str(source_files[int(source_position)].resolve())
                for index, source_position in enumerate(source_order)
            }

    if image_variant == "full_frame" and len(source_path_for_index) != len(data.images):
        raise RuntimeError(
            "Could not map sampled LFW images to the original lfw_funneled files "
            f"under {source_root}"
        )

    temp_dir = tempfile.TemporaryDirectory(prefix="recognize-lfw-retrieval-")
    root = Path(temp_dir.name)
    items: list[ImageItem] = []
    # Reference evaluator writes files into identity directories and then
    # evaluates identity directories in sorted order.
    for identity in sorted(selected):
        indices = selected[identity]
        identity_dir = root / identity
        identity_dir.mkdir(parents=True, exist_ok=True)
        for image_index, dataset_index in enumerate(indices):
            source_path = source_path_for_index.get(int(dataset_index))
            if image_variant == "crop":
                image = np.asarray(data.images[int(dataset_index)])
                if image.size and np.issubdtype(image.dtype, np.floating) and np.nanmax(image) <= 1.0:
                    image = image * 255.0
                image = np.clip(image, 0, 255).astype(np.uint8)
                temporary_image = identity_dir / f"{image_index:04d}.jpg"
                Image.fromarray(image).save(temporary_image, quality=95)
                item_path = str(temporary_image.resolve())
                item_metadata = {
                    "identity": identity,
                    "dataset_index": int(dataset_index),
                    "export_index": int(image_index),
                    "source_path": source_path,
                    "image_variant": "crop",
                    "crop": "LFW default center crop (y=70:195, x=78:172)",
                    "jpeg_quality": 95,
                }
            else:
                if source_path is None or not Path(source_path).is_file():
                    raise FileNotFoundError(
                        f"Original LFW frame not found for dataset index {dataset_index}: {source_path}"
                    )
                item_path = str(Path(source_path).resolve())
                item_metadata = {
                    "identity": identity,
                    "dataset_index": int(dataset_index),
                    "export_index": int(image_index),
                    "source_path": source_path,
                    "image_variant": "full_frame",
                    "frame": "original 250x250 LFW funneled frame",
                }
            source_name = Path(source_path).name if source_path else f"{image_index:04d}.jpg"
            item_id = f"{identity}/{source_name}"
            # Guarantee unique ids if source mapping failed or duplicate names exist.
            if any(existing.id == item_id for existing in items):
                item_id = f"{identity}/{image_index:04d}.jpg"
            items.append(
                ImageItem(
                    id=item_id,
                    label=identity,
                    path=item_path,
                    source_path=source_path,
                    metadata=item_metadata,
                )
            )
    metadata: dict[str, Any] = {
        "dataset": "LFW people retrieval sample",
        "data_home": str(cache_path.resolve()),
        "seed": int(seed),
        "min_faces_per_person": int(min_faces_per_person),
        "requested_max_images": int(max_images),
        "sampled_images": len(items),
        "sampled_identities": len(selected),
        "image_variant": image_variant,
        "available_people_in_filter": int(len(data.images)),
        "available_identities_in_filter": int(len(data.target_names)),
    }
    if image_variant == "crop":
        metadata["evaluation_crop"] = "LFW default center crop (y=70:195, x=78:172)"
        metadata["jpeg_roundtrip_quality"] = 95
        description = "LFW people retrieval sample (sklearn center crop, quality-95 JPEG export)"
    else:
        metadata["evaluation_crop"] = "full frame (original 250x250 LFW funneled image)"
        description = "LFW people retrieval sample (original 250x250 full frames)"
    return DatasetBundle(
        name="lfw-people",
        description=description,
        items=items,
        pairs=None,
        metadata=metadata,
        _temp_dir=temp_dir,
    )


def _parse_lfw_pairs_metadata(
    lfw_home: Path, data_folder_path: Path
) -> tuple[list[bool], list[tuple[Path, Path]]]:
    index_file = lfw_home / "pairsDevTest.txt"
    if not index_file.is_file():
        raise FileNotFoundError(
            f"LFW pairs metadata not found: {index_file}. Run "
            "`python -c \"from sklearn.datasets import fetch_lfw_pairs; "
            "fetch_lfw_pairs(subset='test', data_home='<data-home>', funneled=True, color=True, resize=1.0)\"` "
            "once to populate the external LFW cache."
        )
    lines = index_file.read_text(encoding="utf-8").splitlines()
    targets: list[bool] = []
    pairs: list[tuple[Path, Path]] = []
    for line in lines:
        components = line.strip().split("\t")
        if len(components) <= 2:
            continue
        if len(components) == 3:
            name, first, second = components
            folder = data_folder_path / name
            filenames = sorted(path.name for path in folder.iterdir())
            pairs.append(
                (
                    folder / filenames[int(first) - 1],
                    folder / filenames[int(second) - 1],
                )
            )
            targets.append(True)
        elif len(components) == 4:
            name_a, first, name_b, second = components
            folder_a = data_folder_path / name_a
            folder_b = data_folder_path / name_b
            files_a = sorted(path.name for path in folder_a.iterdir())
            files_b = sorted(path.name for path in folder_b.iterdir())
            pairs.append(
                (
                    folder_a / files_a[int(first) - 1],
                    folder_b / files_b[int(second) - 1],
                )
            )
            targets.append(False)
    return targets, pairs


def _ensure_lfw_metadata(data_home: str | Path | None, download_if_missing: bool) -> Path:
    cache_path, lfw_home = _resolve_lfw_paths(data_home)
    if not (lfw_home / "pairsDevTest.txt").is_file() or not (lfw_home / "lfw_funneled").exists():
        if not download_if_missing:
            raise FileNotFoundError(f"LFW cache is incomplete under {lfw_home}")
        try:
            from sklearn.datasets import _lfw

            _lfw._check_fetch_lfw(
                data_home=str(cache_path),
                funneled=True,
                download_if_missing=True,
            )
        except Exception as exc:  # pragma: no cover - network dependent
            raise RuntimeError(
                f"Could not prepare LFW cache under {cache_path}: {exc}"
            ) from exc
    return lfw_home


def load_lfw_pairs(
    *,
    data_home: str | Path | None = None,
    pairs_per_class: int = 200,
    seed: int = 42,
    download_if_missing: bool = True,
) -> DatasetBundle:
    """Load the seeded full-frame LFW test-pair diagnostic."""
    if pairs_per_class < 1:
        raise ValueError("pairs_per_class must be at least 1")
    from PIL import Image

    lfw_home = _ensure_lfw_metadata(data_home, download_if_missing)
    data_folder_path = lfw_home / "lfw_funneled"
    targets, all_pairs = _parse_lfw_pairs_metadata(lfw_home, data_folder_path)
    target_array = np.asarray(targets, dtype=np.int8)
    rng = np.random.default_rng(seed)
    selected_indices: list[int] = []
    for label in (0, 1):
        indices = np.flatnonzero(target_array == label)
        count = min(pairs_per_class, len(indices))
        selected_indices.extend(rng.choice(indices, size=count, replace=False).tolist())
    rng.shuffle(selected_indices)

    temp_dir = tempfile.TemporaryDirectory(prefix="recognize-lfw-pairs-")
    root = Path(temp_dir.name)
    items_by_hash: dict[str, ImageItem] = {}
    items: list[ImageItem] = []
    pair_records: list[PairItem] = []
    for pair_index in selected_indices:
        left_path, right_path = all_pairs[int(pair_index)]
        image_ids: list[str] = []
        for source_path in (left_path, right_path):
            with Image.open(source_path) as pil:
                pil = pil.convert("RGB")
                # Full original 250x250 frame (matching slice(0, 250) in the
                # reference diagnostic); pad/crop defensively if non-standard.
                if pil.size != (250, 250):
                    canvas = Image.new("RGB", (250, 250))
                    canvas.paste(pil, (0, 0))
                    pil = canvas
                pixels = np.asarray(pil, dtype=np.uint8)
            digest = hashlib.sha1(pixels.tobytes()).hexdigest()
            if digest not in items_by_hash:
                png_path = root / f"{digest}.png"
                Image.fromarray(pixels).save(png_path)
                item = ImageItem(
                    id=digest,
                    label="unlabeled",
                    path=str(png_path.resolve()),
                    source_path=str(source_path.resolve()),
                    metadata={
                        "source_path": str(source_path.resolve()),
                        "pixel_sha1": digest,
                        "frame": "full 250x250 LFW frame",
                    },
                )
                items_by_hash[digest] = item
                items.append(item)
            image_ids.append(digest)
        pair_records.append(
            PairItem(
                left=image_ids[0],
                right=image_ids[1],
                label=bool(target_array[int(pair_index)] == 1),
                group="lfw-pairs-test",
                metadata={"pair_file_index": int(pair_index)},
            )
        )
    metadata: dict[str, Any] = {
        "dataset": "LFW test pairs sample",
        "data_home": str((Path(data_home).expanduser() if data_home else DEFAULT_LFW_DATA_HOME).resolve()),
        "seed": int(seed),
        "requested_pairs_per_class": int(pairs_per_class),
        "sampled_pairs": len(pair_records),
        "unique_images": len(items),
        "same_pairs": sum(1 for pair in pair_records if pair.label),
        "different_pairs": sum(1 for pair in pair_records if not pair.label),
        "pair_metadata_file": "pairsDevTest.txt",
        "frame": "full 250x250 LFW frame",
    }
    return DatasetBundle(
        name="lfw-pairs",
        description="LFW test pairs sample (full-frame diagnostic)",
        items=items,
        pairs=pair_records,
        protocol_files=[str((lfw_home / "pairsDevTest.txt").resolve())],
        metadata=metadata,
        _temp_dir=temp_dir,
    )
