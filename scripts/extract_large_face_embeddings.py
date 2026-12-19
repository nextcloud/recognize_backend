#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Extract production ArcFace embeddings from a large aligned face dataset.

The helper streams selected rows from CASIA-WebFace parquet shards, keeps
identity labels anonymous (``subject_XXXX``), decodes the JPEG bytes and runs
the production InsightFace ``buffalo_l`` recognition model
(``FacePipeline.embed_crops``).  The dataset images are already 112x112 aligned
faces, so detection is intentionally skipped to isolate face embedding and
grouping quality at large scale.

Outputs a cache NPZ (vectors, anonymous labels, anonymous image ids, metadata)
and a manifest JSON.  The source parquet files and outputs stay outside git.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.pipeline import load_production_pipeline  # noqa: E402
from evaluation.reporting import atomic_write_json  # noqa: E402


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-dir", required=True)
    parser.add_argument("--manifest-out", required=True)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--max-images", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--limit", type=int, default=0, help="Smoke test aid")
    parser.add_argument("--storage-root", default=None)
    parser.add_argument("--device", choices=["cpu", "auto"], default="cpu")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    parquet_dir = Path(args.parquet_dir).expanduser()
    shards = sorted(parquet_dir.glob("train-*.parquet"))
    if not shards:
        raise SystemExit(f"No train-*.parquet files in {parquet_dir}")

    import pyarrow.parquet as pq

    shard_sizes: list[tuple[Path, int]] = []
    for shard in shards:
        metadata = pq.ParquetFile(shard).metadata
        shard_sizes.append((shard, int(metadata.num_rows)))
    total_rows = sum(size for _, size in shard_sizes)
    target = min(int(args.max_images), total_rows)
    if args.limit > 0:
        target = min(target, int(args.limit))
    rng = np.random.default_rng(int(args.seed))
    selected = np.sort(rng.choice(total_rows, size=target, replace=False))

    # map global row index to (shard index, local row index)
    offsets: list[int] = []
    running = 0
    for _, size in shard_sizes:
        offsets.append(running)
        running += size
    selection: dict[int, set[int]] = {index: set() for index in range(len(shards))}
    for global_index in selected.tolist():
        for shard_index, offset in enumerate(offsets):
            size = shard_sizes[shard_index][1]
            if offset <= global_index < offset + size:
                selection[shard_index].add(global_index - offset)
                break

    # Read all labels for identity inventory and anonymous mapping.
    label_frequency: Counter[str] = Counter()
    shard_labels: list[list[int]] = []
    for shard, _ in shard_sizes:
        pf = pq.ParquetFile(shard)
        labels: list[int] = []
        for group in range(pf.metadata.num_row_groups):
            labels.extend(pf.read_row_group(group, columns=["label"]).column("label").to_pylist())
        shard_labels.append(labels)
        label_frequency.update(str(value) for value in labels)
    label_map = {
        label: f"subject_{index + 1:04d}"
        for index, label in enumerate(sorted(label_frequency, key=lambda value: int(value)))
    }

    pipeline = load_production_pipeline(
        storage_root=args.storage_root,
        force_cpu=(args.device == "cpu"),
    )
    started = time.perf_counter()
    vectors = np.zeros((target, 512), dtype=np.float32)
    labels_out: list[str] = []
    ids_out: list[str] = []
    manifest_items: list[dict[str, Any]] = []
    processed = 0
    last_checkpoint = 0
    pending: list[tuple[str, str, int]] = []
    image_batch: list[np.ndarray] = []
    manifest_path = Path(args.manifest_out).expanduser()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    npz_path = Path(args.output_npz).expanduser()
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    partial_vectors = npz_path.with_suffix(".partial.npy")
    partial_manifest = npz_path.with_suffix(".partial.json")

    def flush(force: bool = False) -> None:
        nonlocal processed, pending, last_checkpoint
        if not pending:
            return
        vecs = pipeline.embed_crops(image_batch)
        for (item_id, anon_label, _), vector in zip(pending, vecs):
            array = np.asarray(vector, dtype=np.float32)
            norm = float(np.linalg.norm(array))
            if norm > 0:
                array = array / norm
            vectors[processed] = array
            ids_out.append(item_id)
            labels_out.append(anon_label)
            processed += 1
        pending = []
        image_batch.clear()
        if force or processed - last_checkpoint >= int(args.checkpoint_every):
            np.save(partial_vectors, vectors[:processed])
            partial_manifest.write_text(
                json.dumps(
                    {
                        "processed": processed,
                        "target": target,
                        "ids": ids_out,
                        "labels": labels_out,
                        "items": manifest_items,
                        "elapsed_seconds": round(time.perf_counter() - started, 1),
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            last_checkpoint = processed
            print(f"checkpoint {processed}/{target} elapsed={time.perf_counter() - started:.1f}s", flush=True)

    for shard_index, (shard, _) in enumerate(shard_sizes):
        if not selection[shard_index]:
            continue
        pf = pq.ParquetFile(shard)
        row_cursor = 0
        for group in range(pf.metadata.num_row_groups):
            table = pf.read_row_group(group, columns=["image", "label"])
            images = table.column("image").to_pylist()
            labels = table.column("label").to_pylist()
            for local_offset, (image_entry, raw_label) in enumerate(zip(images, labels)):
                row_index = row_cursor + local_offset
                if row_index not in selection[shard_index]:
                    continue
                payload = image_entry["bytes"] if isinstance(image_entry, dict) else image_entry
                anon_label = label_map[str(raw_label)]
                item_id = f"casia_{shard_index:02d}_{row_index:06d}"
                array = cv2.imdecode(np.frombuffer(payload, dtype=np.uint8), cv2.IMREAD_COLOR)
                if array is None:
                    raise RuntimeError(f"Cannot decode {item_id}")
                if array.shape[:2] != (112, 112):
                    array = cv2.resize(array, (112, 112), interpolation=cv2.INTER_LINEAR)
                pending.append((item_id, anon_label, row_index))
                image_batch.append(array)
                manifest_items.append(
                    {
                        "id": item_id,
                        "label": anon_label,
                        "source_shard": shard.name,
                        "source_row": row_index,
                        "sha256": hashlib.sha256(payload).hexdigest(),
                        "size": len(payload),
                    }
                )
                if len(pending) >= int(args.batch_size):
                    flush()
                if processed + len(pending) >= target:
                    break
            row_cursor += len(images)
            if processed + len(pending) >= target:
                break
        if processed + len(pending) >= target:
            break

    flush(force=True)
    if processed != target:
        raise RuntimeError(f"Expected {target} embeddings, got {processed}")
    vectors = vectors[:processed]
    elapsed = time.perf_counter() - started
    provenance: dict[str, Any] = {
        "pipeline": "production InsightFace buffalo_l ArcFace recognition model on aligned 112x112 face crops",
        "embedding_protocol": "aligned_112x112_crop_skip_detector",
        "detection_skipped_reason": (
            "All CASIA-WebFace images are already 112x112 aligned face crops; "
            "this benchmark isolates embedding quality and grouping behaviour."
        ),
        "dataset": "CASIA-WebFace parquet shards",
        "source_dir": str(parquet_dir.resolve()),
        "source_shards": [
            {"name": shard.name, "rows": size, "sha256": _sha256_file(shard)}
            for shard, size in shard_sizes
        ],
        "selected_images": int(processed),
        "source_total_rows": int(total_rows),
        "selection": f"deterministic uniform random sample without replacement, seed={args.seed}",
        "identity_labels": "anonymized subject_XXXX (names/numbers removed)",
        "identities": len(set(labels_out)),
        "max_images_per_identity": max(Counter(labels_out).values()),
        "min_images_per_identity": min(Counter(labels_out).values()),
        "seed": int(args.seed),
        "elapsed_seconds": round(elapsed, 3),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_metadata": pipeline.metadata(),
    }
    np.savez(
        npz_path,
        vectors=vectors.astype(np.float32),
        labels=np.asarray(labels_out, dtype=str),
        ids=np.asarray(ids_out, dtype=str),
        metadata=np.asarray(json.dumps(provenance, sort_keys=True, ensure_ascii=False)),
    )
    manifest_payload = {
        "dataset": "CASIA-WebFace (anonymized selection)",
        "items": manifest_items,
        "provenance": provenance,
    }
    atomic_write_json(manifest_path, manifest_payload)
    partial_vectors.unlink(missing_ok=True)
    partial_manifest.unlink(missing_ok=True)
    print(
        f"wrote {processed} embeddings ({len(set(labels_out))} identities) in {elapsed:.1f}s to {npz_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
