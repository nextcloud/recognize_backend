#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Nextcloud GmbH and Nextcloud contributors
# SPDX-License-Identifier: AGPL-3.0-or-later
"""CPU/GPU performance and scalability benchmarks for the production face pipeline.

Measures production stage latency (decode, detection, alignment, embedding and
end-to-end ``infer_items``), image/face batch scaling, pairwise
verification/retrieval metric scaling, experimental clustering algorithm
scaling and actual Nextcloud Recognize PHP HDBSCAN scaling.

GPU handling: the production device helper chooses CUDA only when a working
CUDA stack is available.  On CPU-only hosts the script records that GPU
execution is unavailable (and why) while still producing the CPU baseline.
On a CUDA host the same script runs the pipeline on the active CUDA execution
provider and reports the provider list in the output.
"""

from __future__ import annotations

import argparse
import os
import resource
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from evaluation.clustering.algorithms import (  # noqa: E402
    recognize_hdbscan,
    recognize_min_cluster_size,
    recognize_min_sample_size,
    run_agglomerative_average,
    run_connected_components,
    run_reference_grouper,
)
from evaluation.metrics.clustering import clustering_metrics  # noqa: E402
from evaluation.metrics.retrieval import (  # noqa: E402
    evaluate_retrieval,
    pair_scores_from_vectors,
)
from evaluation.metrics.verification import evaluate_verification  # noqa: E402
from evaluation.pipeline import load_production_pipeline  # noqa: E402
from evaluation.provenance import collect_provenance  # noqa: E402
from evaluation.reporting import (  # noqa: E402
    atomic_write_json,
    markdown_table,
    plot_benchmarks,
    write_csv,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images-root", required=True)
    parser.add_argument("--output-dir", default="evaluation/results")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--storage-root", default=None)
    parser.add_argument("--model-pack", default=None)
    parser.add_argument("--det-size", type=int, default=None)
    parser.add_argument("--decode-size", type=int, default=None)
    parser.add_argument("--device", choices=("auto", "cpu", "gpu"), default="auto")
    parser.add_argument("--num-images", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", default="1,2,4,8")
    parser.add_argument("--embed-batch-sizes", default="1,4,16,32,64")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--scaling-sizes", default="300,1000,2000")
    parser.add_argument("--clustering-scaling-sizes", default="300,1000,3000")
    parser.add_argument("--php-scaling-sizes", default="120,240,480")
    parser.add_argument("--recognize-root", default=None)
    parser.add_argument("--php-binary", default="php")
    parser.add_argument("--skip-scaling", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    return parser.parse_args(argv)


def _int_list(text: str) -> list[int]:
    return [int(value) for value in text.split(",") if value.strip()]


def _resolve_recognize_root(argument: str | None) -> str | None:
    candidates = [argument, os.environ.get("RECOGNIZE_APP_ROOT")]
    sibling = _REPO_ROOT.parent / "recognize"
    if sibling.is_dir():
        candidates.append(str(sibling))
    for candidate in candidates:
        if not candidate:
            continue
        root = Path(candidate).expanduser().resolve()
        if (root / "vendor" / "autoload.php").is_file():
            return str(root)
    return argument


def _discover_images(root: Path, num_images: int, seed: int) -> list[Path]:
    if not root.is_dir():
        raise SystemExit(f"Images root does not exist: {root}")
    files = sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )
    if not files:
        raise SystemExit(f"No image files found under {root}")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(files))
    selected = [files[int(index)] for index in order[: min(num_images, len(files))]]
    return selected


def _stats(samples: list[float]) -> dict[str, Any]:
    if not samples:
        return {"count": 0, "median_ms": None, "mean_ms": None, "p95_ms": None, "min_ms": None, "max_ms": None}
    array = np.asarray(samples, dtype=np.float64) * 1000.0
    return {
        "count": int(len(samples)),
        "median_ms": float(np.median(array)),
        "mean_ms": float(np.mean(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "min_ms": float(np.min(array)),
        "max_ms": float(np.max(array)),
        "total_seconds": float(np.sum(samples)),
    }


def _rss_bytes() -> int:
    import psutil

    return int(psutil.Process().memory_info().rss)


def _synthetic_embeddings(n: int, dim: int = 512, seed: int = 42) -> tuple[np.ndarray, list[str]]:
    rng = np.random.default_rng(seed)
    identities = max(2, min(n // 10, max(2, n // 10)))
    centers = rng.normal(size=(identities, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    label_indices = np.arange(n) % identities
    rng.shuffle(label_indices)
    noise = rng.normal(scale=0.03, size=(n, dim))
    vectors = centers[label_indices] + noise
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    labels = [f"id_{int(index)}" for index in label_indices]
    return vectors.astype(np.float32), labels


def _gpu_status(pipeline_metadata: dict[str, Any], requested: str) -> dict[str, Any]:
    status: dict[str, Any] = {
        "requested_device": requested,
        "nvidia_smi_available": shutil.which("nvidia-smi") is not None,
        "onnxruntime_available_providers": [],
        "torch_installed": False,
        "torch_cuda_available": None,
        "active_model_providers": pipeline_metadata.get("providers", {}),
        "gpu_inference_active": False,
    }
    try:
        import onnxruntime

        status["onnxruntime_available_providers"] = list(onnxruntime.get_available_providers())
    except Exception:  # noqa: BLE001
        pass
    try:
        import torch  # type: ignore

        status["torch_installed"] = True
        status["torch_cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            try:
                status["cuda_device_name"] = torch.cuda.get_device_name(0)
            except Exception:  # noqa: BLE001
                pass
    except Exception:  # noqa: BLE001
        status["torch_installed"] = False
    active_cuda = False
    for providers in (pipeline_metadata.get("providers") or {}).values():
        if "CUDAExecutionProvider" in providers:
            active_cuda = True
    status["gpu_inference_active"] = active_cuda
    if requested == "cpu":
        status["status"] = "cpu_requested"
    elif active_cuda:
        status["status"] = "gpu_executed"
    elif requested == "gpu":
        status["status"] = "gpu_unavailable_cpu_fallback"
        status["reason"] = (
            "CUDAExecutionProvider is not active; torch/torch.cuda or onnxruntime-gpu "
            "is unavailable, so the production device helper selected CPU."
        )
    else:
        status["status"] = "cpu_only_environment"
        status["reason"] = "No active CUDA execution provider detected."
    return status


def _write_report(path: Path, *, run_name: str, summary: dict[str, Any]) -> None:
    lines = [f"# Face pipeline benchmark: `{run_name}`", ""]
    lines.append(f"- Generated (UTC): {summary['generated_at_utc']}")
    lines.append(f"- Model load seconds: {summary['model_load_seconds']}")
    lines.append(f"- GPU status: `{summary['gpu']['status']}`")
    if summary["gpu"].get("reason"):
        lines.append(f"- GPU note: {summary['gpu']['reason']}")
    lines.append(
        f"- Active providers: `{summary['gpu'].get('active_model_providers')}`; "
        f"ORT available: `{summary['gpu'].get('onnxruntime_available_providers')}`"
    )
    lines.append("")
    lines.append("## Stage latency")
    lines.append("")
    lines.append(
        markdown_table(
            ["Stage", "Unit", "Samples", "Median ms", "Mean ms", "P95 ms"],
            [
                [
                    row.get("stage"),
                    row.get("unit"),
                    row.get("count"),
                    row.get("median_ms"),
                    row.get("mean_ms"),
                    row.get("p95_ms"),
                ]
                for row in summary.get("stage_rows", [])
            ],
        )
    )
    lines.append("")
    lines.append("## Batch scaling")
    lines.append("")
    lines.append(
        markdown_table(
            ["Kind", "Batch size", "Seconds", "Seconds / image", "Seconds / face", "Faces / image"],
            [
                [
                    row.get("kind"),
                    row.get("batch_size"),
                    row.get("total_seconds"),
                    row.get("seconds_per_image"),
                    row.get("seconds_per_face"),
                    row.get("faces_per_image"),
                ]
                for row in summary.get("batch_rows", [])
            ],
        )
    )
    lines.append("")
    if summary.get("scaling_rows"):
        lines.append("## Scalability")
        lines.append("")
        lines.append(
            markdown_table(
                ["Kind", "Algorithm", "N", "Pairs", "Seconds", "Pairwise F1", "Noise rate", "RSS MB"],
                [
                    [
                        row.get("kind"),
                        row.get("algorithm"),
                        row.get("n"),
                        row.get("pairs"),
                        row.get("seconds"),
                        row.get("pairwise_f1"),
                        row.get("noise_rate"),
                        row.get("rss_mb"),
                    ]
                    for row in summary.get("scaling_rows", [])
                ],
            )
        )
        lines.append("")
    if summary.get("php_scaling_rows"):
        lines.append("## Nextcloud Recognize PHP HDBSCAN scaling (actual PHP core)")
        lines.append("")
        lines.append(
            markdown_table(
                ["N", "Dim", "min cluster", "min sample", "Wall s", "PHP s", "Peak memory MB", "Clusters", "Noise rate", "Pairwise F1"],
                [
                    [
                        row.get("n"),
                        row.get("dimensions"),
                        row.get("min_cluster_size"),
                        row.get("min_sample_size"),
                        row.get("wall_seconds"),
                        row.get("php_seconds"),
                        row.get("peak_memory_mb"),
                        row.get("predicted_clusters"),
                        row.get("noise_rate"),
                        row.get("pairwise_f1"),
                    ]
                    for row in summary.get("php_scaling_rows", [])
                ],
            )
        )
        lines.append("")
    lines.append("## Notes")
    lines.append("")
    lines.append("- All stage timings use the production `classifiers.face.FacePipeline` methods.")
    lines.append("- Decode timing includes PIL EXIF handling/JPEG draft downscale and OpenCV conversion.")
    lines.append("- `infer_items` batch timing includes detection, alignment and embedding of all faces.")
    lines.append("- PHP HDBSCAN timings include JSON serialisation and subprocess overhead; PHP time is measured inside PHP.")
    lines.append("- Scalability synthetic embeddings are random unit-normalized cluster vectors for timing only.")
    lines.append("")
    lines.append("## Artifacts")
    lines.append("")
    for name in summary.get("artifacts", []):
        lines.append(f"- `{name}`")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    run_name = args.run_name or f"benchmark_{args.device}"
    run_dir = Path(args.output_dir).expanduser() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    images_root = Path(args.images_root).expanduser().resolve()
    image_paths = _discover_images(images_root, args.num_images, args.seed)
    print(f"[bench] selected {len(image_paths)} images from {images_root}", flush=True)

    if args.device == "gpu":
        os.environ["COMPUTE_DEVICE"] = "cuda"
    elif args.device == "cpu":
        os.environ["COMPUTE_DEVICE"] = "cpu"

    model_started = time.perf_counter()
    pipeline = load_production_pipeline(
        storage_root=args.storage_root,
        model_pack=args.model_pack,
        det_size=args.det_size,
        decode_size=args.decode_size,
        force_cpu=(args.device == "cpu"),
    )
    model_load_seconds = time.perf_counter() - model_started
    pipeline_metadata = pipeline.metadata()
    gpu = _gpu_status(pipeline_metadata, args.device)
    print(
        f"[bench] pipeline loaded in {model_load_seconds:.2f}s, device status={gpu['status']}, "
        f"providers={pipeline_metadata.get('providers')}",
        flush=True,
    )
    try:
        from classifiers import _device as device_module

        production_batch_size = device_module.batch_size_for(96 * 1024 ** 2, 16)
    except Exception:  # noqa: BLE001
        production_batch_size = None

    stage_rows: list[dict[str, Any]] = []
    rss_start = _rss_bytes()

    # Decode timing
    for _ in range(max(0, args.warmup)):
        for path in image_paths:
            pipeline.load_image(str(path))
    decode_samples: list[float] = []
    for _ in range(args.repeats):
        for path in image_paths:
            started = time.perf_counter()
            pipeline.load_image(str(path))
            decode_samples.append(time.perf_counter() - started)
    decode_stats = _stats(decode_samples)
    stage_rows.append({"stage": "decode", "unit": "image", "per_unit": "image", **{k: v for k, v in decode_stats.items() if k != "total_seconds"}, "seconds_per_unit": decode_stats["median_ms"] / 1000.0})

    # Decode images once for detect/align/embed stages.
    decoded_images = [pipeline.load_image(str(path)) for path in image_paths]

    # Detection timing
    detections: list[tuple[Any, Any]] = []
    for image in decoded_images:
        detections.append(pipeline.detect(image))
    detect_samples: list[float] = []
    for _ in range(args.repeats):
        for image in decoded_images:
            started = time.perf_counter()
            bboxes, kpss = pipeline.detect(image)
            detect_samples.append(time.perf_counter() - started)
            _ = (bboxes, kpss)
    detect_stats = _stats(detect_samples)
    face_counts = [int(len(result[0])) if result[0] is not None else 0 for result in detections]
    stage_rows.append({"stage": "detect", "unit": "image", "per_unit": "image", **{k: v for k, v in detect_stats.items() if k != "total_seconds"}, "seconds_per_unit": detect_stats["median_ms"] / 1000.0, "faces_detected_total": int(sum(face_counts)), "images_with_no_face": int(sum(1 for value in face_counts if value == 0))})

    # Alignment timing over all detected faces.
    aligned_pairs: list[tuple[Any, np.ndarray]] = []
    for image, (bboxes, kpss) in zip(decoded_images, detections):
        if bboxes is None or kpss is None:
            continue
        for index in range(len(bboxes)):
            aligned_pairs.append((image, kpss[index]))
    align_samples: list[float] = []
    crops: list[Any] = []
    if aligned_pairs:
        for _ in range(max(0, args.warmup)):
            for image, kps in aligned_pairs:
                pipeline.align(image, kps)
        for _ in range(args.repeats):
            for image, kps in aligned_pairs:
                started = time.perf_counter()
                crop = pipeline.align(image, kps)
                align_samples.append(time.perf_counter() - started)
        crops = [pipeline.align(image, kps) for image, kps in aligned_pairs]
    align_stats = _stats(align_samples)
    stage_rows.append({"stage": "align", "unit": "face", "per_unit": "face", **{k: v for k, v in align_stats.items() if k != "total_seconds"}, "seconds_per_unit": align_stats["median_ms"] / 1000.0, "faces_detected_total": len(aligned_pairs)})

    # Embedding timing (single-face calls) and batch scaling.
    if not crops:
        fallback_crop = np.zeros((112, 112, 3), dtype=np.uint8)
        crops_for_benchmark = [fallback_crop]
        align_note = "No faces were detected in the sampled images; synthetic zero crop used for embedding timing."
    else:
        crops_for_benchmark = crops
        align_note = None
    for _ in range(max(0, args.warmup)):
        pipeline.embed_crops([crops_for_benchmark[0]])
    embed_single_samples: list[float] = []
    for _ in range(args.repeats):
        for crop in crops_for_benchmark:
            started = time.perf_counter()
            pipeline.embed_crops([crop])
            embed_single_samples.append(time.perf_counter() - started)
    embed_single_stats = _stats(embed_single_samples)
    stage_rows.append({"stage": "embed_single", "unit": "face", "per_unit": "face", **{k: v for k, v in embed_single_stats.items() if k != "total_seconds"}, "seconds_per_unit": embed_single_stats["median_ms"] / 1000.0})
    stage_rows.append({"stage": "decode_plus_infer_single", "unit": "image", "per_unit": "image"})

    # End-to-end decode + infer_items for a single image.
    decode_infer_samples: list[float] = []
    for _ in range(max(0, args.warmup)):
        for path in image_paths:
            image = pipeline.load_image(str(path))
            pipeline.infer_batch([image])
    for _ in range(args.repeats):
        for path in image_paths:
            started = time.perf_counter()
            image = pipeline.load_image(str(path))
            pipeline.infer_batch([image])
            decode_infer_samples.append(time.perf_counter() - started)
    decode_infer_stats = _stats(decode_infer_samples)
    stage_rows[-1].update(
        {
            key: value
            for key, value in decode_infer_stats.items()
            if key != "total_seconds"
        }
        | {"seconds_per_unit": decode_infer_stats["median_ms"] / 1000.0}
    )

    # infer_items batch scaling.
    batch_rows: list[dict[str, Any]] = []
    output_faces: list[str] = []
    for output in pipeline.infer_batch(decoded_images):
        output_faces.extend([line for line in output.splitlines() if line.strip()])
    average_faces = len(output_faces) / max(1, len(decoded_images))
    for batch_size in _int_list(args.batch_sizes):
        if batch_size < 1:
            continue
        total_seconds_list: list[float] = []
        for repeat in range(args.warmup + args.repeats):
            started = time.perf_counter()
            for start in range(0, len(decoded_images), batch_size):
                pipeline.infer_batch(decoded_images[start:start + batch_size])
            elapsed = time.perf_counter() - started
            if repeat >= args.warmup:
                total_seconds_list.append(elapsed)
        mean_seconds = float(np.mean(total_seconds_list)) if total_seconds_list else None
        batch_rows.append(
            {
                "kind": "infer_items",
                "batch_size": int(batch_size),
                "images": len(decoded_images),
                "faces": len(output_faces),
                "total_seconds": mean_seconds,
                "seconds_per_image": (mean_seconds / len(decoded_images)) if mean_seconds and decoded_images else None,
                "seconds_per_face": (mean_seconds / len(output_faces)) if mean_seconds and output_faces else None,
                "faces_per_image": average_faces,
                "samples": len(total_seconds_list),
            }
        )
    for batch_size in _int_list(args.embed_batch_sizes):
        if batch_size < 1:
            continue
        repeated = (crops_for_benchmark * ((batch_size // len(crops_for_benchmark)) + 1))[:batch_size]
        for _ in range(max(0, args.warmup)):
            pipeline.embed_crops(repeated)
        samples: list[float] = []
        for _ in range(args.repeats):
            started = time.perf_counter()
            pipeline.embed_crops(repeated)
            samples.append(time.perf_counter() - started)
        mean_seconds = float(np.mean(samples)) if samples else None
        batch_rows.append(
            {
                "kind": "embed_crops",
                "batch_size": int(batch_size),
                "images": None,
                "faces": int(batch_size),
                "total_seconds": mean_seconds,
                "seconds_per_image": None,
                "seconds_per_face": (mean_seconds / batch_size) if mean_seconds else None,
                "faces_per_image": None,
                "samples": len(samples),
            }
        )
    print(f"[bench] stage and batch benchmarks complete", flush=True)

    scaling_rows: list[dict[str, Any]] = []
    php_scaling_rows: list[dict[str, Any]] = []
    if not args.skip_scaling:
        for n in _int_list(args.scaling_sizes):
            rng = np.random.default_rng(args.seed)
            identities = max(2, n // 10)
            centers = rng.normal(size=(identities, 512))
            centers /= np.linalg.norm(centers, axis=1, keepdims=True)
            label_indices = np.arange(n) % identities
            rng.shuffle(label_indices)
            vectors = centers[label_indices] + rng.normal(scale=0.03, size=(n, 512))
            vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
            labels = [f"id_{int(index)}" for index in label_indices]
            rss_before = _rss_bytes()
            started = time.perf_counter()
            pair_data = pair_scores_from_vectors(vectors, labels, clip_negative_to_zero=True)
            verification = evaluate_verification(
                pair_data["labels"], pair_data["scores"], include_curves=False
            )
            metrics_seconds = time.perf_counter() - started
            started = time.perf_counter()
            retrieval = evaluate_retrieval(vectors, labels, top_k=5)
            retrieval_seconds = time.perf_counter() - started
            rss_after = _rss_bytes()
            scaling_rows.append(
                {
                    "kind": "pair_verification_metrics",
                    "algorithm": "pair_scores_and_verification_metrics",
                    "n": int(n),
                    "pairs": int(pair_data["same_pairs"] + pair_data["different_pairs"]),
                    "seconds": metrics_seconds,
                    "retrieval_seconds": retrieval_seconds,
                    "auc": verification.get("auc"),
                    "retrieval_top1": retrieval.get("top1"),
                    "rss_before_mb": rss_before / (1024 * 1024),
                    "rss_after_mb": rss_after / (1024 * 1024),
                    "rss_delta_mb": (rss_after - rss_before) / (1024 * 1024),
                }
            )
            print(f"[bench] metric scaling n={n}: {metrics_seconds:.3f}s", flush=True)
            del pair_data, verification, retrieval

        for n in _int_list(args.clustering_scaling_sizes):
            vectors, labels = _synthetic_embeddings(n, 512, seed=args.seed + n)
            ids = [str(index) for index in range(n)]
            for name, runner in (
                ("experimental_connected_components", lambda: run_connected_components(vectors, threshold=0.5)),
                ("experimental_reference_centroid_grouper", lambda: run_reference_grouper(ids, vectors, threshold=0.35, margin=0.04)),
                ("experimental_agglomerative_average", lambda: run_agglomerative_average(vectors, threshold=0.5)),
            ):
                rss_before = _rss_bytes()
                started = time.perf_counter()
                try:
                    result = runner()
                except Exception as exc:  # noqa: BLE001
                    elapsed_time = time.perf_counter() - started
                    scaling_rows.append(
                        {
                            "kind": "clustering_algorithm",
                            "algorithm": name,
                            "n": int(n),
                            "seconds": elapsed_time,
                            "error": f"{type(exc).__name__}: {exc}",
                            "rss_before_mb": rss_before / (1024 * 1024),
                            "rss_after_mb": _rss_bytes() / (1024 * 1024),
                        }
                    )
                    continue
                elapsed_time = time.perf_counter() - started
                metrics = clustering_metrics(labels, result["labels"])
                scaling_rows.append(
                    {
                        "kind": "clustering_algorithm",
                        "algorithm": name,
                        "n": int(n),
                        "seconds": elapsed_time,
                        "predicted_clusters_excluding_noise": metrics.get("predicted_clusters_excluding_noise"),
                        "noise_rate": metrics.get("noise_rate"),
                        "pairwise_precision": metrics.get("pairwise_precision"),
                        "pairwise_recall": metrics.get("pairwise_recall"),
                        "pairwise_f1": metrics.get("pairwise_f1"),
                        "rss_before_mb": rss_before / (1024 * 1024),
                        "rss_after_mb": _rss_bytes() / (1024 * 1024),
                        "rss_delta_mb": (_rss_bytes() - rss_before) / (1024 * 1024),
                    }
                )
            print(f"[bench] clustering scaling n={n} complete", flush=True)

        recognize_root = _resolve_recognize_root(args.recognize_root)
        if recognize_root and (Path(recognize_root) / "vendor" / "autoload.php").is_file() and shutil.which(args.php_binary):
            for n in _int_list(args.php_scaling_sizes):
                vectors, labels = _synthetic_embeddings(n, 512, seed=args.seed + 10000 + n)
                try:
                    result = recognize_hdbscan(
                        vectors.astype(np.float64),
                        min_cluster_separation=0.7,
                        max_edge_length=1.0,
                        php_binary=args.php_binary,
                        recognize_root=recognize_root,
                    )
                    metrics = clustering_metrics(labels, result["labels"])
                    php_scaling_rows.append(
                        {
                            "kind": "recognize_php_hdbscan_scaling",
                            "algorithm": "recognize_php_hdbscan",
                            "n": int(n),
                            "dimensions": 512,
                            "min_cluster_size": result["parameters"]["min_cluster_size"],
                            "min_sample_size": result["parameters"]["min_sample_size"],
                            "wall_seconds": result["runtime"].get("wall_seconds"),
                            "php_seconds": result["runtime"].get("php_seconds"),
                            "peak_memory_mb": (
                                result["runtime"].get("peak_memory_bytes") / (1024 * 1024)
                                if result["runtime"].get("peak_memory_bytes") is not None
                                else None
                            ),
                            "predicted_clusters": metrics.get("predicted_clusters_excluding_noise"),
                            "noise_rate": metrics.get("noise_rate"),
                            "pairwise_precision": metrics.get("pairwise_precision"),
                            "pairwise_recall": metrics.get("pairwise_recall"),
                            "pairwise_f1": metrics.get("pairwise_f1"),
                        }
                    )
                    print(
                        f"[bench] PHP HDBSCAN scaling n={n}: wall={result['runtime'].get('wall_seconds'):.2f}s",
                        flush=True,
                    )
                except Exception as exc:  # noqa: BLE001
                    php_scaling_rows.append(
                        {
                            "kind": "recognize_php_hdbscan_scaling",
                            "algorithm": "recognize_php_hdbscan",
                            "n": int(n),
                            "dimensions": 512,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
        else:
            php_scaling_rows.append(
                {
                    "kind": "recognize_php_hdbscan_scaling",
                    "algorithm": "recognize_php_hdbscan",
                    "status": "skipped",
                    "reason": "Nextcloud Recognize checkout or PHP binary not available.",
                }
            )

    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux.
    peak_rss_bytes = int(peak_rss * 1024) if sys.platform != "darwin" else int(peak_rss)
    for row in stage_rows:
        if row.get("median_ms") is not None:
            row["ms_per_unit"] = row["median_ms"]
    summary: dict[str, Any] = {
        "run_name": run_name,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "images_root": str(images_root),
        "num_images": len(image_paths),
        "image_paths": [str(path) for path in image_paths],
        "parameters": {
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "batch_sizes": _int_list(args.batch_sizes),
            "embed_batch_sizes": _int_list(args.embed_batch_sizes),
            "scaling_sizes": _int_list(args.scaling_sizes),
            "clustering_scaling_sizes": _int_list(args.clustering_scaling_sizes),
            "php_scaling_sizes": _int_list(args.php_scaling_sizes),
            "device": args.device,
            "production_batch_size_heuristic": production_batch_size,
            "align_note": align_note,
        },
        "model_load_seconds": model_load_seconds,
        "pipeline": pipeline_metadata,
        "gpu": gpu,
        "faces_detected": int(sum(face_counts)),
        "images_with_faces": int(sum(1 for value in face_counts if value > 0)),
        "faces_per_image": {
            "min": int(min(face_counts)) if face_counts else None,
            "max": int(max(face_counts)) if face_counts else None,
            "mean": float(np.mean(face_counts)) if face_counts else None,
        },
        "stage_rows": stage_rows,
        "batch_rows": batch_rows,
        "scaling_rows": scaling_rows,
        "php_scaling_rows": php_scaling_rows,
        "process_rss_start_mb": rss_start / (1024 * 1024),
        "process_peak_rss_mb": peak_rss_bytes / (1024 * 1024),
        "artifacts": ["summary.json", "provenance.json", "stage_latency.csv", "batch_scaling.csv"],
    }
    write_csv(run_dir / "stage_latency.csv", stage_rows)
    write_csv(run_dir / "batch_scaling.csv", batch_rows)
    if scaling_rows:
        write_csv(run_dir / "scaling_metrics.csv", [row for row in scaling_rows if row.get("kind") == "pair_verification_metrics"])
        write_csv(run_dir / "scaling_clustering.csv", [row for row in scaling_rows if row.get("kind") == "clustering_algorithm"])
        summary["artifacts"].extend(["scaling_metrics.csv", "scaling_clustering.csv"])
    if php_scaling_rows:
        write_csv(run_dir / "scaling_php_clustering.csv", php_scaling_rows)
        summary["artifacts"].append("scaling_php_clustering.csv")

    provenance = collect_provenance(repo_root=_REPO_ROOT, pipeline_info=pipeline_metadata)
    provenance["benchmark_gpu"] = gpu
    atomic_write_json(run_dir / "provenance.json", provenance)

    if not args.skip_plots:
        try:
            plot_paths = plot_benchmarks(
                stage_rows,
                batch_rows,
                scaling_rows,
                php_scaling_rows,
                run_dir / "benchmark",
                title=run_name,
            )
            for path in plot_paths:
                try:
                    summary["artifacts"].append(
                        Path(path).resolve().relative_to(run_dir.resolve()).as_posix()
                    )
                except ValueError:
                    summary["artifacts"].append(Path(path).name)
        except Exception as exc:  # noqa: BLE001
            print(f"[bench] warning: could not write plots: {exc}", flush=True)

    atomic_write_json(run_dir / "summary.json", summary)
    _write_report(run_dir / "REPORT.md", run_name=run_name, summary=summary)
    summary["artifacts"].append("REPORT.md")
    atomic_write_json(run_dir / "summary.json", summary)
    print(f"[bench] results written to {run_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
