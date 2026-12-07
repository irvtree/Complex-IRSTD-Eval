#!/usr/bin/env python3
"""Build a reproducible 8-bit FLIR validation variant from paired 16-bit TIFFs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import shutil
import tempfile
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage


ROOT = Path(__file__).resolve().parents[1]
FLIR_ROOT = Path(
    os.environ.get("FLIR_DATA_ROOT", ROOT / "datasets/FLIR_ADAS")
).expanduser()
DEFAULT_SOURCE = FLIR_ROOT / "raw/images_thermal_val"
DEFAULT_ANNOTATIONS = FLIR_ROOT / "processed/annotations/instances_val.json"
DEFAULT_YOLO_LABELS = FLIR_ROOT / "processed/yolo/labels/val"
EXPECTED_IMAGES = 1144
EXPECTED_SIZE = (640, 512)
METHODS = (
    "percentile_linear",
    "guided_filter_dde",
    "gradient_domain_zhang2014",
    "drce_loc_2023",
    "fieldscale",
    "minmax_linear",
    "gamma",
    "clahe",
)
FIELDSCALE_SOURCE = ROOT / "third_party/fieldscale/python/fieldscale.py"
FIELDSCALE_COMMIT = "61188a5cb9f2b116bc2989d95d3a6e12d7649112"
METHOD_REFERENCES = {
    "guided_filter_dde": {
        "citation": "N. Liu and D. Zhao, Infrared Physics & Technology 67 (2014) 138-147",
        "doi": "10.1016/j.infrared.2014.07.013",
        "implementation": "paper-faithful reimplementation; no official author code was available",
    },
    "gradient_domain_zhang2014": {
        "citation": "F. Zhang et al., Infrared Physics & Technology 67 (2014) 441-454",
        "doi": "10.1016/j.infrared.2014.09.003",
        "implementation": "paper-faithful reimplementation; screened-Poisson system is solved by FFT",
    },
    "drce_loc_2023": {
        "citation": "Y. Zhu et al., Sensors 23 (2023) 8860",
        "doi": "10.3390/s23218860",
        "implementation": "paper-faithful software reimplementation of the published FPGA-oriented method",
    },
    "fieldscale": {
        "citation": "H. Gil, M.-H. Jeon, and A. Kim, IEEE Robotics and Automation Letters (2024)",
        "url": "https://github.com/HyeonJaeGil/fieldscale",
        "implementation": "official author Python implementation, paper-reproduction parameters",
        "source_commit": FIELDSCALE_COMMIT,
    },
    "minmax_linear": {
        "citation": "standard per-image linear min-max normalization",
        "implementation": "y = round(255 * (raw - min) / (max - min))",
    },
    "gamma": {
        "citation": "standard power-law (gamma) mapping",
        "implementation": "per-image min-max normalization followed by y = round(255 * x^gamma)",
    },
    "clahe": {
        "citation": "contrast-limited adaptive histogram equalization",
        "implementation": "OpenCV CLAHE applied to per-image min-max uint8 input",
    },
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def percentile_linear(
    raw: np.ndarray, low_percentile: float, high_percentile: float
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Robustly map one finite, 2-D RAW frame to uint8."""
    if raw.ndim != 2:
        raise ValueError(f"expected a 2-D RAW image, got shape {raw.shape}")
    values = np.asarray(raw, dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("RAW image contains NaN or Inf")

    raw_min = float(values.min())
    raw_max = float(values.max())
    low = float(np.percentile(values, low_percentile))
    high = float(np.percentile(values, high_percentile))
    fallback = "none"
    if high <= low:
        low, high = raw_min, raw_max
        fallback = "minmax"
    if high <= low:
        mapped = np.zeros(values.shape, dtype=np.uint8)
        fallback = "constant_zero"
    else:
        scaled = np.clip((values - low) / (high - low), 0.0, 1.0)
        mapped = np.rint(scaled * 255.0).astype(np.uint8)
    return mapped, {
        "raw_min": raw_min,
        "raw_max": raw_max,
        "low_value": low,
        "high_value": high,
        "output_min": int(mapped.min()),
        "output_max": int(mapped.max()),
        "fallback": fallback,
    }


def minmax_linear(raw: np.ndarray) -> tuple[np.ndarray, dict[str, float | str]]:
    """Map the exact finite per-image RAW range to uint8."""
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D RAW image, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("RAW image contains NaN or Inf")
    raw_min, raw_max = float(values.min()), float(values.max())
    if raw_max <= raw_min:
        mapped = np.zeros(values.shape, dtype=np.uint8)
        fallback = "constant_zero"
    else:
        normalized = (values - raw_min) / (raw_max - raw_min)
        mapped = np.rint(normalized * 255.0).astype(np.uint8)
        fallback = "none"
    return mapped, {
        "raw_min": raw_min,
        "raw_max": raw_max,
        "low_value": raw_min,
        "high_value": raw_max,
        "output_min": int(mapped.min()),
        "output_max": int(mapped.max()),
        "fallback": fallback,
    }


def gamma_mapping(raw: np.ndarray, exponent: float) -> tuple[np.ndarray, dict]:
    if exponent <= 0:
        raise ValueError("gamma exponent must be positive")
    linear, stats = minmax_linear(raw)
    if stats["fallback"] == "constant_zero":
        mapped = linear
    else:
        normalized = linear.astype(np.float64) / 255.0
        mapped = np.rint(255.0 * np.power(normalized, exponent)).astype(np.uint8)
    stats.update({
        "gamma_exponent": float(exponent),
        "output_min": int(mapped.min()),
        "output_max": int(mapped.max()),
    })
    return mapped, stats


def clahe_mapping(raw: np.ndarray, clip_limit: float, tile_grid_size: int) -> tuple[np.ndarray, dict]:
    if clip_limit <= 0 or tile_grid_size <= 0:
        raise ValueError("CLAHE clip limit and tile grid size must be positive")
    linear, stats = minmax_linear(raw)
    if stats["fallback"] == "constant_zero":
        mapped = linear
    else:
        import cv2

        operator = cv2.createCLAHE(
            clipLimit=float(clip_limit), tileGridSize=(int(tile_grid_size), int(tile_grid_size))
        )
        mapped = operator.apply(linear)
    stats.update({
        "clahe_clip_limit": float(clip_limit),
        "clahe_tile_grid_size": int(tile_grid_size),
        "output_min": int(mapped.min()),
        "output_max": int(mapped.max()),
    })
    return mapped, stats


def robust_normalize(raw: np.ndarray, low_percentile: float, high_percentile: float) -> tuple[np.ndarray, dict]:
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D RAW image, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("RAW image contains NaN or Inf")
    raw_min, raw_max = float(values.min()), float(values.max())
    low, high = (float(value) for value in np.percentile(values, (low_percentile, high_percentile)))
    fallback = "none"
    if high <= low:
        low, high, fallback = raw_min, raw_max, "minmax"
    if high <= low:
        return np.zeros_like(values), {
            "raw_min": raw_min, "raw_max": raw_max, "low_value": low, "high_value": high,
            "fallback": "constant_zero",
        }
    normalized = np.clip((values - low) / (high - low), 0.0, 1.0)
    return normalized, {
        "raw_min": raw_min, "raw_max": raw_max, "low_value": low, "high_value": high,
        "fallback": fallback,
    }


def guided_filter_self(image: np.ndarray, radius: int, epsilon: float) -> tuple[np.ndarray, np.ndarray]:
    """Self-guided grayscale filter and its local linear coefficient."""
    size = 2 * radius + 1
    mean = ndimage.uniform_filter(image, size=size, mode="reflect")
    correlation = ndimage.uniform_filter(image * image, size=size, mode="reflect")
    variance = np.maximum(correlation - mean * mean, 0.0)
    a = variance / (variance + epsilon)
    b = mean - a * mean
    mean_a = ndimage.uniform_filter(a, size=size, mode="reflect")
    mean_b = ndimage.uniform_filter(b, size=size, mode="reflect")
    return mean_a * image + mean_b, mean_a


def histogram_projection(image: np.ndarray, bins: int = 4096, plateau_factor: float = 4.0) -> np.ndarray:
    """Modified histogram projection with a plateau to limit dominant gray levels."""
    quantized = np.clip(np.floor(image * (bins - 1)), 0, bins - 1).astype(np.int32)
    counts = np.bincount(quantized.ravel(), minlength=bins).astype(np.float64)
    nonzero = counts[counts > 0]
    if not nonzero.size:
        return np.zeros_like(image)
    plateau = max(1.0, float(np.median(nonzero)) * plateau_factor)
    projected = np.minimum(counts, plateau)
    cdf = np.cumsum(projected)
    if cdf[-1] <= cdf[0]:
        return image.copy()
    cdf = (cdf - cdf[0]) / (cdf[-1] - cdf[0])
    return cdf[quantized]


def guided_filter_dde(raw: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    image, stats = robust_normalize(raw, args.low_percentile, args.high_percentile)
    if stats["fallback"] == "constant_zero":
        mapped = np.zeros(image.shape, dtype=np.uint8)
    else:
        base, coefficient = guided_filter_self(image, args.guided_radius, args.guided_epsilon)
        detail = image - base
        compressed_base = histogram_projection(base, plateau_factor=args.plateau_factor)
        gain_mask = 1.0 + (args.detail_gain - 1.0) * np.clip(coefficient, 0.0, 1.0)
        result = compressed_base * 255.0 + detail * 255.0 * gain_mask
        mapped = np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)
        stats.update({
            "guided_coefficient_mean": float(coefficient.mean()),
            "detail_rms": float(np.sqrt(np.mean(detail * detail))),
        })
    stats.update({"output_min": int(mapped.min()), "output_max": int(mapped.max())})
    return mapped, stats


def gradient_domain_zhang2014(raw: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    image, stats = robust_normalize(raw, args.low_percentile, args.high_percentile)
    if stats["fallback"] == "constant_zero":
        mapped = np.zeros(image.shape, dtype=np.uint8)
    else:
        data = histogram_projection(image, plateau_factor=args.plateau_factor)
        image_std, data_std = float(image.std()), float(data.std())
        normalized = (image - float(image.mean())) * (data_std / max(image_std, 1e-8)) + float(data.mean())
        gx = np.roll(normalized, -1, axis=1) - normalized
        gy = np.roll(normalized, -1, axis=0) - normalized
        magnitude = np.hypot(gx, gy)
        positive = magnitude[magnitude > 0]
        alpha = float(np.percentile(positive, args.gradient_alpha_percentile)) if positive.size else 1.0
        gain = np.power(alpha / (magnitude + 1e-6), 1.0 - args.gradient_beta)
        gain = np.clip(gain, args.gradient_gain_min, args.gradient_gain_max)
        target_x, target_y = gain * gx, gain * gy
        adjoint = np.roll(target_x, 1, axis=1) - target_x + np.roll(target_y, 1, axis=0) - target_y
        height, width = image.shape
        ky = 2.0 * np.pi * np.fft.fftfreq(height)
        kx = 2.0 * np.pi * np.fft.fftfreq(width)
        laplacian = (2.0 - 2.0 * np.cos(ky))[:, None] + (2.0 - 2.0 * np.cos(kx))[None, :]
        rhs = args.gradient_lambda * data + adjoint
        reconstructed = np.fft.ifft2(np.fft.fft2(rhs) / (args.gradient_lambda + laplacian)).real
        low, high = np.percentile(reconstructed, (0.1, 99.9))
        if high > low:
            reconstructed = np.clip((reconstructed - low) / (high - low), 0.0, 1.0)
        mapped = np.rint(reconstructed * 255.0).astype(np.uint8)
        stats.update({
            "gradient_alpha": alpha,
            "gradient_gain_mean": float(gain.mean()),
            "reconstruction_low": float(low),
            "reconstruction_high": float(high),
        })
    stats.update({"output_min": int(mapped.min()), "output_max": int(mapped.max())})
    return mapped, stats


def expand_block_map(blocks: np.ndarray, shape: tuple[int, int], sigma: float) -> np.ndarray:
    zoom = (shape[0] / blocks.shape[0], shape[1] / blocks.shape[1])
    expanded = ndimage.zoom(blocks, zoom, order=1, mode="nearest", prefilter=False)
    expanded = expanded[: shape[0], : shape[1]]
    return ndimage.gaussian_filter(expanded, sigma=sigma, mode="reflect") if sigma > 0 else expanded


def drce_loc_2023(raw: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    values = np.asarray(raw, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("DRCE-LOC requires a finite 2-D RAW image")
    raw_min, raw_max = float(values.min()), float(values.max())
    fallback = "none" if raw_max > raw_min else "constant_zero"
    if fallback == "constant_zero":
        mapped = np.zeros(values.shape, dtype=np.uint8)
        return mapped, {
            "raw_min": raw_min, "raw_max": raw_max, "low_value": raw_min, "high_value": raw_max,
            "fallback": fallback, "output_min": 0, "output_max": 0,
        }
    block = args.loc_block_size
    height, width = values.shape
    if height % block or width % block:
        raise ValueError(f"image shape {values.shape} is not divisible by DRCE-LOC block size {block}")
    cells = values.reshape(height // block, block, width // block, block).transpose(0, 2, 1, 3)
    block_mean = cells.mean(axis=(2, 3))
    block_std = cells.std(axis=(2, 3))
    local_gain = 256.0 / (block_std + args.loc_bias)
    mean_map = expand_block_map(block_mean, values.shape, args.loc_gaussian_sigma)
    gain_map = expand_block_map(local_gain, values.shape, args.loc_gaussian_sigma)

    robust, robust_stats = robust_normalize(values, args.low_percentile, args.high_percentile)
    base_norm, coefficient = guided_filter_self(robust, args.loc_guided_radius, args.loc_guided_epsilon)
    base_raw = base_norm * (robust_stats["high_value"] - robust_stats["low_value"]) + robust_stats["low_value"]
    detail = robust - base_norm
    global_mean, global_std = float(values.mean()), float(values.std())
    brightness_guide = (base_raw - global_mean) * 256.0 / (global_std + args.loc_global_bias) + args.loc_brightness
    local_contrast = gain_map * (base_raw - mean_map) + args.loc_brightness
    compressed = (1.0 - args.loc_global_weight) * local_contrast + args.loc_global_weight * brightness_guide
    noise_mask = np.clip(coefficient, 0.0, 1.0)
    result = compressed + args.loc_detail_gain * detail * 255.0 * noise_mask
    mapped = np.rint(np.clip(result, 0.0, 255.0)).astype(np.uint8)
    return mapped, {
        "raw_min": raw_min, "raw_max": raw_max,
        "low_value": robust_stats["low_value"], "high_value": robust_stats["high_value"],
        "fallback": robust_stats["fallback"], "output_min": int(mapped.min()), "output_max": int(mapped.max()),
        "local_gain_mean": float(local_gain.mean()), "local_gain_max": float(local_gain.max()),
        "guided_coefficient_mean": float(coefficient.mean()),
    }


def load_official_fieldscale():
    if not FIELDSCALE_SOURCE.exists():
        raise FileNotFoundError(f"official Fieldscale source is missing: {FIELDSCALE_SOURCE}")
    spec = importlib.util.spec_from_file_location("fieldscale_official", FIELDSCALE_SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load official Fieldscale source: {FIELDSCALE_SOURCE}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Fieldscale


def fieldscale(raw: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    """Run the official Fieldscale implementation with the paper settings."""
    values = np.asarray(raw)
    if values.ndim != 2:
        raise ValueError(f"expected a 2-D RAW image, got shape {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("RAW image contains NaN or Inf")
    raw_min, raw_max = float(values.min()), float(values.max())
    if raw_max <= raw_min:
        mapped = np.zeros(values.shape, dtype=np.uint8)
        fallback = "constant_zero"
    else:
        implementation = load_official_fieldscale()(
            max_diff=args.fieldscale_max_diff,
            min_diff=args.fieldscale_min_diff,
            iteration=args.fieldscale_iteration,
            gamma=args.fieldscale_gamma,
            clahe=args.fieldscale_clahe,
            video=False,
        )
        mapped = implementation(values)
        if mapped.dtype != np.uint8 or mapped.shape != values.shape:
            raise ValueError(
                f"official Fieldscale returned dtype={mapped.dtype}, shape={mapped.shape}; "
                f"expected uint8 {values.shape}"
            )
        fallback = "none"
    return mapped, {
        "raw_min": raw_min,
        "raw_max": raw_max,
        "low_value": raw_min,
        "high_value": raw_max,
        "fallback": fallback,
        "output_min": int(mapped.min()),
        "output_max": int(mapped.max()),
    }


def process_image(raw: np.ndarray, args: argparse.Namespace) -> tuple[np.ndarray, dict]:
    started = time.perf_counter()
    if args.method == "percentile_linear":
        mapped, stats = percentile_linear(raw, args.low_percentile, args.high_percentile)
    elif args.method == "guided_filter_dde":
        mapped, stats = guided_filter_dde(raw, args)
    elif args.method == "gradient_domain_zhang2014":
        mapped, stats = gradient_domain_zhang2014(raw, args)
    elif args.method == "drce_loc_2023":
        mapped, stats = drce_loc_2023(raw, args)
    elif args.method == "fieldscale":
        mapped, stats = fieldscale(raw, args)
    elif args.method == "minmax_linear":
        mapped, stats = minmax_linear(raw)
    elif args.method == "gamma":
        mapped, stats = gamma_mapping(raw, args.gamma_exponent)
    elif args.method == "clahe":
        mapped, stats = clahe_mapping(raw, args.clahe_clip_limit, args.clahe_tile_grid_size)
    else:
        raise ValueError(f"unsupported method: {args.method}")
    stats["runtime_ms"] = (time.perf_counter() - started) * 1000.0
    return mapped, stats


def changed_extension(payload: dict, suffix: str = ".png") -> dict:
    result = json.loads(json.dumps(payload))
    for image in result["images"]:
        image["file_name"] = Path(image["file_name"]).with_suffix(suffix).name
    return result


def choose_visual_samples(images: list[dict], count: int = 6) -> list[dict]:
    """Choose deterministic samples while spreading hours/scenes when metadata exists."""
    selected: list[dict] = []
    seen: set[tuple[str, str]] = set()
    for image in images:
        extra = image.get("extra_info", {})
        key = (str(extra.get("hours", "")), str(extra.get("scene", "")))
        if key not in seen:
            selected.append(image)
            seen.add(key)
        if len(selected) == count:
            return selected
    for image in images:
        if image not in selected:
            selected.append(image)
        if len(selected) == count:
            break
    return selected


def histogram(values: np.ndarray) -> list[int]:
    return np.histogram(values, bins=256, range=(0, 256))[0].astype(int).tolist()


def create_visual_report(
    output: Path, source: Path, images: list[dict], records: dict[str, dict], method_label: str
) -> None:
    samples = choose_visual_samples(images)
    thumb_size = (320, 256)
    margin, label_height = 12, 30
    canvas = Image.new(
        "RGB", (margin * 4 + thumb_size[0] * 3, len(samples) * (thumb_size[1] + label_height + margin)), "white"
    )
    draw = ImageDraw.Draw(canvas)
    histograms: list[dict] = []
    for row, item in enumerate(samples):
        stem = Path(item["file_name"]).stem
        raw = np.asarray(Image.open(source / "analyticsData" / f"{stem}.tiff"))
        raw_min, raw_max = float(raw.min()), float(raw.max())
        if raw_max > raw_min:
            raw_display = np.rint((raw.astype(np.float64) - raw_min) / (raw_max - raw_min) * 255).astype(np.uint8)
        else:
            raw_display = np.zeros(raw.shape, dtype=np.uint8)
        official = Image.open(source / "data" / f"{stem}.jpg").convert("L")
        processed = Image.open(output / "images/val" / f"{stem}.png").convert("L")
        triplet = [Image.fromarray(raw_display), official, processed]
        y = row * (thumb_size[1] + label_height + margin)
        for col, (label, image) in enumerate(zip(("RAW min-max", "official JPG", method_label), triplet)):
            x = margin + col * (thumb_size[0] + margin)
            canvas.paste(image.resize(thumb_size), (x, y + label_height))
            draw.text((x, y + 7), label, fill="black")
        histograms.append(
            {
                "image_id": item["id"],
                "stem": stem,
                "extra_info": item.get("extra_info", {}),
                "mapping": records[stem],
                "histogram_official_jpg": histogram(np.asarray(official)),
                "histogram_percentile_png": histogram(np.asarray(processed)),
            }
        )
    canvas.save(output / "visual_comparison.png")
    (output / "histogram_samples.json").write_text(json.dumps(histograms, indent=2) + "\n")


def validate_inputs(source: Path, annotations: dict, yolo_labels: Path) -> list[dict]:
    images = annotations.get("images", [])
    if len(images) != EXPECTED_IMAGES:
        raise ValueError(f"expected {EXPECTED_IMAGES} annotation images, found {len(images)}")
    ids = [item["id"] for item in images]
    stems = [Path(item["file_name"]).stem for item in images]
    if len(set(ids)) != len(ids) or len(set(stems)) != len(stems):
        raise ValueError("duplicate image ID or filename stem in annotations")
    tiffs = list((source / "analyticsData").glob("*.tiff"))
    jpgs = list((source / "data").glob("*.jpg"))
    labels = list(yolo_labels.glob("*.txt"))
    expected_stems = set(stems)
    for label, paths in (("TIFF", tiffs), ("JPG", jpgs), ("YOLO label", labels)):
        actual = {path.stem for path in paths}
        missing, extra = expected_stems - actual, actual - expected_stems
        if len(paths) != EXPECTED_IMAGES or missing or extra:
            raise ValueError(
                f"{label} pairing failed: count={len(paths)}, missing={sorted(missing)[:5]}, extra={sorted(extra)[:5]}"
            )
    return sorted(images, key=lambda item: str(item["file_name"]))


def build_variant(args: argparse.Namespace) -> Path:
    if args.method not in METHODS:
        raise ValueError(f"unsupported method: {args.method}")
    if not (0 <= args.low_percentile < args.high_percentile <= 100):
        raise ValueError("percentiles must satisfy 0 <= low < high <= 100")
    source = args.source_split.resolve()
    output = args.output_root.resolve()
    annotations_path = args.annotations.resolve()
    yolo_labels = args.yolo_labels.resolve()
    annotations = json.loads(annotations_path.read_text())
    images = validate_inputs(source, annotations, yolo_labels)

    if output.exists():
        if not args.overwrite:
            raise FileExistsError(f"output exists (use --overwrite): {output}")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    try:
        (staging / "images/val").mkdir(parents=True)
        (staging / "annotations").mkdir()
        (staging / "labels").mkdir()
        (staging / "yolo/images").mkdir(parents=True)
        (staging / "yolo/labels").mkdir(parents=True)
        records: list[dict] = []
        record_lookup: dict[str, dict] = {}
        for index, item in enumerate(images, start=1):
            stem = Path(item["file_name"]).stem
            raw_path = source / "analyticsData" / f"{stem}.tiff"
            raw_image = Image.open(raw_path)
            if raw_image.size != EXPECTED_SIZE:
                raise ValueError(f"unexpected size for {raw_path}: {raw_image.size}")
            raw = np.asarray(raw_image)
            mapped, stats = process_image(raw, args)
            destination = staging / "images/val" / f"{stem}.png"
            Image.fromarray(mapped, mode="L").save(destination, format="PNG", optimize=False)
            record = {
                "image_id": item["id"],
                "stem": stem,
                "source": str(raw_path),
                **stats,
                "source_sha256": sha256(raw_path),
                "output_sha256": sha256(destination),
            }
            records.append(record)
            record_lookup[stem] = record
            if index % 100 == 0 or index == len(images):
                print(f"[{now()}] processed {index}/{len(images)} images", flush=True)

        derived_annotations = changed_extension(annotations)
        annotation_text = json.dumps(derived_annotations, indent=2) + "\n"
        for name in ("instances_val.json", "aitodv2_val.json"):
            (staging / "annotations" / name).write_text(annotation_text)
        os.symlink(str(yolo_labels), staging / "labels/val")
        os.symlink("../../images/val", staging / "yolo/images/val")
        os.symlink(str(yolo_labels), staging / "yolo/labels/val")
        (staging / "flir_yolo.yaml").write_text(
            f'path: {staging}\ntrain: images/val\nval: images/val\nnc: 3\nnames:\n'
            '  0: "person"\n  1: "bike"\n  2: "car"\n'
        )
        parameters = {
            key: value for key, value in vars(args).items()
            if key not in {"source_split", "output_root", "annotations", "yolo_labels", "overwrite", "method"}
        }
        manifest = {
            "created_at": now(),
            "method": args.method,
            "parameters": parameters,
            "reference": METHOD_REFERENCES.get(args.method),
            "source_split": str(source),
            "source_annotations": str(annotations_path),
            "expected_size": list(EXPECTED_SIZE),
            "image_count": len(records),
            "fallback_counts": {
                mode: sum(record["fallback"] == mode for record in records)
                for mode in ("none", "minmax", "constant_zero")
            },
            "runtime_ms": {
                "total": float(sum(record["runtime_ms"] for record in records)),
                "mean": float(np.mean([record["runtime_ms"] for record in records])),
                "median": float(np.median([record["runtime_ms"] for record in records])),
                "p95": float(np.percentile([record["runtime_ms"] for record in records], 95)),
            },
            "images": records,
        }
        if args.method == "fieldscale":
            manifest["official_source"] = {
                "path": str(FIELDSCALE_SOURCE),
                "sha256": sha256(FIELDSCALE_SOURCE),
                "repository": "https://github.com/HyeonJaeGil/fieldscale",
                "commit": FIELDSCALE_COMMIT,
            }
        (staging / "preprocess_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with (staging / "preprocess_stats.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        create_visual_report(staging, source, images, record_lookup, args.method)
        staging.rename(output)
        # The YAML was written while the atomic staging directory existed; replace its path after rename.
        yaml_path = output / "flir_yolo.yaml"
        yaml_path.write_text(yaml_path.read_text().replace(str(staging), str(output)))
        return output
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", default="percentile_linear", choices=METHODS)
    parser.add_argument("--low-percentile", type=float, default=1.0)
    parser.add_argument("--high-percentile", type=float, default=99.0)
    parser.add_argument("--guided-radius", type=int, default=8)
    parser.add_argument("--guided-epsilon", type=float, default=0.0004)
    parser.add_argument("--plateau-factor", type=float, default=4.0)
    parser.add_argument("--detail-gain", type=float, default=2.0)
    parser.add_argument("--gradient-alpha-percentile", type=float, default=90.0)
    parser.add_argument("--gradient-beta", type=float, default=0.85)
    parser.add_argument("--gradient-gain-min", type=float, default=0.25)
    parser.add_argument("--gradient-gain-max", type=float, default=4.0)
    parser.add_argument("--gradient-lambda", type=float, default=0.2)
    parser.add_argument("--loc-block-size", type=int, default=64)
    parser.add_argument("--loc-bias", type=float, default=256.0)
    parser.add_argument("--loc-gaussian-sigma", type=float, default=32.0)
    parser.add_argument("--loc-guided-radius", type=int, default=2)
    parser.add_argument("--loc-guided-epsilon", type=float, default=0.0004)
    parser.add_argument("--loc-global-bias", type=float, default=256.0)
    parser.add_argument("--loc-brightness", type=float, default=128.0)
    parser.add_argument("--loc-global-weight", type=float, default=0.5)
    parser.add_argument("--loc-detail-gain", type=float, default=2.0)
    parser.add_argument("--fieldscale-max-diff", type=float, default=100.0)
    parser.add_argument("--fieldscale-min-diff", type=float, default=100.0)
    parser.add_argument("--fieldscale-iteration", type=int, default=7)
    parser.add_argument("--fieldscale-gamma", type=float, default=1.5)
    parser.add_argument(
        "--fieldscale-clahe", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--gamma-exponent", type=float, default=0.5)
    parser.add_argument("--clahe-clip-limit", type=float, default=2.0)
    parser.add_argument("--clahe-tile-grid-size", type=int, default=8)
    parser.add_argument("--source-split", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--annotations", type=Path, default=DEFAULT_ANNOTATIONS)
    parser.add_argument("--yolo-labels", type=Path, default=DEFAULT_YOLO_LABELS)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    output = build_variant(parse_args())
    print(f"Built validated FLIR RAW variant: {output}")


if __name__ == "__main__":
    main()
