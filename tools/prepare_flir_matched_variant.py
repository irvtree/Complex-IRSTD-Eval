#!/usr/bin/env python3
"""Build a train+val FLIR dataset with matched RAW preprocessing in both splits."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from prepare_flir_raw_variant import changed_extension, process_image, sha256


TRAIN_SOURCE = ROOT / "datasets/archive/images_thermal_train"
TRAIN_ANNOTATIONS = ROOT / "datasets/FLIR_ADAS/processed/annotations/instances_train.json"
TRAIN_LABELS = ROOT / "datasets/FLIR_ADAS/processed/yolo/labels/train"
EXPECTED_TRAIN = 10742
EXPECTED_VAL = 1144
EXPECTED_SIZE = (640, 512)
METHODS = (
    "minmax_linear",
    "percentile_linear",
    "gamma",
    "clahe",
    "guided_filter_dde",
    "gradient_domain_zhang2014",
    "drce_loc_2023",
    "fieldscale",
)
VAL_VARIANTS = {
    "minmax_linear": ROOT / "datasets/FLIR_ADAS/derived/minmax_linear",
    "percentile_linear": ROOT / "datasets/FLIR_ADAS/derived/percentile_p01_p99",
    "gamma": ROOT / "datasets/FLIR_ADAS/derived/gamma_exp05",
    "clahe": ROOT / "datasets/FLIR_ADAS/derived/clahe_clip2_tile8",
    "guided_filter_dde": ROOT / "datasets/FLIR_ADAS/derived/guided_filter_dde",
    "gradient_domain_zhang2014": ROOT / "datasets/FLIR_ADAS/derived/gradient_domain_zhang2014",
    "drce_loc_2023": ROOT / "datasets/FLIR_ADAS/derived/drce_loc_2023",
    "fieldscale": ROOT / "datasets/FLIR_ADAS/derived/fieldscale_paper",
}
VAL_MANIFEST_METHODS = {
    "minmax_linear": "minmax_linear",
    "percentile_linear": "percentile_linear",
    "gamma": "gamma",
    "clahe": "clahe",
    "guided_filter_dde": "guided_filter_dde",
    "gradient_domain_zhang2014": "gradient_domain_zhang2014",
    "drce_loc_2023": "drce_loc_2023",
    "fieldscale": "fieldscale",
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def method_args(method: str) -> SimpleNamespace:
    """Parameters fixed to the already evaluated validation variants."""
    return SimpleNamespace(
        method=method,
        low_percentile=1.0,
        high_percentile=99.0,
        guided_radius=8,
        guided_epsilon=0.0004,
        plateau_factor=4.0,
        detail_gain=2.0,
        gradient_alpha_percentile=90.0,
        gradient_beta=0.85,
        gradient_gain_min=0.25,
        gradient_gain_max=4.0,
        gradient_lambda=0.2,
        loc_block_size=64,
        loc_bias=256.0,
        loc_gaussian_sigma=32.0,
        loc_guided_radius=2,
        loc_guided_epsilon=0.0004,
        loc_global_bias=256.0,
        loc_brightness=128.0,
        loc_global_weight=0.5,
        loc_detail_gain=2.0,
        fieldscale_max_diff=100.0,
        fieldscale_min_diff=100.0,
        fieldscale_iteration=7,
        fieldscale_gamma=1.5,
        fieldscale_clahe=True,
        gamma_exponent=0.5,
        clahe_clip_limit=2.0,
        clahe_tile_grid_size=8,
    )


def validate_pairing(annotations: dict) -> list[dict]:
    images = annotations["images"]
    if len(images) != EXPECTED_TRAIN:
        raise ValueError(f"expected {EXPECTED_TRAIN} train images, got {len(images)}")
    stems = [Path(item["file_name"]).stem for item in images]
    if len(set(stems)) != EXPECTED_TRAIN:
        raise ValueError("duplicate train filename stems")
    expected = set(stems)
    for label, folder, pattern in (
        ("TIFF", TRAIN_SOURCE / "analyticsData", "*.tiff"),
        ("JPG", TRAIN_SOURCE / "data", "*.jpg"),
        ("YOLO label", TRAIN_LABELS, "*.txt"),
    ):
        paths = list(folder.glob(pattern))
        actual = {path.stem for path in paths}
        if len(paths) != EXPECTED_TRAIN or actual != expected:
            raise ValueError(
                f"{label} pairing failed: count={len(paths)}, "
                f"missing={sorted(expected - actual)[:5]}, extra={sorted(actual - expected)[:5]}"
            )
    return sorted(images, key=lambda item: str(item["file_name"]))


def build(method: str, output: Path, overwrite: bool) -> Path:
    if method not in METHODS:
        raise ValueError(f"unsupported method: {method}")
    output = output.resolve()
    val_variant = VAL_VARIANTS[method].resolve()
    val_manifest_path = val_variant / "preprocess_manifest.json"
    if not val_manifest_path.exists():
        raise FileNotFoundError(val_manifest_path)
    val_manifest = json.loads(val_manifest_path.read_text())
    expected_val_method = VAL_MANIFEST_METHODS[method]
    if val_manifest.get("method") != expected_val_method or val_manifest.get("image_count") != EXPECTED_VAL:
        raise ValueError("validation variant method or image count does not match")
    train_annotations = json.loads(TRAIN_ANNOTATIONS.read_text())
    images = validate_pairing(train_annotations)

    if output.exists():
        if not overwrite:
            raise FileExistsError(f"output exists (use --overwrite): {output}")
        shutil.rmtree(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output.name}.", dir=output.parent))
    args = method_args(method)
    started = time.perf_counter()
    try:
        (staging / "images/train").mkdir(parents=True)
        (staging / "annotations").mkdir()
        (staging / "labels").mkdir()
        (staging / "yolo/images").mkdir(parents=True)
        (staging / "yolo/labels").mkdir(parents=True)
        records = []
        for index, item in enumerate(images, start=1):
            stem = Path(item["file_name"]).stem
            source = TRAIN_SOURCE / "analyticsData" / f"{stem}.tiff"
            raw_image = Image.open(source)
            if raw_image.size != EXPECTED_SIZE:
                raise ValueError(f"unexpected size for {source}: {raw_image.size}")
            mapped, stats = process_image(np.asarray(raw_image), args)
            destination = staging / "images/train" / f"{stem}.png"
            Image.fromarray(mapped, mode="L").save(destination, format="PNG", optimize=False)
            records.append({
                "image_id": item["id"], "stem": stem, **stats,
                "source_sha256": sha256(source), "output_sha256": sha256(destination),
            })
            if index % 100 == 0 or index == len(images):
                print(f"[{now()}] {method}: processed {index}/{len(images)} train images", flush=True)

        train_payload = changed_extension(train_annotations)
        train_text = json.dumps(train_payload, indent=2) + "\n"
        val_text = (val_variant / "annotations/instances_val.json").read_text()
        for prefix in ("instances", "aitodv2"):
            (staging / "annotations" / f"{prefix}_train.json").write_text(train_text)
            (staging / "annotations" / f"{prefix}_val.json").write_text(val_text)

        os.symlink((val_variant / "images/val").resolve(), staging / "images/val")
        os.symlink(TRAIN_LABELS.resolve(), staging / "labels/train")
        os.symlink((val_variant / "labels/val").resolve(), staging / "labels/val")
        os.symlink("../../images/train", staging / "yolo/images/train")
        os.symlink("../../images/val", staging / "yolo/images/val")
        os.symlink(TRAIN_LABELS.resolve(), staging / "yolo/labels/train")
        os.symlink((val_variant / "yolo/labels/val").resolve(), staging / "yolo/labels/val")
        yaml_path = staging / "flir_yolo.yaml"
        yaml_path.write_text(
            f"path: {staging}\ntrain: images/train\nval: images/val\nnc: 3\n"
            'names:\n  0: "person"\n  1: "bike"\n  2: "car"\n'
        )
        manifest = {
            "created_at": now(),
            "method": method,
            "parameters": vars(args),
            "image_size": list(EXPECTED_SIZE),
            "train_image_count": len(records),
            "val_image_count": EXPECTED_VAL,
            "train_annotations": len(train_payload["annotations"]),
            "val_variant": str(val_variant),
            "val_manifest_sha256": sha256(val_manifest_path),
            "runtime_seconds": time.perf_counter() - started,
            "fallback_counts": {
                value: sum(record["fallback"] == value for record in records)
                for value in ("none", "minmax", "constant_zero")
            },
            "train_images": records,
        }
        (staging / "matched_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with (staging / "train_preprocess_stats.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
        staging.rename(output)
        yaml = output / "flir_yolo.yaml"
        yaml.write_text(yaml.read_text().replace(str(staging), str(output)))
        return output
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    output = build(args.method, args.output_root, args.overwrite)
    print(f"Built matched train+val FLIR variant: {output}")


if __name__ == "__main__":
    main()
