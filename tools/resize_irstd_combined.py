#!/usr/bin/env python3
"""Create a fixed-size derivative of the canonical IRSTD_Combined dataset."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from prepare_irstd_combined import (
    SOURCE_ORDER,
    build_validation_report,
    coco_payload,
    create_directories,
    mask_components,
    save_png,
    write_json,
)


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=root / "datasets/IRSTD_Combined")
    parser.add_argument("--output-root", type=Path, default=root / "datasets/IRSTD_Combined_512")
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.size <= 0:
        parser.error("--size must be positive")
    return args


def read_manifest(path: Path) -> tuple[list[dict[str, str]], dict[str, dict[str, str]]]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing parent manifest: {path}")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    by_id = {row["unified_id"]: row for row in rows}
    if len(rows) != len(by_id):
        raise ValueError("Duplicate unified IDs in parent manifest")
    return rows, by_id


def read_split(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing parent split: {path}")
    values = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(values) != len(set(values)):
        raise ValueError(f"Duplicate IDs in parent split: {path}")
    return values


def resize_binary_mask(mask: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """Match the target-preserving resize used by the model data loaders."""
    downsampling = size[0] < mask.width or size[1] < mask.height
    method = Image.Resampling.BOX if downsampling else Image.Resampling.NEAREST
    resized = np.asarray(mask.resize(size, method), dtype=np.uint8)
    threshold = 0 if downsampling else 127
    return np.where(resized > threshold, 255, 0).astype(np.uint8)


def write_checksums(root: Path) -> None:
    lines = []
    for path in sorted(item for item in root.rglob("*") if item.is_file() and item.name != "checksums.sha256"):
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        lines.append(f"{digest.hexdigest()}  {path.relative_to(root).as_posix()}")
    (root / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="ascii")


def process_sample(
    input_root: Path,
    output_root: Path,
    split: str,
    sample_id: str,
    parent: dict[str, str],
    size: int,
) -> tuple[dict, list[dict], dict, dict]:
    image_path = input_root / "images" / split / f"{sample_id}.png"
    mask_path = input_root / "masks" / split / f"{sample_id}.png"
    if not image_path.is_file() or not mask_path.is_file():
        raise FileNotFoundError(f"Missing parent image/mask pair for {sample_id}")
    with Image.open(image_path) as handle:
        image = handle.convert("L")
    with Image.open(mask_path) as handle:
        mask = handle.convert("L")
    if image.size != mask.size:
        raise ValueError(f"Parent image/mask size mismatch for {sample_id}: {image.size} vs {mask.size}")
    if image.size != (int(parent["width"]), int(parent["height"])):
        raise ValueError(f"Parent manifest size mismatch for {sample_id}")

    output_size = (size, size)
    resized_image = np.asarray(image.resize(output_size, Image.Resampling.BILINEAR), dtype=np.uint8)
    resized_mask = resize_binary_mask(mask, output_size)
    components = mask_components(resized_mask > 127)
    save_png(resized_image, output_root / "images" / split / f"{sample_id}.png")
    save_png(resized_mask, output_root / "masks" / split / f"{sample_id}.png")

    annotations = []
    yolo_lines = []
    for component in components:
        x, y, width, height = component.bbox
        if width <= 0 or height <= 0 or x < 0 or y < 0 or x + width > size or y + height > size:
            raise ValueError(f"Invalid resized component for {sample_id}: {component.bbox}")
        annotations.append({
            "category_id": 0,
            "bbox": [x, y, width, height],
            "area": width * height,
            "iscrowd": 0,
            "mask_area": component.mask_area,
        })
        yolo_lines.append(
            f"0 {(x + width / 2) / size:.8f} {(y + height / 2) / size:.8f} "
            f"{width / size:.8f} {height / size:.8f}"
        )
    (output_root / "labels" / split / f"{sample_id}.txt").write_text(
        "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
    )

    image_record = {
        "file_name": f"{sample_id}.png",
        "width": size,
        "height": size,
        "source_dataset": parent["source"],
        "original_id": parent["original_id"],
        "original_split": parent["original_split"],
    }
    parent_target_count = int(parent["target_count"])
    manifest = {
        "unified_id": sample_id,
        "source": parent["source"],
        "original_id": parent["original_id"],
        "original_image": parent["original_image"],
        "original_mask": parent["original_mask"],
        "original_split": parent["original_split"],
        "split": split,
        "width": size,
        "height": size,
        "parent_width": image.width,
        "parent_height": image.height,
        "target_count": len(components),
        "parent_target_count": parent_target_count,
        "target_count_delta": len(components) - parent_target_count,
        "bbox_areas": ";".join(str(item["area"]) for item in annotations),
        "mask_areas": ";".join(str(item["mask_area"]) for item in annotations),
        "native_box_anomalies": parent["native_box_anomalies"],
    }
    comparison = {
        "sample_id": sample_id,
        "source": parent["source"],
        "split": split,
        "parent_size": [image.width, image.height],
        "parent_target_count": parent_target_count,
        "resized_target_count": len(components),
        "target_count_delta": len(components) - parent_target_count,
        "parent_positive": parent_target_count > 0,
        "resized_positive": len(components) > 0,
    }
    return image_record, annotations, manifest, comparison


def build_dataset(input_root: Path, output_root: Path, published_root: Path, size: int) -> None:
    parent_rows, parent_by_id = read_manifest(input_root / "manifest.csv")
    split_ids = {split: read_split(input_root / "splits" / f"{split}.txt") for split in ("train", "val")}
    listed_ids = split_ids["train"] + split_ids["val"]
    if set(listed_ids) != set(parent_by_id) or len(listed_ids) != len(parent_rows):
        raise ValueError("Parent manifest and split files contain different samples")

    create_directories(output_root)
    coco = {split: {"images": [], "annotations": []} for split in ("train", "val")}
    manifest_rows = []
    comparisons = []
    for split in ("train", "val"):
        annotation_id = 1
        for image_id, sample_id in enumerate(split_ids[split], start=1):
            parent = parent_by_id[sample_id]
            if parent["split"] != split:
                raise ValueError(f"Split mismatch for {sample_id}")
            image_record, annotations, manifest, comparison = process_sample(
                input_root, output_root, split, sample_id, parent, size
            )
            image_record["id"] = image_id
            for annotation in annotations:
                annotation["id"] = annotation_id
                annotation["image_id"] = image_id
                annotation_id += 1
            coco[split]["images"].append(image_record)
            coco[split]["annotations"].extend(annotations)
            manifest_rows.append(manifest)
            comparisons.append(comparison)
            processed = len(manifest_rows)
            if processed % 250 == 0 or processed == len(parent_rows):
                print(f"Processed {processed}/{len(parent_rows)} samples", flush=True)

        payload = coco_payload(coco[split]["images"], coco[split]["annotations"])
        payload["info"].update({
            "description": f"IRSTD_Combined fixed {size}x{size} derivative",
            "parent_dataset": str(input_root),
            "resize": "whole image, aspect ratio not preserved",
        })
        write_json(output_root / "annotations" / f"instances_{split}.json", payload)
        (output_root / "splits" / f"{split}.txt").write_text(
            "\n".join(split_ids[split]) + "\n", encoding="utf-8"
        )

    for source in SOURCE_ORDER:
        images = [item for item in coco["val"]["images"] if item["source_dataset"] == source]
        image_ids = {item["id"] for item in images}
        annotations = [item for item in coco["val"]["annotations"] if item["image_id"] in image_ids]
        payload = coco_payload(images, annotations)
        payload["info"].update({
            "description": f"IRSTD_Combined fixed {size}x{size} derivative ({source} val)",
            "parent_dataset": str(input_root),
            "resize": "whole image, aspect ratio not preserved",
        })
        write_json(output_root / "annotations/by_source" / f"instances_val_{source}.json", payload)

    fieldnames = list(manifest_rows[0])
    with (output_root / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    (output_root / "dataset.yaml").write_text(
        f"path: {published_root}\ntrain: images/train\nval: images/val\nnc: 1\nnames:\n  0: target\n",
        encoding="utf-8",
    )
    shutil.copyfile(input_root / "sampling_report.json", output_root / "sampling_report.json")

    irdst_count = sum(row["source"] == "irdst" for row in manifest_rows)
    report = build_validation_report(output_root, manifest_rows, irdst_count)
    report["protocol"].update({
        "parent_dataset": str(input_root),
        "output_size": [size, size],
        "preserve_aspect_ratio": False,
        "image_resampling": "PIL bilinear",
        "mask_resampling": "PIL BOX when downsampling, otherwise nearest",
        "mask_postprocess": "> 0 after downsampling, otherwise > 127",
    })
    changed = [item for item in comparisons if item["target_count_delta"] != 0]
    lost_positive = [item for item in comparisons if item["parent_positive"] and not item["resized_positive"]]
    report["resize_quality"] = {
        "samples": len(comparisons),
        "component_count_changed_samples": len(changed),
        "component_count_delta": sum(item["target_count_delta"] for item in comparisons),
        "positive_samples_lost": len(lost_positive),
        "changed_samples": changed,
        "lost_positive_samples": lost_positive,
        "parent_dimension_counts": dict(sorted(Counter(
            f"{item['parent_size'][0]}x{item['parent_size'][1]}" for item in comparisons
        ).items())),
    }
    write_json(output_root / "validation_report.json", report)
    write_json(output_root / "resize_report.json", {
        "parent_dataset": str(input_root),
        "output_dataset": str(published_root),
        "output_size": [size, size],
        "image_resampling": "PIL bilinear",
        "mask_resampling": "target-preserving binary area resize",
        "samples": len(comparisons),
        "component_count_changed_samples": len(changed),
        "component_count_delta": sum(item["target_count_delta"] for item in comparisons),
        "positive_samples_lost": len(lost_positive),
    })
    write_checksums(output_root)


def main() -> None:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(f"Missing input dataset: {input_root}")
    if input_root == output_root:
        raise ValueError("Input and output roots must differ")
    if output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {output_root}; pass --overwrite to replace it")
    staging = output_root.parent / f".{output_root.name}.tmp-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    try:
        build_dataset(input_root, staging, output_root, args.size)
        if output_root.exists():
            shutil.rmtree(output_root)
        staging.rename(output_root)
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    print(f"Created fixed-size dataset at {output_root}")


if __name__ == "__main__":
    main()
