#!/usr/bin/env python3
"""Build the unified single-frame infrared small-target detection dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
import shutil
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from PIL import Image
from scipy import ndimage


SOURCE_ORDER = ("irdst", "irstd1k", "sirstv2", "nudtsirst")
CATEGORY = {"id": 0, "name": "target", "supercategory": "target"}
EXPECTED_FIXED_COUNTS = {
    "irstd1k": {"train": 800, "val": 201},
    "sirstv2": {"train": 768, "val": 256},
    "nudtsirst": {"train": 663, "val": 664},
}


@dataclass(frozen=True)
class Sample:
    source: str
    original_id: str
    original_split: str
    split: str
    image_path: Path
    mask_path: Path
    native_annotation: Path | None = None

    @property
    def unified_id(self) -> str:
        if self.source == "irdst":
            return f"{self.source}_{self.original_split}_{self.original_id}"
        return f"{self.source}_{self.original_id}"


@dataclass(frozen=True)
class Component:
    bbox: tuple[int, int, int, int]
    mask_area: int


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, default=root / "data/source_datasets")
    parser.add_argument("--output-root", type=Path, default=root / "data/IRSTD_Combined")
    parser.add_argument("--irdst-count", type=int, default=1300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def read_split(path: Path) -> list[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing split file: {path}")
    entries = [line.strip() for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    if len(entries) != len(set(entries)):
        raise ValueError(f"Duplicate IDs in split file: {path}")
    return entries


def require_file(path: Path) -> Path:
    if not path.is_file():
        raise FileNotFoundError(f"Missing source file: {path}")
    return path


def image_size(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        return image.size


def parse_irdst_boxes(path: Path) -> list[tuple[int, int, int, int]]:
    boxes = []
    for token in re.findall(r"\[[^\]]*\]", path.read_text(encoding="utf-8")):
        values = [int(value) for value in re.findall(r"-?\d+", token)]
        if len(values) != 4:
            raise ValueError(f"Malformed IRDST box in {path}: {token}")
        boxes.append(tuple(values))
    if not boxes:
        raise ValueError(f"IRDST annotation contains no boxes: {path}")
    return boxes


def count_native_box_anomalies(
    boxes: Iterable[tuple[float, float, float, float]], width: int, height: int
) -> int:
    anomalies = 0
    for x, y, box_width, box_height in boxes:
        if box_width <= 0 or box_height <= 0 or x < 0 or y < 0 or x + box_width > width or y + box_height > height:
            anomalies += 1
    return anomalies


def sirst_native_boxes(path: Path) -> list[tuple[float, float, float, float]]:
    root = ET.parse(path).getroot()
    boxes = []
    for node in root.findall(".//bndbox"):
        xmin = float(node.findtext("xmin"))
        ymin = float(node.findtext("ymin"))
        xmax = float(node.findtext("xmax"))
        ymax = float(node.findtext("ymax"))
        boxes.append((xmin, ymin, xmax - xmin, ymax - ymin))
    return boxes


def mask_components(mask: np.ndarray) -> list[Component]:
    labels, count = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    components = []
    for index in range(1, count + 1):
        ys, xs = np.where(labels == index)
        xmin, xmax = int(xs.min()), int(xs.max())
        ymin, ymax = int(ys.min()), int(ys.max())
        components.append(
            Component(
                bbox=(xmin, ymin, xmax - xmin + 1, ymax - ymin + 1),
                mask_area=int(xs.size),
            )
        )
    return components


def quantile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((len(ordered) - 1) * fraction))
    return float(ordered[index])


def distribution(values: list[float]) -> dict[str, float]:
    return {
        "min": quantile(values, 0.0),
        "median": quantile(values, 0.5),
        "p90": quantile(values, 0.9),
        "max": quantile(values, 1.0),
    }


def largest_remainder_quotas(groups: dict[tuple, list[str]], sample_count: int) -> dict[tuple, int]:
    population = sum(len(items) for items in groups.values())
    if not 0 <= sample_count <= population:
        raise ValueError(f"Cannot sample {sample_count} entries from population {population}")
    ideals = {key: sample_count * len(items) / population for key, items in groups.items()}
    quotas = {key: math.floor(value) for key, value in ideals.items()}
    remaining = sample_count - sum(quotas.values())
    ranked = sorted(groups, key=lambda key: (-(ideals[key] - quotas[key]), repr(key)))
    for key in ranked[:remaining]:
        quotas[key] += 1
    if sum(quotas.values()) != sample_count or any(quotas[key] > len(groups[key]) for key in groups):
        raise AssertionError("Invalid largest-remainder allocation")
    return quotas


def stratified_irdst_sample(
    datasets_root: Path, original_split: str, sample_count: int, seed: int
) -> tuple[list[str], dict]:
    image_dir = datasets_root / "IRDST_real/images" / original_split
    box_dir = datasets_root / "IRDST_real/boxes" / original_split
    ids = sorted(path.stem for path in image_dir.glob("*.png"))
    if not ids:
        raise FileNotFoundError(f"No IRDST images found under {image_dir}")

    metadata = {}
    max_areas = []
    for original_id in ids:
        boxes = parse_irdst_boxes(require_file(box_dir / f"{original_id}.txt"))
        width, height = image_size(image_dir / f"{original_id}.png")
        max_area = max(box_width * box_height for _, _, box_width, box_height in boxes)
        max_areas.append(max_area)
        native_anomalies = count_native_box_anomalies(boxes, width, height)
        metadata[original_id] = (width, height, len(boxes), max_area, native_anomalies)

    cuts = np.quantile(np.asarray(max_areas, dtype=np.float64), [0.25, 0.5, 0.75]).tolist()
    groups: dict[tuple, list[str]] = defaultdict(list)
    for original_id in ids:
        width, height, target_count, max_area, _ = metadata[original_id]
        area_bin = int(np.searchsorted(cuts, max_area, side="right"))
        groups[(width, height, target_count, area_bin)].append(original_id)

    quotas = largest_remainder_quotas(groups, sample_count)
    rng = random.Random(seed)
    selected = []
    strata = []
    for key in sorted(groups, key=repr):
        candidates = sorted(groups[key])
        rng.shuffle(candidates)
        chosen = sorted(candidates[: quotas[key]])
        selected.extend(chosen)
        strata.append(
            {
                "width": key[0],
                "height": key[1],
                "target_count": key[2],
                "area_quantile_bin": key[3],
                "population": len(candidates),
                "sampled": len(chosen),
            }
        )

    selected.sort()
    if len(selected) != sample_count or len(selected) != len(set(selected)):
        raise AssertionError("IRDST sampling did not produce the requested unique count")
    population_areas = [float(metadata[item][3]) for item in ids]
    sampled_areas = [float(metadata[item][3]) for item in selected]
    report = {
        "original_split": original_split,
        "seed": seed,
        "population": len(ids),
        "sampled": len(selected),
        "area_quantile_cuts": cuts,
        "population_max_box_area": distribution(population_areas),
        "sampled_max_box_area": distribution(sampled_areas),
        "population_native_box_anomalies": sum(metadata[item][4] for item in ids),
        "sampled_native_box_anomalies": sum(metadata[item][4] for item in selected),
        "strata": strata,
        "selected_ids": selected,
    }
    return selected, report


def sirst_mask_path(root: Path, original_id: str) -> Path:
    matches = sorted((root / "annotations/masks").glob(f"{original_id}_pixels*.png"))
    if len(matches) != 1:
        raise ValueError(f"Expected one SIRST mask for {original_id}, found {len(matches)}")
    return matches[0]


def collect_samples(datasets_root: Path, irdst_count: int, seed: int) -> tuple[list[Sample], dict]:
    if irdst_count <= 0:
        raise ValueError("--irdst-count must be positive")
    irdst_train_count = round(irdst_count * 0.8)
    irdst_val_count = irdst_count - irdst_train_count
    train_ids, train_report = stratified_irdst_sample(datasets_root, "train", irdst_train_count, seed)
    val_ids, val_report = stratified_irdst_sample(datasets_root, "test", irdst_val_count, seed + 1)

    samples = []
    irdst_root = datasets_root / "IRDST_real"
    for original_split, split, ids in (("train", "train", train_ids), ("test", "val", val_ids)):
        for original_id in ids:
            samples.append(
                Sample(
                    "irdst",
                    original_id,
                    original_split,
                    split,
                    require_file(irdst_root / "images" / original_split / f"{original_id}.png"),
                    require_file(irdst_root / "masks" / original_split / f"{original_id}.png"),
                    require_file(irdst_root / "boxes" / original_split / f"{original_id}.txt"),
                )
            )

    irstd_root = datasets_root / "IRSTD-1k"
    for split_file, original_split, split in (("trainval.txt", "trainval", "train"), ("test.txt", "test", "val")):
        for original_id in read_split(irstd_root / split_file):
            samples.append(
                Sample(
                    "irstd1k",
                    original_id,
                    original_split,
                    split,
                    require_file(irstd_root / "IRSTD1k_Img" / f"{original_id}.png"),
                    require_file(irstd_root / "IRSTD1k_Label" / f"{original_id}.png"),
                )
            )

    sirst_root = datasets_root / "SIRST-v2"
    sirst_specs = (
        ("train_full.txt", "train", "train"),
        ("test_full.txt", "test", "train"),
        ("val_full.txt", "val", "val"),
    )
    for split_file, original_split, split in sirst_specs:
        for original_id in read_split(sirst_root / "splits" / split_file):
            samples.append(
                Sample(
                    "sirstv2",
                    original_id,
                    original_split,
                    split,
                    require_file(sirst_root / "mixed" / f"{original_id}.png"),
                    sirst_mask_path(sirst_root, original_id),
                    require_file(sirst_root / "annotations/bboxes" / f"{original_id}.xml"),
                )
            )

    nudt_root = datasets_root / "NUDT-SIRST"
    for split_file, original_split, split in (
        ("train_NUDT-SIRST.txt", "train", "train"),
        ("test_NUDT-SIRST.txt", "test", "val"),
    ):
        for original_id in read_split(nudt_root / "img_idx" / split_file):
            samples.append(
                Sample(
                    "nudtsirst",
                    original_id,
                    original_split,
                    split,
                    require_file(nudt_root / "images" / f"{original_id}.png"),
                    require_file(nudt_root / "masks" / f"{original_id}.png"),
                )
            )

    keys = [(sample.source, sample.original_split, sample.original_id) for sample in samples]
    if len(keys) != len(set(keys)):
        raise ValueError("A source sample appears in more than one unified split")
    return samples, {"irdst": {"train": train_report, "val": val_report}}


def create_directories(root: Path) -> None:
    for relative in (
        "images/train",
        "images/val",
        "masks/train",
        "masks/val",
        "labels/train",
        "labels/val",
        "annotations/by_source",
        "splits",
    ):
        (root / relative).mkdir(parents=True, exist_ok=True)


def save_png(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array, mode="L").save(path, format="PNG", optimize=False)


def process_sample(sample: Sample, output_root: Path) -> tuple[dict, list[dict], dict]:
    with Image.open(sample.image_path) as image:
        gray = np.asarray(image.convert("L"), dtype=np.uint8)
    with Image.open(sample.mask_path) as mask_image:
        source_mask = np.asarray(mask_image.convert("L"), dtype=np.uint8)
    if gray.shape != source_mask.shape:
        raise ValueError(
            f"Image/mask size mismatch for {sample.source}:{sample.original_id}: "
            f"{gray.shape} vs {source_mask.shape}"
        )
    binary_mask = source_mask > 127
    canonical_mask = np.where(binary_mask, 255, 0).astype(np.uint8)
    components = mask_components(binary_mask)
    height, width = gray.shape
    native_box_anomalies = 0

    if sample.source == "irdst":
        native_boxes = parse_irdst_boxes(sample.native_annotation)
        native_box_anomalies = count_native_box_anomalies(native_boxes, width, height)
        if len(native_boxes) != len(components):
            raise ValueError(
                f"IRDST native/component count mismatch for {sample.original_id}: "
                f"{len(native_boxes)} vs {len(components)}"
            )
    elif sample.source == "sirstv2":
        native_boxes = sirst_native_boxes(sample.native_annotation)
        native_box_anomalies = count_native_box_anomalies(native_boxes, width, height)
        if len(native_boxes) != len(components):
            raise ValueError(
                f"SIRST native/component count mismatch for {sample.original_id}: "
                f"{len(native_boxes)} vs {len(components)}"
            )

    filename = f"{sample.unified_id}.png"
    save_png(gray, output_root / "images" / sample.split / filename)
    save_png(canonical_mask, output_root / "masks" / sample.split / filename)

    yolo_lines = []
    annotations = []
    for component in components:
        x, y, box_width, box_height = component.bbox
        if box_width <= 0 or box_height <= 0 or x < 0 or y < 0 or x + box_width > width or y + box_height > height:
            raise ValueError(f"Invalid component box for {sample.unified_id}: {component.bbox}")
        yolo_lines.append(
            f"0 {(x + box_width / 2) / width:.8f} {(y + box_height / 2) / height:.8f} "
            f"{box_width / width:.8f} {box_height / height:.8f}"
        )
        annotations.append(
            {
                "category_id": 0,
                "bbox": [x, y, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
                "mask_area": component.mask_area,
            }
        )
    label_path = output_root / "labels" / sample.split / f"{sample.unified_id}.txt"
    label_path.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")

    image_record = {
        "file_name": filename,
        "width": width,
        "height": height,
        "source_dataset": sample.source,
        "original_id": sample.original_id,
        "original_split": sample.original_split,
    }
    manifest = {
        "unified_id": sample.unified_id,
        "source": sample.source,
        "original_id": sample.original_id,
        "original_image": str(sample.image_path.resolve()),
        "original_mask": str(sample.mask_path.resolve()),
        "original_split": sample.original_split,
        "split": sample.split,
        "width": width,
        "height": height,
        "target_count": len(components),
        "bbox_areas": ";".join(str(annotation["area"]) for annotation in annotations),
        "mask_areas": ";".join(str(annotation["mask_area"]) for annotation in annotations),
        "native_box_anomalies": native_box_anomalies,
    }
    return image_record, annotations, manifest


def coco_payload(images: list[dict], annotations: list[dict]) -> dict:
    return {
        "info": {
            "description": "Unified single-frame infrared small-target detection dataset",
            "split_note": "val is used for both model selection and final reporting",
        },
        "licenses": [],
        "images": images,
        "annotations": annotations,
        "categories": [CATEGORY],
    }


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def source_counts(manifest_rows: list[dict]) -> dict[str, dict[str, int]]:
    counts = {source: {"train": 0, "val": 0} for source in SOURCE_ORDER}
    for row in manifest_rows:
        counts[row["source"]][row["split"]] += 1
    return counts


def validate_expected_counts(manifest_rows: list[dict], irdst_count: int) -> None:
    counts = source_counts(manifest_rows)
    expected = {
        "irdst": {"train": round(irdst_count * 0.8), "val": irdst_count - round(irdst_count * 0.8)},
        **EXPECTED_FIXED_COUNTS,
    }
    if counts != expected:
        raise ValueError(f"Unexpected split/source counts: actual={counts}, expected={expected}")
    totals = Counter(row["split"] for row in manifest_rows)
    expected_totals = {split: sum(item[split] for item in expected.values()) for split in ("train", "val")}
    if dict(totals) != expected_totals:
        raise ValueError(f"Unexpected split totals: actual={dict(totals)}, expected={expected_totals}")


def build_validation_report(output_root: Path, manifest_rows: list[dict], irdst_count: int) -> dict:
    validate_expected_counts(manifest_rows, irdst_count)
    ids = [row["unified_id"] for row in manifest_rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate unified IDs")

    report: dict[str, object] = {
        "protocol": {
            "splits": ["train", "val"],
            "val_usage": "model selection and final reporting",
            "selection_bias_warning": True,
            "sirst_mapping": {"train": ["train", "test"], "val": ["val"]},
            "image_format": "8-bit grayscale PNG",
            "mask_format": "8-bit binary PNG with values 0 and 255",
            "mask_threshold": "> 127",
            "connectivity": 8,
        },
        "totals": {},
        "by_source": {},
    }
    for split in ("train", "val"):
        rows = [row for row in manifest_rows if row["split"] == split]
        report["totals"][split] = {
            "images": len(rows),
            "positive_images": sum(int(row["target_count"]) > 0 for row in rows),
            "negative_images": sum(int(row["target_count"]) == 0 for row in rows),
            "targets": sum(int(row["target_count"]) for row in rows),
            "native_box_anomalies": sum(int(row["native_box_anomalies"]) for row in rows),
        }
    for source in SOURCE_ORDER:
        report["by_source"][source] = {}
        for split in ("train", "val"):
            rows = [row for row in manifest_rows if row["source"] == source and row["split"] == split]
            bbox_areas = [float(value) for row in rows for value in str(row["bbox_areas"]).split(";") if value]
            mask_areas = [float(value) for row in rows for value in str(row["mask_areas"]).split(";") if value]
            dimensions = Counter(f"{row['width']}x{row['height']}" for row in rows)
            report["by_source"][source][split] = {
                "images": len(rows),
                "positive_images": sum(int(row["target_count"]) > 0 for row in rows),
                "negative_images": sum(int(row["target_count"]) == 0 for row in rows),
                "targets": sum(int(row["target_count"]) for row in rows),
                "native_box_anomalies": sum(int(row["native_box_anomalies"]) for row in rows),
                "dimensions": dict(sorted(dimensions.items())),
                "bbox_area": distribution(bbox_areas),
                "mask_area": distribution(mask_areas),
            }

    for row in manifest_rows:
        split, unified_id = row["split"], row["unified_id"]
        image_path = output_root / "images" / split / f"{unified_id}.png"
        mask_path = output_root / "masks" / split / f"{unified_id}.png"
        label_path = output_root / "labels" / split / f"{unified_id}.txt"
        for path in (image_path, mask_path, label_path):
            if not path.is_file():
                raise FileNotFoundError(f"Missing generated file: {path}")
        with Image.open(image_path) as image:
            if image.mode != "L" or image.size != (int(row["width"]), int(row["height"])):
                raise ValueError(f"Invalid generated image: {image_path}")
        with Image.open(mask_path) as mask:
            values = set(np.unique(np.asarray(mask)).tolist())
            if mask.mode != "L" or mask.size != (int(row["width"]), int(row["height"])) or not values <= {0, 255}:
                raise ValueError(f"Invalid generated mask: {mask_path}")
    return report


def build_dataset(args: argparse.Namespace, staging_root: Path) -> None:
    samples, sampling_report = collect_samples(args.datasets_root.resolve(), args.irdst_count, args.seed)
    samples.sort(key=lambda sample: ((0 if sample.split == "train" else 1), SOURCE_ORDER.index(sample.source), sample.original_id))
    create_directories(staging_root)

    coco_by_split = {"train": {"images": [], "annotations": []}, "val": {"images": [], "annotations": []}}
    manifest_rows = []
    next_image_id = {"train": 1, "val": 1}
    next_annotation_id = {"train": 1, "val": 1}
    for index, sample in enumerate(samples, start=1):
        image_record, annotations, manifest = process_sample(sample, staging_root)
        split = sample.split
        image_record["id"] = next_image_id[split]
        next_image_id[split] += 1
        for annotation in annotations:
            annotation["id"] = next_annotation_id[split]
            annotation["image_id"] = image_record["id"]
            next_annotation_id[split] += 1
        coco_by_split[split]["images"].append(image_record)
        coco_by_split[split]["annotations"].extend(annotations)
        manifest_rows.append(manifest)
        if index % 250 == 0 or index == len(samples):
            print(f"Processed {index}/{len(samples)} samples", flush=True)

    for split in ("train", "val"):
        payload = coco_payload(coco_by_split[split]["images"], coco_by_split[split]["annotations"])
        write_json(staging_root / "annotations" / f"instances_{split}.json", payload)
        split_ids = [row["unified_id"] for row in manifest_rows if row["split"] == split]
        (staging_root / "splits" / f"{split}.txt").write_text("\n".join(split_ids) + "\n", encoding="utf-8")

    val_images = coco_by_split["val"]["images"]
    val_annotations = coco_by_split["val"]["annotations"]
    for source in SOURCE_ORDER:
        source_images = [image for image in val_images if image["source_dataset"] == source]
        source_image_ids = {image["id"] for image in source_images}
        source_annotations = [ann for ann in val_annotations if ann["image_id"] in source_image_ids]
        write_json(
            staging_root / "annotations/by_source" / f"instances_val_{source}.json",
            coco_payload(source_images, source_annotations),
        )

    fieldnames = [
        "unified_id",
        "source",
        "original_id",
        "original_image",
        "original_mask",
        "original_split",
        "split",
        "width",
        "height",
        "target_count",
        "bbox_areas",
        "mask_areas",
        "native_box_anomalies",
    ]
    with (staging_root / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest_rows)

    dataset_yaml = (
        f"path: {args.output_root.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  0: target\n"
    )
    (staging_root / "dataset.yaml").write_text(dataset_yaml, encoding="utf-8")
    write_json(staging_root / "sampling_report.json", sampling_report)
    validation_report = build_validation_report(staging_root, manifest_rows, args.irdst_count)
    validation_report["source_quality"] = {
        "irdst_population_native_box_anomalies": {
            "train": sampling_report["irdst"]["train"]["population_native_box_anomalies"],
            "test": sampling_report["irdst"]["val"]["population_native_box_anomalies"],
        },
        "note": "Canonical boxes are generated from masks; native boxes are used for count checks only.",
    }
    write_json(staging_root / "validation_report.json", validation_report)


def main() -> None:
    args = parse_args()
    args.datasets_root = args.datasets_root.resolve()
    args.output_root = args.output_root.resolve()
    if args.output_root.exists() and not args.overwrite:
        raise FileExistsError(f"Output already exists: {args.output_root}; pass --overwrite to replace it")

    staging_root = args.output_root.parent / f".{args.output_root.name}.tmp-{os.getpid()}"
    if staging_root.exists():
        shutil.rmtree(staging_root)
    try:
        build_dataset(args, staging_root)
        if args.output_root.exists():
            shutil.rmtree(args.output_root)
        staging_root.rename(args.output_root)
    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root)
        raise
    print(f"Created unified dataset at {args.output_root}")


if __name__ == "__main__":
    main()
