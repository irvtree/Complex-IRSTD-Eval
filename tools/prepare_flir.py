#!/usr/bin/env python3
"""Validate FLIR COCO annotations and create shared COCO/YOLO layouts."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, default=root / "datasets/FLIR_ADAS/raw")
    parser.add_argument("--output-root", type=Path, default=root / "datasets/FLIR_ADAS/processed")
    parser.add_argument("--manifest", type=Path, default=root / "configs/flir_dataset.json")
    parser.add_argument("--classes", nargs="*", help="Optional class-name subset, in output order")
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    return parser.parse_args()


def link_file(source: Path, target: Path, mode: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() or target.is_symlink():
        target.unlink()
    if mode == "symlink":
        target.symlink_to(source.resolve())
    elif mode == "hardlink":
        os.link(source, target)
    else:
        shutil.copy2(source, target)


def normalized(name: str) -> str:
    return " ".join(name.lower().replace("_", " ").split())


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    args.output_root.mkdir(parents=True, exist_ok=True)

    split_payloads: dict[str, dict] = {}
    all_categories: dict[int, str] = {}
    for split, spec in manifest["splits"].items():
        image_dir = args.raw_root / spec["images"]
        ann_file = args.raw_root / spec["annotations"]
        if spec.get("optional") and (not image_dir.exists() or not ann_file.exists()):
            continue
        if not image_dir.is_dir() or not ann_file.is_file():
            raise FileNotFoundError(f"Missing FLIR {split} input: {image_dir} or {ann_file}")
        payload = json.loads(ann_file.read_text(encoding="utf-8"))
        split_payloads[split] = {"payload": payload, "image_dir": image_dir}
        for category in payload.get("categories", []):
            cid, name = int(category["id"]), str(category["name"])
            if cid in all_categories and normalized(all_categories[cid]) != normalized(name):
                raise ValueError(f"Category {cid} has conflicting names")
            all_categories[cid] = name

    if not {"train", "val"}.issubset(split_payloads):
        raise ValueError("Both train and val splits are required")

    name_to_old = {normalized(name): cid for cid, name in all_categories.items()}
    if args.classes:
        missing = [name for name in args.classes if normalized(name) not in name_to_old]
        if missing:
            raise ValueError(f"Unknown requested classes: {missing}")
        selected = [(name_to_old[normalized(name)], all_categories[name_to_old[normalized(name)]]) for name in args.classes]
    else:
        selected = sorted(all_categories.items())
    id_map = {old_id: new_id for new_id, (old_id, _) in enumerate(selected)}
    categories = [{"id": new_id, "name": name, "supercategory": "object"} for new_id, (_, name) in enumerate(selected)]

    report: dict[str, object] = {"categories": categories, "splits": {}}
    for split, item in split_payloads.items():
        payload, source_dir = item["payload"], item["image_dir"]
        images_by_id = {int(image["id"]): image for image in payload.get("images", [])}
        valid_annotations = []
        class_counts: Counter[int] = Counter()
        invalid_boxes = 0
        duplicate_boxes = 0
        seen_boxes: set[tuple] = set()
        for ann in payload.get("annotations", []):
            old_category = int(ann["category_id"])
            if old_category not in id_map:
                continue
            image = images_by_id.get(int(ann["image_id"]))
            if image is None:
                raise ValueError(f"Annotation {ann.get('id')} references a missing image")
            x, y, width, height = map(float, ann["bbox"])
            max_width, max_height = float(image["width"]), float(image["height"])
            x1, y1 = max(0.0, x), max(0.0, y)
            x2, y2 = min(max_width, x + width), min(max_height, y + height)
            if x2 <= x1 or y2 <= y1:
                invalid_boxes += 1
                continue
            box_key = (
                int(ann["image_id"]),
                id_map[old_category],
                x1,
                y1,
                x2 - x1,
                y2 - y1,
            )
            if box_key in seen_boxes:
                duplicate_boxes += 1
                continue
            seen_boxes.add(box_key)
            updated = dict(ann)
            updated["category_id"] = id_map[old_category]
            updated["bbox"] = [x1, y1, x2 - x1, y2 - y1]
            updated["area"] = (x2 - x1) * (y2 - y1)
            updated["iscrowd"] = int(updated.get("iscrowd", 0))
            valid_annotations.append(updated)
            class_counts[updated["category_id"]] += 1

        linked_images = []
        seen_basenames: set[str] = set()
        for image in payload.get("images", []):
            source = source_dir / image["file_name"]
            if not source.is_file():
                raise FileNotFoundError(f"Missing image referenced by COCO JSON: {source}")
            basename = Path(image["file_name"]).name
            if basename in seen_basenames:
                raise ValueError(f"Duplicate basename in {split}: {basename}")
            seen_basenames.add(basename)
            coco_target = args.output_root / "images" / split / basename
            yolo_target = args.output_root / "yolo" / "images" / split / basename
            link_file(source, coco_target, args.link_mode)
            link_file(source, yolo_target, args.link_mode)
            updated_image = dict(image)
            updated_image["file_name"] = basename
            linked_images.append(updated_image)

        output_payload = {
            "info": payload.get("info", {}),
            "licenses": payload.get("licenses", []),
            "images": linked_images,
            "annotations": valid_annotations,
            "categories": categories,
        }
        annotations_dir = args.output_root / "annotations"
        annotations_dir.mkdir(parents=True, exist_ok=True)
        (annotations_dir / f"instances_{split}.json").write_text(json.dumps(output_payload, indent=2), encoding="utf-8")
        # DQ-DETR's official loader uses AI-TOD filenames even for custom COCO data.
        (annotations_dir / f"aitodv2_{split}.json").write_text(json.dumps(output_payload, indent=2), encoding="utf-8")

        anns_by_image: dict[int, list[dict]] = {}
        for ann in valid_annotations:
            anns_by_image.setdefault(int(ann["image_id"]), []).append(ann)
        for image in linked_images:
            lines = []
            width, height = float(image["width"]), float(image["height"])
            for ann in anns_by_image.get(int(image["id"]), []):
                x, y, box_width, box_height = ann["bbox"]
                lines.append(
                    f"{ann['category_id']} {(x + box_width / 2) / width:.8f} "
                    f"{(y + box_height / 2) / height:.8f} {box_width / width:.8f} {box_height / height:.8f}"
                )
            label_path = args.output_root / "yolo" / "labels" / split / (Path(image["file_name"]).stem + ".txt")
            label_path.parent.mkdir(parents=True, exist_ok=True)
            label_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")

        report["splits"][split] = {
            "images": len(linked_images),
            "annotations": len(valid_annotations),
            "invalid_boxes_removed": invalid_boxes,
            "duplicate_boxes_removed": duplicate_boxes,
            "class_counts": dict(sorted(class_counts.items())),
        }

    names = [category["name"] for category in categories]
    yolo_yaml = [f"path: {args.output_root / 'yolo'}", "train: images/train", "val: images/val"]
    if "test" in split_payloads:
        yolo_yaml.append("test: images/test")
    yolo_yaml.extend([f"nc: {len(names)}", "names:"])
    yolo_yaml.extend(f"  {index}: {json.dumps(name)}" for index, name in enumerate(names))
    (args.output_root / "flir_yolo.yaml").write_text("\n".join(yolo_yaml) + "\n", encoding="utf-8")
    (args.output_root / "category_mapping.json").write_text(
        json.dumps({"old_to_new": id_map, "categories": categories}, indent=2), encoding="utf-8"
    )
    (args.output_root / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
