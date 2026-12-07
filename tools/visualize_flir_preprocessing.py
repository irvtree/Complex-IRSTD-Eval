#!/usr/bin/env python3
"""Create publication-friendly comparisons of FLIR RAW preprocessing variants."""

from __future__ import annotations

import json
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ROOT = Path(__file__).resolve().parents[1]
FLIR_ROOT = Path(os.environ.get("FLIR_DATA_ROOT", ROOT / "datasets/FLIR_ADAS"))
DATA = FLIR_ROOT
SOURCE = FLIR_ROOT / "raw/images_thermal_val"
OUT = Path(os.environ.get("IRSTD_VISUALIZATION_OUT", ROOT / "outputs/flir_preprocessing_examples"))
EXPORT = ROOT / "figures/flir_preprocessing_typical_samples"

SAMPLES = [
    (5843, "Dense tiny objects"),
    (5401, "Daytime bikes"),
    (699, "Night / extreme hot source"),
    (5919, "Tunnel / low contrast"),
]

METHODS = [
    ("Official AGC", DATA / "processed/images/val", ".jpg"),
    ("Min-max", DATA / "derived/minmax_linear/images/val", ".png"),
    ("P1-P99", DATA / "derived/percentile_p01_p99/images/val", ".png"),
    ("Gamma (0.5)", DATA / "derived/gamma_exp05/images/val", ".png"),
    ("CLAHE", DATA / "derived/clahe_clip2_tile8/images/val", ".png"),
    ("Guided DDE", DATA / "derived/guided_filter_dde/images/val", ".png"),
    ("Gradient domain", DATA / "derived/gradient_domain_zhang2014/images/val", ".png"),
    ("DRCE-LOC", DATA / "derived/drce_loc_2023/images/val", ".png"),
    ("Fieldscale", DATA / "derived/fieldscale_paper/images/val", ".png"),
]

EXPORT_NAMES = [
    "01_official_agc.jpg",
    "02_minmax.png",
    "03_percentile_p01_p99.png",
    "04_gamma_exp05.png",
    "05_clahe_clip2_tile8.png",
    "06_guided_filter_dde.png",
    "07_gradient_domain.png",
    "08_drce_loc.png",
    "09_fieldscale.png",
]


def font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def load_annotations():
    path = DATA / "processed/annotations/instances_val.json"
    payload = json.loads(path.read_text())
    images = {item["id"]: item for item in payload["images"]}
    annotations = defaultdict(list)
    for item in payload["annotations"]:
        annotations[item["image_id"]].append(item)
    return images, annotations


def stem_for(images: dict, image_id: int) -> str:
    return Path(images[image_id]["file_name"]).stem


def load_method(stem: str, method) -> Image.Image:
    _, directory, suffix = method
    return Image.open(directory / f"{stem}{suffix}").convert("L")


def raw_stats(stem: str) -> tuple[float, float, float, float]:
    raw = np.asarray(Image.open(SOURCE / "analyticsData" / f"{stem}.tiff"), dtype=np.float64)
    p1, p99 = np.percentile(raw, [1, 99])
    return float(raw.min()), float(p1), float(p99), float(raw.max())


def add_boxes(image: Image.Image, annotations: list[dict], crop=None, width: int = 2) -> Image.Image:
    result = image.convert("RGB")
    draw = ImageDraw.Draw(result)
    ox, oy = (crop[0], crop[1]) if crop else (0, 0)
    for item in annotations:
        x, y, w, h = item["bbox"]
        x0, y0, x1, y1 = x - ox, y - oy, x + w - ox, y + h - oy
        if x1 <= 0 or y1 <= 0 or x0 >= result.width or y0 >= result.height:
            continue
        color = (255, 54, 54) if w * h < 256 else (255, 206, 46)
        draw.rectangle((x0, y0, x1, y1), outline=color, width=width)
    return result


def make_overview(images: dict, annotations: dict) -> None:
    tile = (256, 205)
    left, top, gap = 235, 62, 8
    width = left + len(METHODS) * (tile[0] + gap) + gap
    height = top + len(SAMPLES) * (tile[1] + 57) + gap
    canvas = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 12), "FLIR RAW-to-8-bit preprocessing comparison", fill=(15, 23, 42), font=font(27, True))
    for col, (label, _, _) in enumerate(METHODS):
        x = left + col * (tile[0] + gap)
        draw.text((x + 6, 36), label, fill=(15, 23, 42), font=font(17, True))
    for row, (image_id, scenario) in enumerate(SAMPLES):
        stem = stem_for(images, image_id)
        y = top + row * (tile[1] + 57)
        anns = annotations[image_id]
        tiny = sum(a["bbox"][2] * a["bbox"][3] < 256 for a in anns)
        rmin, p1, p99, rmax = raw_stats(stem)
        draw.rounded_rectangle((8, y, left - 10, y + tile[1]), radius=8, fill=(241, 245, 249))
        draw.text((20, y + 17), scenario, fill=(15, 23, 42), font=font(19, True))
        draw.text((20, y + 54), f"image id: {image_id}", fill=(51, 65, 85), font=font(15))
        draw.text((20, y + 80), f"GT: {len(anns)}  |  tiny: {tiny}", fill=(51, 65, 85), font=font(15))
        draw.text((20, y + 112), f"RAW min/max: {rmin:.0f}/{rmax:.0f}", fill=(51, 65, 85), font=font(14))
        draw.text((20, y + 137), f"P1/P99: {p1:.0f}/{p99:.0f}", fill=(51, 65, 85), font=font(14))
        for col, method in enumerate(METHODS):
            x = left + col * (tile[0] + gap)
            im = load_method(stem, method).resize(tile, Image.Resampling.LANCZOS).convert("RGB")
            canvas.paste(im, (x, y))
        draw.text((left, y + tile[1] + 7), Path(stem).name, fill=(71, 85, 105), font=font(12))
    canvas.save(OUT / "01_method_overview.png", optimize=True)


def densest_crop(annotations: list[dict], window=(250, 190)) -> tuple[int, int, int, int]:
    tiny = [a for a in annotations if a["bbox"][2] * a["bbox"][3] < 256]
    centers = [(a["bbox"][0] + a["bbox"][2] / 2, a["bbox"][1] + a["bbox"][3] / 2) for a in tiny]
    best = (0, 0, -1)
    for cx, cy in centers:
        x = int(np.clip(cx - window[0] / 2, 0, 640 - window[0]))
        y = int(np.clip(cy - window[1] / 2, 0, 512 - window[1]))
        score = sum(x <= px <= x + window[0] and y <= py <= y + window[1] for px, py in centers)
        if score > best[2]:
            best = (x, y, score)
    return best[0], best[1], best[0] + window[0], best[1] + window[1]


def make_focus(images: dict, annotations: dict, image_id: int, filename: str, title: str, crop=None) -> None:
    stem = stem_for(images, image_id)
    anns = annotations[image_id]
    if crop is None:
        crop = densest_crop(anns)
    selected = [METHODS[i] for i in (0, 1, 2, 4, 5, 7, 8)]
    tile = (500, 380)
    gap, header = 15, 105
    cols, rows = 4, 2
    canvas = Image.new("RGB", (cols * tile[0] + (cols + 1) * gap, header + rows * (tile[1] + 48)), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((15, 12), title, fill=(15, 23, 42), font=font(28, True))
    draw.text((15, 52), f"Image ID {image_id} | crop {crop} | red=tiny (<16x16 area equivalent), yellow=other GT", fill=(71, 85, 105), font=font(17))
    for idx, method in enumerate(selected):
        row, col = divmod(idx, cols)
        x = gap + col * (tile[0] + gap)
        y = header + row * (tile[1] + 48)
        source = load_method(stem, method).crop(crop)
        boxed = add_boxes(source, anns, crop=crop, width=2).resize(tile, Image.Resampling.NEAREST)
        canvas.paste(boxed, (x, y))
        draw.text((x + 4, y + tile[1] + 8), method[0], fill=(15, 23, 42), font=font(19, True))
    # Add the full official frame as context in the final panel.
    x = gap + 3 * (tile[0] + gap)
    y = header + tile[1] + 48
    context = load_method(stem, METHODS[0]).convert("RGB")
    context_draw = ImageDraw.Draw(context)
    context_draw.rectangle(crop, outline=(46, 204, 113), width=4)
    canvas.paste(context.resize(tile, Image.Resampling.LANCZOS), (x, y))
    draw.text((x + 4, y + tile[1] + 8), "Official AGC (full context)", fill=(15, 23, 42), font=font(19, True))
    canvas.save(OUT / filename, optimize=True)


def export_samples(images: dict, annotations: dict) -> None:
    """Export native-resolution source material for later paper figures."""
    EXPORT.mkdir(parents=True, exist_ok=True)
    index = []
    for image_id, scenario in SAMPLES:
        stem = stem_for(images, image_id)
        slug = scenario.lower().replace(" / ", "_").replace(" ", "_")
        sample_dir = EXPORT / f"{image_id}_{slug}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(
            SOURCE / "analyticsData" / f"{stem}.tiff",
            sample_dir / "00_raw_16bit.tiff",
        )
        for method, export_name in zip(METHODS, EXPORT_NAMES):
            _, directory, suffix = method
            shutil.copy2(directory / f"{stem}{suffix}", sample_dir / export_name)

        raw_min, p1, p99, raw_max = raw_stats(stem)
        sample_metadata = {
            "image_id": image_id,
            "scenario": scenario,
            "original_stem": stem,
            "image_size": [640, 512],
            "raw_statistics": {"min": raw_min, "p1": p1, "p99": p99, "max": raw_max},
            "annotation_count": len(annotations[image_id]),
            "tiny_annotation_count": sum(
                item["bbox"][2] * item["bbox"][3] < 256 for item in annotations[image_id]
            ),
            "annotations": annotations[image_id],
            "files": ["00_raw_16bit.tiff", *EXPORT_NAMES],
        }
        (sample_dir / "metadata_and_gt.json").write_text(
            json.dumps(sample_metadata, indent=2) + "\n"
        )
        index.append(sample_metadata | {"directory": sample_dir.name, "annotations": None})

    (EXPORT / "samples_index.json").write_text(json.dumps(index, indent=2) + "\n")
    readme = """# FLIR preprocessing typical samples

Four native-resolution (640x512) validation frames selected for qualitative figures.

- `5843_dense_tiny_objects`: 59 GT objects, including 50 tiny objects.
- `5401_daytime_bikes`: daytime scene containing bikes and small road users.
- `699_night_extreme_hot_source`: night scene where extreme RAW values break min-max mapping.
- `5919_tunnel_low_contrast`: low-dynamic-range tunnel scene with weak small targets.

Each directory contains the original 16-bit TIFF, official AGC JPG, eight RAW-to-8-bit
PNG variants, and `metadata_and_gt.json`. All processed images retain the original
640x512 geometry, so the same COCO boxes can be used for every method. Red/tiny in
the previews means bbox area < 256 px; no boxes are burned into the exported images.
"""
    (EXPORT / "README.md").write_text(readme)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    images, annotations = load_annotations()
    make_overview(images, annotations)
    make_focus(images, annotations, 5843, "02_tiny_object_focus.png", "Dense tiny-object detail preservation")
    make_focus(
        images,
        annotations,
        699,
        "03_hot_source_focus.png",
        "Extreme hot-source compression and weak-target visibility",
        crop=(185, 125, 545, 395),
    )
    export_samples(images, annotations)
    manifest = {
        "samples": [{"image_id": i, "scenario": s, "stem": stem_for(images, i)} for i, s in SAMPLES],
        "methods": [m[0] for m in METHODS],
        "outputs": ["01_method_overview.png", "02_tiny_object_focus.png", "03_hot_source_focus.png"],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(OUT)
    print(EXPORT)


if __name__ == "__main__":
    main()
