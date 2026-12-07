#!/usr/bin/env python3
"""Evaluate COCO detections with tiny-target and per-class metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

def valid_mean(values) -> float:
    import numpy as np

    valid = values[values > -1]
    return float(np.mean(valid)) if valid.size else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ground_truth", help="COCO ground-truth JSON")
    parser.add_argument("detections", help="COCO result JSON")
    parser.add_argument("--max-dets", type=int, default=300)
    parser.add_argument("--output", type=Path, help="optional JSON metrics output")
    args = parser.parse_args()

    import numpy as np
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    truth = COCO(args.ground_truth)
    detections = truth.loadRes(args.detections)
    evaluator = COCOeval(truth, detections, "bbox")
    evaluator.params.maxDets = [1, 10, args.max_dets]
    evaluator.params.areaRng = [
        [0, 1e10],
        [0, np.nextafter(float(16**2), 0.0)],
        [16**2, np.nextafter(float(32**2), 0.0)],
        [0, 32**2],
        [32**2, 96**2],
        [96**2, 1e10],
    ]
    evaluator.params.areaRngLbl = [
        "all", "tiny", "small_16_32", "small", "medium", "large"
    ]
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()

    # Read accumulated tensors directly: COCOeval.stats[0] assumes maxDets=100.
    precision = evaluator.eval["precision"]  # T x R x K x A x M
    recall = evaluator.eval["recall"]  # T x K x A x M
    iou50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.50))[0])
    iou75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    area_index = {
        name: index for index, name in enumerate(evaluator.params.areaRngLbl)
    }
    metrics = {
        "AP": valid_mean(precision[:, :, :, 0, -1]),
        "AP50": valid_mean(precision[iou50, :, :, 0, -1]),
        "AP75": valid_mean(precision[iou75, :, :, 0, -1]),
        "AP_tiny_lt16": valid_mean(precision[:, :, :, area_index["tiny"], -1]),
        "AP50_tiny_lt16": valid_mean(
            precision[iou50, :, :, area_index["tiny"], -1]
        ),
        "AR_tiny_lt16": valid_mean(recall[:, :, area_index["tiny"], -1]),
        "AP_small_16_32": valid_mean(
            precision[:, :, :, area_index["small_16_32"], -1]
        ),
        "AP50_small_16_32": valid_mean(
            precision[iou50, :, :, area_index["small_16_32"], -1]
        ),
        "AR_small_16_32": valid_mean(
            recall[:, :, area_index["small_16_32"], -1]
        ),
        "AP_small": valid_mean(precision[:, :, :, area_index["small"], -1]),
        "AP50_small": valid_mean(
            precision[iou50, :, :, area_index["small"], -1]
        ),
        "AR_small": valid_mean(recall[:, :, area_index["small"], -1]),
        "max_dets": args.max_dets,
        "per_class": {},
    }
    for category_index, category_id in enumerate(evaluator.params.catIds):
        category = truth.cats[category_id]
        ap = valid_mean(precision[:, :, category_index, 0, -1])
        metrics["per_class"][category["name"]] = {
            "category_id": int(category_id),
            "AP": ap,
        }
        print(f"Per-class AP {category['name']}: {ap:.6f}")
    print(
        f"Unified metrics @ maxDets={args.max_dets}: AP={metrics['AP']:.6f}, "
        f"AP50={metrics['AP50']:.6f}, AP75={metrics['AP75']:.6f}"
    )

    if args.output:
        args.output.write_text(
            json.dumps(metrics, indent=2, allow_nan=True) + "\n"
        )


if __name__ == "__main__":
    main()
