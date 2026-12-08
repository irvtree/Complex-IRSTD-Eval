#!/usr/bin/env python3
"""Evaluate the trained YOLOv8-PConv checkpoint on FLIR preprocessing variants."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from evaluate_flir_raw_preprocess import (
    CONFIDENCE,
    EXPECTED_IMAGES,
    MAX_DET,
    annotation_ids,
    method_name,
    sha256,
    validate_variant,
)
from finalize_flir_run import filtered_predictions


ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
PCONV_SOURCE = ROOT / "models/yolov8_pconv"
DEFAULT_VARIANTS = (
    "minmax_linear",
    "gamma_exp05",
    "percentile_p01_p99",
    "clahe_clip2_tile8",
    "guided_filter_dde",
    "gradient_domain_zhang2014",
    "drce_loc_2023",
    "fieldscale_paper",
)
PRINT_LOCK = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        code = process.wait()
        log.write(f"[{now()}] EXIT code={code}\n")
    if code:
        raise RuntimeError(f"command failed with exit code {code}")


def flat_metrics(metrics: dict) -> dict[str, float]:
    result = {
        key: value for key, value in metrics.items()
        if key != "per_class" and isinstance(value, (int, float))
    }
    for name, values in metrics.get("per_class", {}).items():
        result[f"AP_{name}"] = values["AP"]
    return result


def evaluate_variant(
    variant: Path,
    output: Path,
    gpu: int,
    checkpoint: Path,
    baseline_metrics: dict,
    rerun: bool,
) -> dict:
    completed = output / "COMPLETED"
    result_path = output / "result.json"
    if completed.exists() and result_path.exists() and not rerun:
        return json.loads(result_path.read_text())
    if output.exists():
        if not rerun:
            raise FileExistsError(f"incomplete output exists; pass --rerun: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / "RUNNING").write_text(now() + "\n")
    try:
        manifest = validate_variant(variant)
        ground_truth = variant / "annotations/instances_val.json"
        if len(annotation_ids(ground_truth)) != EXPECTED_IMAGES:
            raise ValueError(f"expected {EXPECTED_IMAGES} image IDs")
        env = os.environ.copy()
        env.update({
            "PYTHONPATH": str(PCONV_SOURCE),
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": "/tmp/irstd_mpl",
            "YOLO_CONFIG_DIR": "/tmp/irstd_ultralytics",
        })
        command = [
            str(ENV_ROOT / "irstd_yolov8/bin/yolo"), "detect", "val",
            f"model={checkpoint}", f"data={variant / 'flir_yolo.yaml'}",
            "imgsz=640", "batch=16", f"device={gpu}", f"conf={CONFIDENCE}",
            f"max_det={MAX_DET}", "save_json=True", f"project={output.parent}",
            f"name={output.name}", "exist_ok=True",
        ]
        run_logged(command, ROOT, env, output / "console.log")
        raw_predictions = output / "predictions.json"
        if not raw_predictions.exists():
            raise FileNotFoundError(raw_predictions)
        predictions = output / "coco_predictions_conf0001_maxdet300.json"
        prediction_count = filtered_predictions(raw_predictions, predictions, ground_truth)
        metrics_path = output / "coco_metrics.json"
        eval_command = [
            str(ENV_ROOT / "irstd_rtdetr/bin/python"), str(ROOT / "dynamic_range/tools/evaluate_coco_small.py"),
            str(ground_truth), str(predictions), "--max-dets", str(MAX_DET), "--output", str(metrics_path),
        ]
        run_logged(eval_command, ROOT, env, output / "console.log")
        metrics = json.loads(metrics_path.read_text())
        current = flat_metrics(metrics)
        baseline = flat_metrics(baseline_metrics)
        result = {
            "variant": str(variant),
            "method": method_name(manifest),
            "gpu": gpu,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "input_image_count": EXPECTED_IMAGES,
            "prediction_count": prediction_count,
            "metrics": metrics,
            "baseline_metrics": baseline,
            "delta": {key: value - baseline[key] for key, value in current.items() if key in baseline},
            "completed_at": now(),
        }
        result_path.write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")
        completed.write_text(now() + "\n")
        return result
    except Exception as error:
        (output / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (output / "RUNNING").unlink(missing_ok=True)


def write_aggregate(
    root: Path, results: dict[str, dict], baseline_metrics: dict, checkpoint: Path
) -> None:
    payload = {
        "created_at": now(),
        "model": "yolov8s_pconv",
        "protocol": {"confidence": CONFIDENCE, "max_det": MAX_DET},
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "official_jpg_baseline": baseline_metrics,
        "variants": results,
    }
    (root / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=True) + "\n")
    rows = []
    for name, result in results.items():
        metrics = flat_metrics(result["metrics"])
        row = {"variant": name, **metrics}
        row.update({f"delta_{key}": value for key, value in result["delta"].items()})
        rows.append(row)
    fields = ["variant"] + sorted({key for row in rows for key in row if key != "variant"})
    with (root / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--baseline-metrics", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    parser.add_argument("--gpus", default="0")
    parser.add_argument("--rerun", action="store_true")
    args = parser.parse_args()

    checkpoint = args.checkpoint.expanduser().resolve()
    baseline_path = args.baseline_metrics.expanduser().resolve()
    if not checkpoint.is_file() or not baseline_path.is_file():
        raise FileNotFoundError("PConv best checkpoint or official-JPG metrics are missing")
    baseline_payload = json.loads(baseline_path.read_text())
    baseline_metrics = baseline_payload["metrics"]
    if baseline_metrics.get("max_dets") != MAX_DET:
        raise ValueError("PConv baseline max_det differs from preprocessing protocol")
    gpus = [int(value) for value in args.gpus.split(",")]
    if not gpus:
        raise ValueError("at least one GPU is required")

    root = ROOT / "logs/flir_raw_preprocess_pconv" / args.run_id
    root.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED"):
        (root / marker).unlink(missing_ok=True)
    (root / "RUNNING").write_text(now() + "\n")
    assignments = {name: gpus[index % len(gpus)] for index, name in enumerate(args.variants)}
    (root / "run_manifest.json").write_text(json.dumps({
        "started_at": now(), "run_id": args.run_id, "variants": args.variants,
        "gpus": assignments, "checkpoint": str(checkpoint),
        "checkpoint_sha256": sha256(checkpoint),
        "protocol": {"confidence": CONFIDENCE, "max_det": MAX_DET, "frozen_detector": True},
    }, indent=2) + "\n")
    results: dict[str, dict] = {}
    errors: dict[str, str] = {}

    def execute(name: str) -> dict:
        variant = ROOT / "data/FLIR_ADAS/derived" / name
        manifest = validate_variant(variant)
        output_name = method_name(manifest)
        with PRINT_LOCK:
            print(f"[{now()}] {name} -> {output_name}, GPU {assignments[name]}", flush=True)
        return evaluate_variant(
            variant, root / output_name, assignments[name], checkpoint,
            baseline_metrics, args.rerun
        )

    try:
        with ThreadPoolExecutor(max_workers=len(gpus)) as executor:
            futures = {executor.submit(execute, name): name for name in args.variants}
            for future in as_completed(futures):
                name = futures[future]
                try:
                    results[name] = future.result()
                except Exception as error:
                    errors[name] = f"{type(error).__name__}: {error}"
        write_aggregate(root, results, baseline_metrics, checkpoint)
        if errors:
            raise RuntimeError(json.dumps(errors, ensure_ascii=False))
        (root / "COMPLETED").write_text(now() + "\n")
    except Exception as error:
        (root / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (root / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
