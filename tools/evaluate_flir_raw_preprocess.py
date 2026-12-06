#!/usr/bin/env python3
"""Evaluate FLIR RAW preprocessing variants with the three trained baselines."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from finalize_flir_run import filtered_predictions


ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
MODELS = ("yolov8", "dqdetr", "rtdetr")
BASELINE_RUN_ID = "flir_v2_seed42_20260713_182806"
BASELINE_METRICS = ROOT / "logs/queue" / BASELINE_RUN_ID / "final_metrics.json"
BASELINE_GT = ROOT / "datasets/FLIR_ADAS/processed/annotations/instances_val.json"
EXPECTED_IMAGES = 1144
CONFIDENCE = 0.001
MAX_DET = 300
PRINT_LOCK = threading.Lock()


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_paths(run_id: str) -> dict[str, Path]:
    return {
        "yolov8": ROOT / "logs/yolov8" / run_id / "weights/best.pt",
        "dqdetr": ROOT / "logs/dqdetr" / run_id / "checkpoint_best.pth",
        "rtdetr": ROOT / "logs/rtdetr" / run_id / "checkpoint_best.pth",
    }


def annotation_ids(path: Path) -> list[object]:
    payload = json.loads(path.read_text())
    return sorted((item["id"] for item in payload["images"]), key=str)


def validate_variant(variant: Path) -> dict:
    manifest_path = variant / "preprocess_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(manifest_path)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("image_count") != EXPECTED_IMAGES:
        raise ValueError(f"variant must contain {EXPECTED_IMAGES} images")
    pngs = list((variant / "images/val").glob("*.png"))
    if len(pngs) != EXPECTED_IMAGES:
        raise ValueError(f"variant contains {len(pngs)} PNG files, expected {EXPECTED_IMAGES}")
    for required in (
        variant / "annotations/instances_val.json",
        variant / "annotations/aitodv2_val.json",
        variant / "flir_yolo.yaml",
    ):
        if not required.exists():
            raise FileNotFoundError(required)
    ids = annotation_ids(variant / "annotations/instances_val.json")
    if ids != annotation_ids(variant / "annotations/aitodv2_val.json"):
        raise ValueError("instances_val and aitodv2_val image IDs differ")
    if ids != annotation_ids(BASELINE_GT):
        raise ValueError("derived and baseline image IDs differ")
    return manifest


def validate_baseline(path: Path, checkpoints: dict[str, Path]) -> dict:
    baseline = json.loads(path.read_text())
    if baseline.get("confidence") != CONFIDENCE or baseline.get("max_det") != MAX_DET:
        raise ValueError("baseline confidence/max_det protocol differs")
    for model in MODELS:
        checkpoint = checkpoints[model]
        if not checkpoint.exists():
            raise FileNotFoundError(checkpoint)
        expected = baseline["models"][model]["checkpoint_sha256"]
        actual = sha256(checkpoint)
        if actual != expected:
            raise ValueError(f"{model} checkpoint hash differs from baseline metrics")
    return baseline


def method_name(manifest: dict) -> str:
    if manifest["method"] != "percentile_linear":
        return str(manifest["method"])
    params = manifest["parameters"]
    low = f"{float(params['low_percentile']):g}".replace(".", "p")
    high = f"{float(params['high_percentile']):g}".replace(".", "p")
    return f"percentile_p{low.zfill(2)}_p{high.zfill(2)}"


def build_smoke_dataset(variant: Path, destination: Path, count: int) -> Path:
    if destination.exists():
        shutil.rmtree(destination)
    (destination / "images/val").mkdir(parents=True)
    (destination / "annotations").mkdir()
    (destination / "labels").mkdir()
    (destination / "yolo/images").mkdir(parents=True)
    (destination / "yolo/labels").mkdir(parents=True)
    payload = json.loads((variant / "annotations/instances_val.json").read_text())
    selected_images = sorted(payload["images"], key=lambda item: str(item["file_name"]))[:count]
    selected_ids = {item["id"] for item in selected_images}
    subset = dict(payload)
    subset["images"] = selected_images
    subset["annotations"] = [item for item in payload["annotations"] if item["image_id"] in selected_ids]
    text = json.dumps(subset, indent=2) + "\n"
    for name in ("instances_val.json", "aitodv2_val.json"):
        (destination / "annotations" / name).write_text(text)
    for item in selected_images:
        source = variant / "images/val" / item["file_name"]
        os.symlink(source, destination / "images/val" / item["file_name"])
    os.symlink((variant / "labels/val").resolve(), destination / "labels/val")
    os.symlink("../../images/val", destination / "yolo/images/val")
    os.symlink((variant / "yolo/labels/val").resolve(), destination / "yolo/labels/val")
    (destination / "flir_yolo.yaml").write_text(
        f'path: {destination}\ntrain: images/val\nval: images/val\nnc: 3\nnames:\n'
        '  0: "person"\n  1: "bike"\n  2: "car"\n'
    )
    return destination


def write_rtdetr_config(path: Path, dataset: Path) -> None:
    base = ROOT / "models/rt_detr/rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_flir.yml"
    path.write_text(
        "__include__:\n"
        f"  - {base}\n"
        "val_dataloader:\n"
        "  dataset:\n"
        f"    img_folder: {dataset / 'images/val'}\n"
        f"    ann_file: {dataset / 'annotations/instances_val.json'}\n"
    )


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT, text=True)
        code = process.wait()
        log.write(f"[{now()}] EXIT code={code}\n")
    if code:
        raise RuntimeError(f"command failed with exit code {code}: {' '.join(command)}")


def model_command(
    model: str, dataset: Path, checkpoint: Path, output: Path, gpu: int
) -> tuple[list[str], Path, Path]:
    if model == "yolov8":
        command = [
            str(ENV_ROOT / "irstd_yolov8/bin/yolo"), "detect", "val",
            f"model={checkpoint}", f"data={dataset / 'flir_yolo.yaml'}", "imgsz=640", "batch=16",
            f"device={gpu}", f"conf={CONFIDENCE}", f"max_det={MAX_DET}", "save_json=True",
            f"project={output.parent}", f"name={output.name}", "exist_ok=True",
        ]
        return command, ROOT, output / "predictions.json"
    if model == "dqdetr":
        command = [
            str(ENV_ROOT / "irstd_dqdetr/bin/python"), "main_aitod.py", "-c", "config/DQ_FLIR.py",
            "--coco_path", str(dataset), "--resume", str(checkpoint), "--output_dir", str(output),
            "--num_workers", "8", "--seed", "42", "--eval", "--options", "train_image_set=val",
        ]
        return command, ROOT / "models/dq_detr", output / "predictions/coco_predictions.json"
    config = output / "resolved_rtdetr_eval.yml"
    output.mkdir(parents=True, exist_ok=True)
    write_rtdetr_config(config, dataset)
    command = [
        str(ENV_ROOT / "irstd_rtdetr/bin/python"), "tools/train.py", "-c", str(config), "--seed", "42",
        "--output-dir", str(output), "--resume", str(checkpoint), "--test-only",
    ]
    return command, ROOT / "models/rt_detr/rtdetr_pytorch", output / "predictions/coco_predictions.json"


def evaluate_model(
    model: str, dataset: Path, ground_truth: Path, checkpoint: Path, output: Path, gpu: int, rerun: bool
) -> dict:
    completed = output / "COMPLETED"
    result_path = output / "result.json"
    if completed.exists() and result_path.exists() and not rerun:
        return json.loads(result_path.read_text())
    if output.exists():
        if not rerun:
            raise FileExistsError(f"incomplete output exists for {model}; pass --rerun: {output}")
        shutil.rmtree(output)
    output.mkdir(parents=True)
    (output / "RUNNING").write_text(now() + "\n")
    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(gpu),
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": "/tmp/irstd_mpl",
            "YOLO_CONFIG_DIR": "/tmp/irstd_ultralytics",
        }
    )
    try:
        command, cwd, raw_predictions = model_command(model, dataset, checkpoint, output, gpu)
        run_logged(command, cwd, env, output / "console.log")
        if not raw_predictions.exists():
            raise FileNotFoundError(raw_predictions)
        predictions = output / "coco_predictions_conf0001_maxdet300.json"
        prediction_count = filtered_predictions(raw_predictions, predictions, ground_truth)
        metrics_path = output / "coco_metrics.json"
        eval_command = [
            str(ENV_ROOT / "irstd_rtdetr/bin/python"), str(ROOT / "tools/evaluate_coco_small.py"),
            str(ground_truth), str(predictions), "--max-dets", str(MAX_DET), "--output", str(metrics_path),
        ]
        run_logged(eval_command, ROOT, env, output / "console.log")
        result = {
            "model": model,
            "gpu": gpu,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "input_image_count": len(annotation_ids(ground_truth)),
            "prediction_count": prediction_count,
            "predictions": str(predictions),
            "metrics": json.loads(metrics_path.read_text()),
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


def metric_columns(metrics: dict) -> dict[str, float]:
    result = {key: value for key, value in metrics.items() if key != "per_class" and isinstance(value, (int, float))}
    for name, values in metrics.get("per_class", {}).items():
        result[f"AP_{name}"] = values["AP"]
    return result


def write_summary(method_dir: Path, results: dict[str, dict], baseline: dict | None, smoke_images: int) -> dict:
    summary = {
        "created_at": now(),
        "confidence": CONFIDENCE,
        "max_det": MAX_DET,
        "smoke_images": smoke_images,
        "models": {},
    }
    rows = []
    for model, result in results.items():
        metrics = metric_columns(result["metrics"])
        baseline_metrics = metric_columns(baseline["models"][model]["metrics"]) if baseline and not smoke_images else {}
        deltas = {key: value - baseline_metrics[key] for key, value in metrics.items() if key in baseline_metrics}
        summary["models"][model] = {**result, "baseline_metrics": baseline_metrics, "delta": deltas}
        row = {"model": model, **metrics}
        row.update({f"baseline_{key}": value for key, value in baseline_metrics.items()})
        row.update({f"delta_{key}": value for key, value in deltas.items()})
        rows.append(row)
    (method_dir / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
    fields = ["model"] + sorted({key for row in rows for key in row if key != "model"})
    with (method_dir / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--baseline-run-id", default=BASELINE_RUN_ID)
    parser.add_argument("--baseline-metrics", type=Path, default=BASELINE_METRICS)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--gpus", default="6", help="comma-separated physical GPU IDs")
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--smoke-images", type=int, default=0)
    parser.add_argument("--rerun", action="store_true", help="replace selected model outputs")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    variant = args.variant.resolve()
    manifest = validate_variant(variant)
    checkpoints = checkpoint_paths(args.baseline_run_id)
    baseline = validate_baseline(args.baseline_metrics.resolve(), checkpoints)
    name = method_name(manifest)
    if args.smoke_images:
        if not 1 <= args.smoke_images <= EXPECTED_IMAGES:
            raise ValueError(f"--smoke-images must be within 1..{EXPECTED_IMAGES}")
        name += f"_smoke{args.smoke_images}"
    method_dir = ROOT / "logs/flir_raw_preprocess" / args.run_id / name
    method_dir.mkdir(parents=True, exist_ok=True)
    dataset = variant
    if args.smoke_images:
        dataset = build_smoke_dataset(variant, method_dir / "smoke_dataset", args.smoke_images)
    ground_truth = dataset / "annotations/instances_val.json"
    gpus = [int(value.strip()) for value in args.gpus.split(",") if value.strip()]
    if not gpus:
        raise ValueError("at least one GPU is required")
    if args.parallel and len(gpus) < len(args.models):
        raise ValueError("parallel mode requires one GPU ID per selected model")
    assignments = {model: gpus[index] if args.parallel else gpus[index % len(gpus)] for index, model in enumerate(args.models)}
    run_manifest = {
        "started_at": now(),
        "run_id": args.run_id,
        "variant": str(variant),
        "variant_manifest_sha256": sha256(variant / "preprocess_manifest.json"),
        "method": name,
        "models": args.models,
        "gpus": assignments,
        "parallel": args.parallel,
        "smoke_images": args.smoke_images,
        "protocol": {"input": "center letterbox 640x512 to 640x640", "confidence": CONFIDENCE, "max_det": MAX_DET},
        "note": "official val was used for best-checkpoint selection and final reporting",
    }
    (method_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
    for marker in ("COMPLETED", "PARTIAL_COMPLETED", "FAILED"):
        (method_dir / marker).unlink(missing_ok=True)
    (method_dir / "RUNNING").write_text(now() + "\n")
    results: dict[str, dict] = {}
    errors: dict[str, str] = {}
    # Preserve successful outputs when only failed models are selected for rerun.
    for model in MODELS:
        result_path = method_dir / model / "result.json"
        if model not in args.models and (method_dir / model / "COMPLETED").exists() and result_path.exists():
            results[model] = json.loads(result_path.read_text())

    def execute(model: str) -> dict:
        with PRINT_LOCK:
            print(f"[{now()}] evaluating {model} on GPU {assignments[model]}", flush=True)
        return evaluate_model(
            model, dataset, ground_truth, checkpoints[model], method_dir / model, assignments[model], args.rerun
        )

    try:
        if args.parallel:
            with ThreadPoolExecutor(max_workers=len(args.models)) as executor:
                futures = {executor.submit(execute, model): model for model in args.models}
                for future in as_completed(futures):
                    model = futures[future]
                    try:
                        results[model] = future.result()
                    except Exception as error:
                        errors[model] = f"{type(error).__name__}: {error}"
        else:
            for model in args.models:
                try:
                    results[model] = execute(model)
                except Exception as error:
                    errors[model] = f"{type(error).__name__}: {error}"
        write_summary(method_dir, results, baseline, args.smoke_images)
        if errors:
            raise RuntimeError(json.dumps(errors, ensure_ascii=False))
        marker = "COMPLETED" if set(results) == set(MODELS) else "PARTIAL_COMPLETED"
        (method_dir / marker).write_text(now() + "\n")
        print(f"Completed: {method_dir}")
    except Exception as error:
        (method_dir / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (method_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
