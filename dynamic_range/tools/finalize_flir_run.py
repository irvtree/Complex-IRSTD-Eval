#!/usr/bin/env python3
"""Wait for a FLIR queue, evaluate every best checkpoint, and emit unified COCO metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
GROUND_TRUTH = ROOT / "data/FLIR_ADAS/processed/annotations/instances_val.json"


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def wait_for_training(run_id: str, interval: int) -> Path:
    queue_dir = ROOT / "logs/queue" / run_id
    while True:
        if (queue_dir / "COMPLETED").exists():
            return queue_dir
        if (queue_dir / "FAILED").exists():
            raise RuntimeError((queue_dir / "FAILED").read_text().strip())
        time.sleep(interval)


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
        )
        return_code = process.wait()
        log.write(f"[{now()}] EXIT code={return_code}\n")
    if return_code:
        raise RuntimeError(f"command failed with exit code {return_code}: {' '.join(command)}")


def coco_image_id_lookup(ground_truth: Path) -> tuple[set[object], dict[str, object]]:
    payload = json.loads(ground_truth.read_text())
    valid_ids: set[object] = set()
    aliases: dict[str, object] = {}

    for image in payload["images"]:
        image_id = image["id"]
        valid_ids.add(image_id)
        file_name = Path(image["file_name"])
        for alias in (str(image_id), image["file_name"], file_name.name, file_name.stem):
            previous = aliases.setdefault(alias, image_id)
            if previous != image_id:
                raise ValueError(
                    f"ambiguous COCO image alias {alias!r}: {previous!r} and {image_id!r}"
                )
    return valid_ids, aliases


def filtered_predictions(source: Path, destination: Path, ground_truth: Path) -> int:
    predictions = json.loads(source.read_text())
    valid_ids, aliases = coco_image_id_lookup(ground_truth)
    grouped: dict[object, list[dict]] = defaultdict(list)
    unknown_ids: set[object] = set()
    for prediction in predictions:
        if float(prediction.get("score", 0.0)) < 0.001:
            continue
        source_id = prediction["image_id"]
        if source_id in valid_ids:
            image_id = source_id
        else:
            image_id = aliases.get(str(source_id))
        if image_id is None:
            unknown_ids.add(source_id)
            continue
        normalized = dict(prediction)
        normalized["image_id"] = image_id
        grouped[image_id].append(normalized)
    if unknown_ids:
        examples = sorted(map(str, unknown_ids))[:5]
        raise ValueError(
            f"{len(unknown_ids)} prediction image IDs do not exist in {ground_truth}: {examples}"
        )
    selected = []
    for image_predictions in grouped.values():
        image_predictions.sort(key=lambda item: float(item["score"]), reverse=True)
        selected.extend(image_predictions[:300])
    destination.write_text(json.dumps(selected) + "\n")
    return len(selected)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--poll-seconds", type=int, default=60)
    parser.add_argument("--reuse-predictions", nargs="*", choices=("yolov8", "dqdetr", "rtdetr"), default=[])
    args = parser.parse_args()

    queue_dir = ROOT / "logs/queue" / args.run_id
    queue_dir.mkdir(parents=True, exist_ok=True)
    for marker in ("FINALIZED", "FINALIZATION_FAILED"):
        (queue_dir / marker).unlink(missing_ok=True)
    (queue_dir / "FINALIZATION_WAITING").write_text(now() + "\n")

    env = os.environ.copy()
    env.update(
        {
            "CUDA_VISIBLE_DEVICES": str(args.gpu),
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": "/tmp/irstd_mpl",
            "YOLO_CONFIG_DIR": "/tmp/irstd_ultralytics",
        }
    )

    try:
        wait_for_training(args.run_id, args.poll_seconds)
        (queue_dir / "FINALIZATION_WAITING").unlink(missing_ok=True)
        (queue_dir / "FINALIZATION_RUNNING").write_text(now() + "\n")
        summary = {"run_id": args.run_id, "started_at": now(), "confidence": 0.001, "max_det": 300, "models": {}}

        for model in ("yolov8", "dqdetr", "rtdetr"):
            run_dir = ROOT / "logs" / model / args.run_id
            eval_dir = run_dir / "predictions" / "best_eval"
            eval_dir.mkdir(parents=True, exist_ok=True)
            log_path = eval_dir / "console.log"

            if model == "yolov8":
                checkpoint = run_dir / "weights/best.pt"
                command = [
                    str(ENV_ROOT / "irstd_yolov8/bin/yolo"), "detect", "val",
                    f"model={checkpoint}",
                    f"data={ROOT / 'data/FLIR_ADAS/processed/flir_yolo.yaml'}",
                    "imgsz=640", "batch=16", f"device={args.gpu}", "conf=0.001", "max_det=300",
                    "save_json=True", f"project={run_dir / 'predictions'}", "name=best_eval", "exist_ok=True",
                ]
                cwd = ROOT
                raw_predictions = eval_dir / "predictions.json"
            elif model == "dqdetr":
                checkpoint = run_dir / "checkpoint_best.pth"
                command = [
                    str(ENV_ROOT / "irstd_dqdetr/bin/python"), "main_aitod.py", "-c", "config/DQ_FLIR.py",
                    "--coco_path", "../../data/FLIR_ADAS/processed", "--resume", str(checkpoint),
                    "--output_dir", str(eval_dir), "--num_workers", "8", "--seed", "42", "--eval",
                ]
                cwd = ROOT / "models/dq_detr"
                raw_predictions = eval_dir / "predictions/coco_predictions.json"
            else:
                checkpoint = run_dir / "checkpoint_best.pth"
                command = [
                    str(ENV_ROOT / "irstd_rtdetr/bin/python"), "tools/train.py", "-c",
                    "configs/rtdetr/rtdetr_r18vd_flir.yml", "--seed", "42", "--output-dir", str(eval_dir),
                    "--resume", str(checkpoint), "--test-only",
                ]
                cwd = ROOT / "models/rt_detr/rtdetr_pytorch"
                raw_predictions = eval_dir / "predictions/coco_predictions.json"

            if not checkpoint.exists():
                raise FileNotFoundError(checkpoint)
            if model not in args.reuse_predictions:
                run_logged(command, cwd, env, log_path)
            else:
                with log_path.open("a") as log:
                    log.write(f"[{now()}] REUSE existing predictions from {raw_predictions}\n")
            if not raw_predictions.exists():
                raise FileNotFoundError(raw_predictions)
            predictions = eval_dir / "coco_predictions_conf0001_maxdet300.json"
            prediction_count = filtered_predictions(raw_predictions, predictions, GROUND_TRUTH)
            metrics_path = eval_dir / "coco_metrics.json"
            eval_command = [
                str(ENV_ROOT / "irstd_rtdetr/bin/python"), str(ROOT / "dynamic_range/tools/evaluate_coco_small.py"),
                str(GROUND_TRUTH), str(predictions), "--max-dets", "300", "--output", str(metrics_path),
            ]
            run_logged(eval_command, ROOT, env, log_path)
            summary["models"][model] = {
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": sha256(checkpoint),
                "predictions": str(predictions),
                "prediction_count": prediction_count,
                "metrics": json.loads(metrics_path.read_text()),
            }

        summary["finished_at"] = now()
        (queue_dir / "final_metrics.json").write_text(json.dumps(summary, indent=2, allow_nan=True) + "\n")
        (queue_dir / "FINALIZED").write_text(now() + "\n")
    except Exception as error:
        (queue_dir / "FINALIZATION_FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (queue_dir / "FINALIZATION_WAITING").unlink(missing_ok=True)
        (queue_dir / "FINALIZATION_RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
