#!/usr/bin/env python3
"""Train and uniformly evaluate YOLOv8-s with shallow Pinwheel PConv layers on FLIR v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from datetime import datetime
from pathlib import Path

from finalize_flir_run import filtered_predictions


ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
SOURCE = ROOT / "models/yolov8_pconv"
MODEL_CONFIG = ROOT / "dynamic_range/configs/yolov8s-pconv.yaml"
DATA_CONFIG = ROOT / "data/FLIR_ADAS/processed/flir_yolo.yaml"
PRETRAINED = ROOT / "weights/yolov8s.pt"
EPOCHS = 100


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(path: Path) -> dict[str, str]:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(path), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "status": run("status", "--short")}


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        monitor_error = None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", line, flags=re.IGNORECASE):
                monitor_error = f"non-finite value in output: {line.strip()}"
                process.terminate()
                break
            free_gb = shutil.disk_usage(ROOT).free / 1024**3
            if free_gb < 100:
                monitor_error = f"disk free {free_gb:.1f} GiB is below 100 GiB"
                process.terminate()
                break
        return_code = process.wait()
        if monitor_error:
            log.write(f"[{now()}] ERROR {monitor_error}\n")
        log.write(f"[{now()}] EXIT code={return_code}\n")
    if return_code or monitor_error:
        raise RuntimeError(monitor_error or f"command failed with exit code {return_code}")


def training_artifacts(run_dir: Path) -> tuple[int, int]:
    checkpoints = len(list((run_dir / "weights").glob("epoch*.pt")))
    results = run_dir / "results.csv"
    metric_epochs = max(0, len(results.read_text().splitlines()) - 1) if results.exists() else 0
    return checkpoints, metric_epochs


def evaluate(
    run_dir: Path, gpu: int, env: dict[str, str], data_config: Path, ground_truth: Path
) -> dict:
    eval_dir = run_dir / "predictions/best_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    console = eval_dir / "console.log"
    command = [
        str(ENV_ROOT / "irstd_yolov8/bin/yolo"),
        "detect",
        "val",
        f"model={run_dir / 'weights/best.pt'}",
        f"data={data_config}",
        "imgsz=640",
        "batch=16",
        f"device={gpu}",
        "conf=0.001",
        "max_det=300",
        "save_json=True",
        f"project={run_dir / 'predictions'}",
        "name=best_eval",
        "exist_ok=True",
    ]
    run_logged(command, ROOT, env, console)
    raw_predictions = eval_dir / "predictions.json"
    predictions = eval_dir / "coco_predictions_conf0001_maxdet300.json"
    prediction_count = filtered_predictions(raw_predictions, predictions, ground_truth)
    metrics_path = eval_dir / "coco_metrics.json"
    run_logged(
        [
            str(ENV_ROOT / "irstd_rtdetr/bin/python"),
            str(ROOT / "dynamic_range/tools/evaluate_coco_small.py"),
            str(ground_truth),
            str(predictions),
            "--max-dets",
            "300",
            "--output",
            str(metrics_path),
        ],
        ROOT,
        env,
        console,
    )
    return {"prediction_count": prediction_count, "metrics": json.loads(metrics_path.read_text())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--data-config", type=Path, default=DATA_CONFIG)
    args = parser.parse_args()
    data_config = args.data_config.resolve()
    ground_truth = data_config.parent / "annotations/instances_val.json"
    if not data_config.exists() or not ground_truth.exists():
        raise FileNotFoundError(f"matched data config or validation annotations missing: {data_config}")

    run_dir = ROOT / "logs/yolov8_pconv" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED", "FINALIZED"):
        (run_dir / marker).unlink(missing_ok=True)
    (run_dir / "RUNNING").write_text(now() + "\n")

    last = run_dir / "weights/last.pt"
    if args.resume and last.exists():
        command = [
            str(ENV_ROOT / "irstd_yolov8/bin/yolo"),
            "detect",
            "train",
            "resume",
            f"model={last}",
            f"device={args.gpu}",
        ]
    else:
        command = [
            str(ENV_ROOT / "irstd_yolov8/bin/yolo"),
            "detect",
            "train",
            f"model={MODEL_CONFIG}",
            f"pretrained={PRETRAINED}",
            f"data={data_config}",
            "imgsz=640",
            f"epochs={EPOCHS}",
            "batch=16",
            "seed=42",
            f"device={args.gpu}",
            "workers=8",
            "hsv_h=0",
            "hsv_s=0",
            "save_period=1",
            "max_det=300",
            f"project={run_dir.parent}",
            f"name={run_dir.name}",
            "exist_ok=True",
        ]

    env = os.environ.copy()
    env.update(
        {
            "PYTHONPATH": str(SOURCE),
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": "/tmp/irstd_mpl",
            "YOLO_CONFIG_DIR": "/tmp/irstd_ultralytics",
        }
    )
    matched_manifest = data_config.parent / "matched_manifest.json"
    validation_report = ROOT / "data/FLIR_ADAS/processed/validation_report.json"
    manifest = {
        "model": "yolov8s_pconv",
        "pconv": {
            "type": "Pinwheel-shaped Convolution",
            "replacements": ["backbone layer 0: PConv(k=4,s=2)", "backbone layer 1: PConv(k=3,s=2)"],
            "detection_head": "unchanged P3-P5",
        },
        "run_id": args.run_id,
        "started_at": now(),
        "gpu": args.gpu,
        "seed": 42,
        "epochs": EPOCHS,
        "batch": 16,
        "input": "640x640 letterbox",
        "command": command,
        "resume": args.resume,
        "pretrained_weight": str(PRETRAINED),
        "pretrained_sha256": sha256(PRETRAINED),
        "source": git_state(SOURCE),
        "dataset": json.loads((matched_manifest if matched_manifest.exists() else validation_report).read_text()),
        "final_evaluation": {"confidence": 0.001, "max_det": 300},
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    shutil.copy2(MODEL_CONFIG, run_dir / "resolved_model.yaml")
    shutil.copy2(data_config, run_dir / "resolved_data.yaml")

    try:
        run_logged(command, ROOT, env, run_dir / "console.log")
        checkpoints, metric_epochs = training_artifacts(run_dir)
        if checkpoints < EPOCHS or metric_epochs < EPOCHS:
            raise RuntimeError(
                f"incomplete artifacts: checkpoints={checkpoints}, metrics={metric_epochs}, expected={EPOCHS}"
            )
        result = evaluate(run_dir, args.gpu, env, data_config, ground_truth)
        (run_dir / "final_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        (run_dir / "FINALIZED").write_text(now() + "\n")
        (run_dir / "COMPLETED").write_text(
            json.dumps(
                {
                    "finished_at": now(),
                    "checkpoints": checkpoints,
                    "metric_epochs": metric_epochs,
                    "final_metrics": result,
                },
                indent=2,
            )
            + "\n"
        )
    except Exception as error:
        (run_dir / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (run_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
