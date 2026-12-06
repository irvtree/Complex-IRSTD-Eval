#!/usr/bin/env python3
"""Run the FLIR baselines sequentially or in parallel with durable monitoring."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODELS = ("yolov8", "dqdetr", "rtdetr")
EPOCHS = {"yolov8": 100, "dqdetr": 24, "rtdetr": 72}
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def git_state(path: Path) -> dict:
    def run(*args: str) -> str:
        result = subprocess.run(
            ["git", "-C", str(path), *args],
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        return result.stdout.strip()

    return {
        "commit": run("rev-parse", "HEAD"),
        "status": run("status", "--short"),
    }


def dataset_summary() -> dict:
    report = ROOT / "datasets/FLIR_ADAS/processed/validation_report.json"
    return json.loads(report.read_text())


def build_command(model: str, run_dir: Path, resume: bool, gpu: int) -> tuple[list[str], Path]:
    if model == "yolov8":
        last = run_dir / "weights/last.pt"
        if resume and last.exists():
            command = [
                str(ENV_ROOT / "irstd_yolov8/bin/yolo"),
                "detect",
                "train",
                "resume",
                f"model={last}",
                f"device={gpu}",
            ]
        else:
            command = [
                str(ENV_ROOT / "irstd_yolov8/bin/yolo"),
                "detect",
                "train",
                f"model={ROOT / 'weights/yolov8s.pt'}",
                f"data={ROOT / 'datasets/FLIR_ADAS/processed/flir_yolo.yaml'}",
                "imgsz=640",
                "epochs=100",
                "batch=16",
                "seed=42",
                # Ultralytics rewrites CUDA_VISIBLE_DEVICES from this value, so
                # this must be the physical GPU index rather than visible device 0.
                f"device={gpu}",
                "workers=8",
                "hsv_h=0",
                "hsv_s=0",
                "save_period=1",
                "max_det=300",
                f"project={run_dir.parent}",
                f"name={run_dir.name}",
                "exist_ok=True",
            ]
        return command, ROOT

    if model == "dqdetr":
        command = [
            str(ENV_ROOT / "irstd_dqdetr/bin/python"),
            "main_aitod.py",
            "-c",
            "config/DQ_FLIR.py",
            "--coco_path",
            "../../datasets/FLIR_ADAS/processed",
            "--pretrain_model_path",
            "../../weights/dqdetr_best305.pth",
            "--finetune_ignore",
            "class_embed",
            "label_enc",
            "--output_dir",
            str(run_dir),
            "--num_workers",
            "8",
            "--seed",
            "42",
            "--save_log",
        ]
        return command, ROOT / "models/dq_detr"

    checkpoint = run_dir / "checkpoint.pth"
    command = [
        str(ENV_ROOT / "irstd_rtdetr/bin/python"),
        "tools/train.py",
        "-c",
        "configs/rtdetr/rtdetr_r18vd_flir.yml",
        "--seed",
        "42",
        "--output-dir",
        str(run_dir),
    ]
    if resume and checkpoint.exists():
        command.extend(["-r", str(checkpoint)])
    else:
        command.extend(["-t", "../../../weights/rtdetr_r18vd_coco.pth"])
    return command, ROOT / "models/rt_detr/rtdetr_pytorch"


def expected_artifacts(model: str, run_dir: Path) -> tuple[int, int]:
    if model == "yolov8":
        checkpoints = len(list((run_dir / "weights").glob("epoch*.pt")))
        metrics = max(0, len((run_dir / "results.csv").read_text().splitlines()) - 1) if (run_dir / "results.csv").exists() else 0
    else:
        checkpoints = len(list(run_dir.glob("checkpoint[0-9][0-9][0-9][0-9].pth")))
        metrics = len((run_dir / "log.txt").read_text().splitlines()) if (run_dir / "log.txt").exists() else 0
    return checkpoints, metrics


def run_model(model: str, run_id: str, gpu: int, resume: bool, min_free_gb: int) -> None:
    run_dir = ROOT / "logs" / model / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "predictions").mkdir(exist_ok=True)
    command, cwd = build_command(model, run_dir, resume, gpu)
    config_file = {
        "yolov8": ROOT / "datasets/FLIR_ADAS/processed/flir_yolo.yaml",
        "dqdetr": ROOT / "models/dq_detr/config/DQ_FLIR.py",
        "rtdetr": ROOT / "models/rt_detr/rtdetr_pytorch/configs/rtdetr/rtdetr_r18vd_flir.yml",
    }[model]
    shutil.copy2(config_file, run_dir / f"resolved_config{config_file.suffix}")

    weight_file = {
        "yolov8": ROOT / "weights/yolov8s.pt",
        "dqdetr": ROOT / "weights/dqdetr_best305.pth",
        "rtdetr": ROOT / "weights/rtdetr_r18vd_coco.pth",
    }[model]
    source_dir = {
        "yolov8": ROOT / "models/yolov8",
        "dqdetr": ROOT / "models/dq_detr",
        "rtdetr": ROOT / "models/rt_detr/rtdetr_pytorch",
    }[model]
    manifest = {
        "model": model,
        "run_id": run_id,
        "started_at": now(),
        "gpu": gpu,
        "seed": 42,
        "epochs": EPOCHS[model],
        "command": command,
        "cwd": str(cwd),
        "resume": resume,
        "pretrained_weight": str(weight_file),
        "pretrained_sha256": sha256(weight_file),
        "source": git_state(source_dir),
        "dataset": dataset_summary(),
        "protocol": {
            "input": "center letterbox 640x512 to 640x640",
            "validation": "official val is used for selection and final reporting",
            "max_det": 300,
            "confidence": 0.001,
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for marker in ("COMPLETED", "FAILED"):
        (run_dir / marker).unlink(missing_ok=True)
    (run_dir / "RUNNING").write_text(now() + "\n")

    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(gpu),
        "PYTHONUNBUFFERED": "1",
        "MPLCONFIGDIR": "/tmp/irstd_mpl",
        "YOLO_CONFIG_DIR": "/tmp/irstd_ultralytics",
    })
    log_path = run_dir / "console.log"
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
        output_queue: queue.Queue[str | None] = queue.Queue()

        def reader() -> None:
            assert process.stdout is not None
            for line in process.stdout:
                output_queue.put(line)
            output_queue.put(None)

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        last_output = time.monotonic()
        last_warning = 0.0
        last_gpu_check = 0.0
        last_gpu_active = time.monotonic()
        artifact_mismatch_since: float | None = None
        monitor_error: str | None = None
        reader_done = False
        while process.poll() is None or not reader_done:
            try:
                line = output_queue.get(timeout=30)
                if line is None:
                    reader_done = True
                else:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    log.write(line)
                    last_output = time.monotonic()
                    if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", line, flags=re.IGNORECASE):
                        monitor_error = f"non-finite value in console output: {line.strip()}"
            except queue.Empty:
                pass

            free_gb = shutil.disk_usage(ROOT).free / 1024**3
            if free_gb < min_free_gb:
                monitor_error = f"disk free {free_gb:.1f} GB below {min_free_gb} GB"

            monitor_now = time.monotonic()
            if monitor_now - last_gpu_check >= 60:
                gpu_result = subprocess.run(
                    [
                        "nvidia-smi",
                        f"--id={gpu}",
                        "--query-gpu=utilization.gpu",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
                try:
                    utilization = int(gpu_result.stdout.strip().splitlines()[0])
                except (IndexError, ValueError):
                    utilization = -1
                if utilization > 0:
                    last_gpu_active = monitor_now
                elif utilization == 0 and monitor_now - last_gpu_active > 900:
                    monitor_error = f"GPU {gpu} utilization stayed at zero for 15 minutes"
                last_gpu_check = monitor_now

                checkpoints, metrics = expected_artifacts(model, run_dir)
                # The training loops save a checkpoint before running validation
                # and append metrics only after validation completes. A one-file
                # lead is therefore the expected in-flight state.
                if checkpoints <= metrics + 1:
                    artifact_mismatch_since = None
                elif artifact_mismatch_since is None:
                    artifact_mismatch_since = monitor_now
                elif monitor_now - artifact_mismatch_since > 300:
                    monitor_error = (
                        f"more than one checkpoint lacks metrics for 5 minutes "
                        f"(checkpoints={checkpoints}, metrics={metrics})"
                    )

            if monitor_error is not None and process.poll() is None:
                log.write(f"[{now()}] ERROR {monitor_error}\n")
                process.terminate()
            silent_for = time.monotonic() - last_output
            if silent_for > 900 and time.monotonic() - last_warning > 900:
                log.write(f"[{now()}] WARNING no console output for {silent_for:.0f} seconds\n")
                last_warning = time.monotonic()

        return_code = process.wait()
        log.write(f"[{now()}] EXIT code={return_code}\n")

    (run_dir / "RUNNING").unlink(missing_ok=True)
    checkpoints, metrics = expected_artifacts(model, run_dir)
    result = {
        "finished_at": now(),
        "exit_code": return_code,
        "checkpoints": checkpoints,
        "metric_epochs": metrics,
        "expected_epochs": EPOCHS[model],
        "monitor_error": monitor_error,
    }
    if return_code == 0 and checkpoints >= EPOCHS[model] and metrics >= EPOCHS[model]:
        (run_dir / "COMPLETED").write_text(json.dumps(result, indent=2) + "\n")
        return

    (run_dir / "FAILED").write_text(json.dumps(result, indent=2) + "\n")
    raise RuntimeError(f"{model} failed artifact validation: {result}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, default=6)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--start-model", choices=MODELS, default="yolov8")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--parallel-gpus",
        help="comma-separated physical GPUs; runs the selected models concurrently",
    )
    parser.add_argument("--min-free-gb", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    start = MODELS.index(args.start_model)
    queue_dir = ROOT / "logs/queue" / args.run_id
    queue_dir.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED"):
        (queue_dir / marker).unlink(missing_ok=True)
    (queue_dir / "RUNNING").write_text(now() + "\n")
    try:
        selected_models = MODELS[start:]
        if args.parallel_gpus:
            selected_gpus = [int(value.strip()) for value in args.parallel_gpus.split(",")]
            if len(selected_gpus) != len(selected_models):
                raise ValueError(
                    f"parallel GPU count ({len(selected_gpus)}) must match model count ({len(selected_models)})"
                )
            failures = []
            with ThreadPoolExecutor(max_workers=len(selected_models)) as executor:
                futures = {
                    executor.submit(
                        run_model, model, args.run_id, gpu, args.resume, args.min_free_gb
                    ): (model, gpu)
                    for model, gpu in zip(selected_models, selected_gpus)
                }
                for future in as_completed(futures):
                    model, gpu = futures[future]
                    try:
                        future.result()
                    except Exception as error:
                        failures.append(f"{model}@GPU{gpu}: {type(error).__name__}: {error}")
            if failures:
                raise RuntimeError("; ".join(failures))
        else:
            for model in selected_models:
                run_model(model, args.run_id, args.gpu, args.resume, args.min_free_gb)
    except Exception as error:
        (queue_dir / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    else:
        (queue_dir / "COMPLETED").write_text(now() + "\n")
    finally:
        (queue_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
