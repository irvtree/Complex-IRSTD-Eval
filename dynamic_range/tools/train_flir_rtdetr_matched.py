#!/usr/bin/env python3
"""Train and uniformly evaluate RT-DETR-R18 on a matched FLIR preprocessing variant."""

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
SOURCE = ROOT / "models/rt_detr/rtdetr_pytorch"
BASE_CONFIG = SOURCE / "configs/rtdetr/rtdetr_r18vd_flir.yml"
PRETRAINED = ROOT / "weights/rtdetr_r18vd_coco.pth"
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
PYTHON = ENV_ROOT / "irstd_rtdetr/bin/python"
EPOCHS = 72


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_config(path: Path, dataset: Path) -> None:
    path.write_text(
        f"__include__:\n  - {BASE_CONFIG}\n"
        "train_dataloader:\n  dataset:\n"
        f"    img_folder: {dataset / 'images/train'}\n"
        f"    ann_file: {dataset / 'annotations/instances_train.json'}\n"
        "val_dataloader:\n  dataset:\n"
        f"    img_folder: {dataset / 'images/val'}\n"
        f"    ann_file: {dataset / 'annotations/instances_val.json'}\n"
    )


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    monitor_error = None
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", line, flags=re.IGNORECASE):
                monitor_error = f"non-finite value in output: {line.strip()}"
                process.terminate()
                break
            if shutil.disk_usage(ROOT).free / 1024**3 < 100:
                monitor_error = "disk free space fell below 100 GiB"
                process.terminate()
                break
        code = process.wait()
        if monitor_error:
            log.write(f"[{now()}] ERROR {monitor_error}\n")
        log.write(f"[{now()}] EXIT code={code}\n")
    if code or monitor_error:
        raise RuntimeError(monitor_error or f"command failed with exit code {code}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dataset = args.dataset.resolve()
    manifest_path = dataset / "matched_manifest.json"
    ground_truth = dataset / "annotations/instances_val.json"
    for required in (manifest_path, ground_truth, dataset / "images/train", dataset / "images/val"):
        if not required.exists():
            raise FileNotFoundError(required)
    run_dir = ROOT / "logs/rtdetr_matched" / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    config = run_dir / "resolved_config.yml"
    write_config(config, dataset)
    for marker in ("COMPLETED", "FAILED", "FINALIZED"):
        (run_dir / marker).unlink(missing_ok=True)
    (run_dir / "RUNNING").write_text(now() + "\n")
    command = [
        str(PYTHON), "tools/train.py", "-c", str(config), "--seed", "42",
        "--output-dir", str(run_dir),
    ]
    checkpoint = run_dir / "checkpoint.pth"
    if args.resume and checkpoint.exists():
        command.extend(["--resume", str(checkpoint)])
    else:
        command.extend(["--tuning", str(PRETRAINED)])
    env = os.environ.copy()
    env.update({
        "CUDA_VISIBLE_DEVICES": str(args.gpu), "PYTHONUNBUFFERED": "1",
        "MPLCONFIGDIR": "/tmp/irstd_mpl",
    })
    run_manifest = {
        "model": "rtdetr_r18", "run_id": args.run_id, "started_at": now(),
        "gpu": args.gpu, "seed": 42, "epochs": EPOCHS, "batch": 4,
        "input": "center letterbox 640x512 to 640x640",
        "dataset": str(dataset), "dataset_manifest_sha256": sha256(manifest_path),
        "pretrained": str(PRETRAINED), "pretrained_sha256": sha256(PRETRAINED),
        "command": command, "resume": args.resume,
        "protocol": {"confidence": 0.001, "max_det": 300},
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")

    try:
        run_logged(command, SOURCE, env, run_dir / "console.log")
        checkpoints = len(list(run_dir.glob("checkpoint[0-9][0-9][0-9][0-9].pth")))
        metric_epochs = len((run_dir / "log.txt").read_text().splitlines()) if (run_dir / "log.txt").exists() else 0
        best = run_dir / "checkpoint_best.pth"
        if checkpoints < EPOCHS or metric_epochs < EPOCHS or not best.exists():
            raise RuntimeError(
                f"incomplete training artifacts: checkpoints={checkpoints}, metrics={metric_epochs}, best={best.exists()}"
            )
        eval_dir = run_dir / "predictions/best_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        eval_command = [
            str(PYTHON), "tools/train.py", "-c", str(config), "--seed", "42",
            "--output-dir", str(eval_dir), "--resume", str(best), "--test-only",
        ]
        run_logged(eval_command, SOURCE, env, eval_dir / "console.log")
        raw_predictions = eval_dir / "predictions/coco_predictions.json"
        predictions = eval_dir / "coco_predictions_conf0001_maxdet300.json"
        prediction_count = filtered_predictions(raw_predictions, predictions, ground_truth)
        metrics_path = eval_dir / "coco_metrics.json"
        run_logged([
            str(PYTHON), str(ROOT / "dynamic_range/tools/evaluate_coco_small.py"), str(ground_truth),
            str(predictions), "--max-dets", "300", "--output", str(metrics_path),
        ], ROOT, env, eval_dir / "console.log")
        final = {"prediction_count": prediction_count, "metrics": json.loads(metrics_path.read_text())}
        (run_dir / "final_metrics.json").write_text(json.dumps(final, indent=2) + "\n")
        (run_dir / "FINALIZED").write_text(now() + "\n")
        (run_dir / "COMPLETED").write_text(json.dumps({
            "finished_at": now(), "checkpoints": checkpoints, "metric_epochs": metric_epochs,
            "final_metrics": final,
        }, indent=2) + "\n")
    except Exception as error:
        (run_dir / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (run_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
