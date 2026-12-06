#!/usr/bin/env python3
"""Wait for matched FLIR datasets and launch the four matched-domain training runs."""

from __future__ import annotations

import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
PYTHON = ENV_ROOT / "irstd_yolov8/bin/python"
DATASETS = {
    "drce": ROOT / "datasets/FLIR_ADAS/matched/drce_loc_2023",
    "fieldscale": ROOT / "datasets/FLIR_ADAS/matched/fieldscale",
}
RUNS = (
    ("pconv_drce", 0, "tools/train_flir_yolov8_pconv.py", "flir_drce_pconv_seed42_20260720", "drce"),
    ("pconv_fieldscale", 2, "tools/train_flir_yolov8_pconv.py", "flir_fieldscale_pconv_seed42_20260720", "fieldscale"),
    ("rtdetr_drce", 3, "tools/train_flir_rtdetr_matched.py", "flir_drce_rtdetr_seed42_20260720", "drce"),
    ("rtdetr_fieldscale", 7, "tools/train_flir_rtdetr_matched.py", "flir_fieldscale_rtdetr_seed42_20260720", "fieldscale"),
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    queue_dir = ROOT / "logs/queue/flir_matched_domain_20260720"
    queue_dir.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED"):
        (queue_dir / marker).unlink(missing_ok=True)
    (queue_dir / "RUNNING").write_text(now() + "\n")
    (queue_dir / "run_manifest.json").write_text(json.dumps({
        "created_at": now(),
        "runs": [
            {"name": name, "gpu": gpu, "runner": runner, "run_id": run_id, "dataset": dataset}
            for name, gpu, runner, run_id, dataset in RUNS
        ],
        "policy": "four matched-domain runs in parallel after both datasets validate",
    }, indent=2) + "\n")
    print(f"[{now()}] waiting for DRCE-LOC and Fieldscale matched datasets", flush=True)
    while not all((dataset / "matched_manifest.json").exists() for dataset in DATASETS.values()):
        generation_running = subprocess.run(
            ["pgrep", "-f", "[p]repare_flir_matched_variant.py"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        ).returncode == 0
        if not generation_running:
            missing = [str(path) for path in DATASETS.values() if not (path / "matched_manifest.json").exists()]
            (queue_dir / "FAILED").write_text(f"{now()} generation stopped; missing={missing}\n")
            (queue_dir / "RUNNING").unlink(missing_ok=True)
            raise RuntimeError(f"matched dataset generation stopped before completion: {missing}")
        time.sleep(30)

    for name, dataset in DATASETS.items():
        manifest = json.loads((dataset / "matched_manifest.json").read_text())
        if manifest.get("train_image_count") != 10742 or manifest.get("val_image_count") != 1144:
            raise ValueError(f"{name} matched dataset count validation failed")
    print(f"[{now()}] both datasets validated; launching four training runs", flush=True)

    processes = {}
    try:
        for name, gpu, runner, run_id, dataset_key in RUNS:
            dataset = DATASETS[dataset_key]
            if "pconv" in name:
                command = [
                    str(PYTHON), "-u", str(ROOT / runner), "--run-id", run_id,
                    "--gpu", str(gpu), "--data-config", str(dataset / "flir_yolo.yaml"),
                ]
            else:
                command = [
                    str(PYTHON), "-u", str(ROOT / runner), "--run-id", run_id,
                    "--gpu", str(gpu), "--dataset", str(dataset),
                ]
            log = (queue_dir / f"{name}.log").open("a", buffering=1)
            log.write(f"[{now()}] START {' '.join(command)}\n")
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            processes[name] = (process, log)
            print(f"[{now()}] {name} started on GPU {gpu}, pid={process.pid}", flush=True)

        failures = {}
        for name, (process, log) in processes.items():
            code = process.wait()
            log.write(f"[{now()}] EXIT code={code}\n")
            log.close()
            print(f"[{now()}] {name} exit={code}", flush=True)
            if code:
                failures[name] = code
        if failures:
            raise RuntimeError(json.dumps(failures))
        (queue_dir / "COMPLETED").write_text(now() + "\n")
    except Exception as error:
        (queue_dir / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (queue_dir / "RUNNING").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
