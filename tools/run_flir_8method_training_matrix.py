#!/usr/bin/env python3
"""Build missing matched FLIR variants and complete the 8x2 detector matrix."""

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
QUEUE_DIR = ROOT / "logs/queue/flir_8method_matrix_20260731"
GPUS = (0, 4, 5, 7)
MAX_RUNS_PER_GPU = 3
EXPECTED_TRAIN = 10742
EXPECTED_VAL = 1144

# label, preprocessing implementation, matched dataset directory
METHODS = (
    ("minmax", "minmax_linear", "minmax_linear"),
    ("p01p99", "percentile_linear", "percentile_p01_p99"),
    ("gamma05", "gamma", "gamma_exp05"),
    ("clahe", "clahe", "clahe_clip2_tile8"),
    ("guided_dde", "guided_filter_dde", "guided_filter_dde"),
    ("gradient_domain", "gradient_domain_zhang2014", "gradient_domain_zhang2014"),
    ("drce", "drce_loc_2023", "drce_loc_2023"),
    ("fieldscale", "fieldscale", "fieldscale"),
)

EXISTING_RUNS = {
    ("drce", "pconv"): ROOT / "logs/yolov8_pconv/flir_drce_pconv_seed42_20260720",
    ("drce", "rtdetr"): ROOT / "logs/rtdetr_matched/flir_drce_rtdetr_seed42_20260720",
    ("fieldscale", "pconv"): ROOT / "logs/yolov8_pconv/flir_fieldscale_pconv_seed42_20260720",
    ("fieldscale", "rtdetr"): ROOT / "logs/rtdetr_matched/flir_fieldscale_rtdetr_seed42_20260720",
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def write_json(path: Path, payload: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def valid_dataset(path: Path) -> bool:
    manifest_path = path / "matched_manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("train_image_count") == EXPECTED_TRAIN
        and manifest.get("val_image_count") == EXPECTED_VAL
        and (path / "images/train").is_dir()
        and (path / "images/val").exists()
        and (path / "annotations/instances_train.json").is_file()
        and (path / "annotations/instances_val.json").is_file()
        and (path / "flir_yolo.yaml").is_file()
    )


def run_dir(label: str, model: str) -> Path:
    if (label, model) in EXISTING_RUNS:
        return EXISTING_RUNS[(label, model)]
    if model == "pconv":
        return ROOT / f"logs/yolov8_pconv/flir_{label}_pconv_seed42_20260731"
    return ROOT / f"logs/rtdetr_matched/flir_{label}_rtdetr_seed42_20260731"


def completed(label: str, model: str) -> bool:
    directory = run_dir(label, model)
    return (directory / "COMPLETED").is_file() and (directory / "FINALIZED").is_file()


def running(label: str, model: str) -> bool:
    directory = run_dir(label, model)
    if not (directory / "RUNNING").is_file():
        return False
    result = subprocess.run(
        ["pgrep", "-af", directory.name],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0 and bool(result.stdout.strip())


def recorded_gpu(label: str, model: str) -> int:
    manifest = json.loads((run_dir(label, model) / "run_manifest.json").read_text())
    gpu = int(manifest["gpu"])
    if gpu not in GPUS:
        raise ValueError(f"running job {label}:{model} uses unexpected GPU {gpu}")
    return gpu


def training_command(label: str, model: str, dataset: Path, gpu: int) -> list[str]:
    directory = run_dir(label, model)
    if model == "pconv":
        command = [
            str(PYTHON),
            "-u",
            str(ROOT / "tools/train_flir_yolov8_pconv.py"),
            "--run-id",
            directory.name,
            "--gpu",
            str(gpu),
            "--data-config",
            str(dataset / "flir_yolo.yaml"),
        ]
        if (directory / "weights/last.pt").is_file():
            command.append("--resume")
        return command
    command = [
        str(PYTHON),
        "-u",
        str(ROOT / "tools/train_flir_rtdetr_matched.py"),
        "--run-id",
        directory.name,
        "--gpu",
        str(gpu),
        "--dataset",
        str(dataset),
    ]
    if (directory / "checkpoint.pth").is_file():
        command.append("--resume")
    return command


def main() -> None:
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED"):
        (QUEUE_DIR / marker).unlink(missing_ok=True)
    (QUEUE_DIR / "RUNNING").write_text(now() + "\n")

    datasets = {
        label: ROOT / "datasets/FLIR_ADAS/matched" / dataset_name
        for label, _, dataset_name in METHODS
    }
    generators: dict[str, tuple[subprocess.Popen, object]] = {}
    generation_failures: dict[str, int] = {}
    for label, preprocess_method, _ in METHODS:
        dataset = datasets[label]
        if valid_dataset(dataset):
            continue
        log = (QUEUE_DIR / f"generate_{label}.log").open("a", buffering=1)
        command = [
            str(PYTHON),
            "-u",
            str(ROOT / "tools/prepare_flir_matched_variant.py"),
            "--method",
            preprocess_method,
            "--output-root",
            str(dataset),
        ]
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
        )
        generators[label] = (process, log)

    pending = [
        (label, model)
        for label, _, _ in METHODS
        for model in ("pconv", "rtdetr")
        if not completed(label, model) and not running(label, model)
    ]
    reused = [
        {"method": label, "model": model, "run_dir": str(run_dir(label, model))}
        for label, _, _ in METHODS
        for model in ("pconv", "rtdetr")
        if completed(label, model)
    ]
    active: dict[tuple[str, str], tuple[subprocess.Popen, object, int]] = {}
    observed = {
        (label, model): recorded_gpu(label, model)
        for label, _, _ in METHODS
        for model in ("pconv", "rtdetr")
        if not completed(label, model) and running(label, model)
    }
    failures: dict[str, int | str] = {}
    launched: list[dict] = []

    def snapshot() -> dict:
        return {
            "updated_at": now(),
            "policy": {
                "gpus": list(GPUS),
                "max_runs_per_gpu": MAX_RUNS_PER_GPU,
                "reuse_completed_runs": True,
            },
            "reused": reused,
            "generating": sorted(generators),
            "generation_failures": generation_failures,
            "pending": [{"method": label, "model": model} for label, model in pending],
            "active": [
                {
                    "method": label,
                    "model": model,
                    "gpu": gpu,
                    "pid": process.pid,
                    "run_dir": str(run_dir(label, model)),
                }
                for (label, model), (process, _, gpu) in active.items()
            ]
            + [
                {
                    "method": label,
                    "model": model,
                    "gpu": gpu,
                    "pid": None,
                    "run_dir": str(run_dir(label, model)),
                    "source": "observed_existing_process",
                }
                for (label, model), gpu in observed.items()
            ],
            "launched": launched,
            "failures": failures,
        }

    write_json(QUEUE_DIR / "run_manifest.json", snapshot())
    try:
        while generators or pending or active or observed:
            for label, (process, log) in list(generators.items()):
                code = process.poll()
                if code is None:
                    continue
                log.write(f"[{now()}] EXIT code={code}\n")
                log.close()
                del generators[label]
                if code or not valid_dataset(datasets[label]):
                    generation_failures[label] = code or "dataset validation failed"
                    failures[f"generate:{label}"] = generation_failures[label]
                    pending[:] = [job for job in pending if job[0] != label]

            for job, (process, log, gpu) in list(active.items()):
                code = process.poll()
                if code is None:
                    continue
                log.write(f"[{now()}] EXIT code={code}\n")
                log.close()
                del active[job]
                label, model = job
                if code or not completed(label, model):
                    failures[f"{label}:{model}"] = code or "completion markers missing"

            for job in list(observed):
                label, model = job
                directory = run_dir(label, model)
                if completed(label, model):
                    del observed[job]
                elif (directory / "FAILED").is_file():
                    failures[f"{label}:{model}"] = (
                        directory / "FAILED"
                    ).read_text(errors="replace").strip()
                    del observed[job]

            gpu_load = {
                gpu: (
                    sum(active_gpu == gpu for _, _, active_gpu in active.values())
                    + sum(observed_gpu == gpu for observed_gpu in observed.values())
                )
                for gpu in GPUS
            }
            for label, model in list(pending):
                if not valid_dataset(datasets[label]):
                    continue
                available = [
                    gpu for gpu in GPUS if gpu_load[gpu] < MAX_RUNS_PER_GPU
                ]
                if not available:
                    break
                gpu = min(available, key=lambda item: (gpu_load[item], item))
                command = training_command(label, model, datasets[label], gpu)
                log = (QUEUE_DIR / f"{label}_{model}.log").open("a", buffering=1)
                log.write(f"[{now()}] START {' '.join(command)}\n")
                process = subprocess.Popen(
                    command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
                )
                active[(label, model)] = (process, log, gpu)
                gpu_load[gpu] += 1
                pending.remove((label, model))
                launched.append(
                    {
                        "method": label,
                        "model": model,
                        "gpu": gpu,
                        "pid": process.pid,
                        "started_at": now(),
                        "command": command,
                    }
                )

            write_json(QUEUE_DIR / "status.json", snapshot())
            if generators or pending or active or observed:
                time.sleep(10)

        if failures:
            (QUEUE_DIR / "FAILED").write_text(
                json.dumps({"finished_at": now(), "failures": failures}, indent=2)
                + "\n"
            )
        else:
            matrix = [
                {
                    "method": label,
                    "model": model,
                    "run_dir": str(run_dir(label, model)),
                    "completed": completed(label, model),
                }
                for label, _, _ in METHODS
                for model in ("pconv", "rtdetr")
            ]
            write_json(QUEUE_DIR / "matrix.json", matrix)
            (QUEUE_DIR / "COMPLETED").write_text(now() + "\n")
    finally:
        (QUEUE_DIR / "RUNNING").unlink(missing_ok=True)
        write_json(QUEUE_DIR / "status.json", snapshot())


if __name__ == "__main__":
    main()
