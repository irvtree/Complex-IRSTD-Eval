#!/usr/bin/env python3
"""Build FLIR variants and run the 8-method detector training matrix.

Nothing is launched until command-line arguments have been parsed. Use
``--dry-run`` to inspect all planned datasets and output directories.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
PYTHON = ENV_ROOT / "irstd_yolov8/bin/python"
QUEUE_DIR = ROOT / "logs/queue/flir_8method_matrix"
GPUS = (0,)
MAX_RUNS_PER_GPU = 1
RUN_TAG = "run"
DETECTORS = ("pconv", "rtdetr")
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

EXISTING_RUNS: dict[tuple[str, str], Path] = {}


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
        return ROOT / f"logs/yolov8_pconv/flir_{label}_pconv_{RUN_TAG}"
    return ROOT / f"logs/rtdetr_matched/flir_{label}_rtdetr_{RUN_TAG}"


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
            str(ROOT / "dynamic_range/tools/train_flir_yolov8_pconv.py"),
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
        str(ROOT / "dynamic_range/tools/train_flir_rtdetr_matched.py"),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--gpus",
        default="0",
        help="comma-separated visible GPU indices, for example 0,1,2,3",
    )
    parser.add_argument(
        "--max-runs-per-gpu",
        type=int,
        default=1,
        help="maximum concurrent training processes assigned to one GPU",
    )
    parser.add_argument(
        "--detectors",
        nargs="+",
        choices=("pconv", "rtdetr"),
        default=["pconv", "rtdetr"],
    )
    parser.add_argument(
        "--run-tag",
        default=datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="suffix used for queue and training output directories",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print the planned matrix without creating files or processes",
    )
    return parser.parse_args()


def main() -> None:
    global QUEUE_DIR, GPUS, MAX_RUNS_PER_GPU, RUN_TAG, DETECTORS
    args = parse_args()
    try:
        GPUS = tuple(int(item.strip()) for item in args.gpus.split(",") if item.strip())
    except ValueError as exc:
        raise SystemExit(f"invalid --gpus value: {args.gpus}") from exc
    if not GPUS or len(set(GPUS)) != len(GPUS) or any(gpu < 0 for gpu in GPUS):
        raise SystemExit("--gpus must contain unique non-negative integers")
    if args.max_runs_per_gpu < 1:
        raise SystemExit("--max-runs-per-gpu must be at least 1")
    if not args.run_tag or any(char in args.run_tag for char in "/\\"):
        raise SystemExit("--run-tag must be a non-empty directory-name suffix")
    MAX_RUNS_PER_GPU = args.max_runs_per_gpu
    RUN_TAG = args.run_tag
    DETECTORS = tuple(dict.fromkeys(args.detectors))
    QUEUE_DIR = ROOT / "logs/queue" / f"flir_8method_matrix_{RUN_TAG}"

    datasets = {
        label: ROOT / "data/FLIR_ADAS/matched" / dataset_name
        for label, _, dataset_name in METHODS
    }
    if args.dry_run:
        print(json.dumps({
            "queue_dir": str(QUEUE_DIR),
            "python": str(PYTHON),
            "gpus": list(GPUS),
            "max_runs_per_gpu": MAX_RUNS_PER_GPU,
            "jobs": [
                {
                    "method": label,
                    "detector": model,
                    "dataset": str(datasets[label]),
                    "run_dir": str(run_dir(label, model)),
                }
                for label, _, _ in METHODS
                for model in DETECTORS
            ],
        }, indent=2))
        return

    if not PYTHON.is_file():
        raise FileNotFoundError(
            f"training interpreter not found: {PYTHON}; set IRSTD_ENV_ROOT"
        )
    QUEUE_DIR.mkdir(parents=True, exist_ok=True)
    for marker in ("COMPLETED", "FAILED"):
        (QUEUE_DIR / marker).unlink(missing_ok=True)
    (QUEUE_DIR / "RUNNING").write_text(now() + "\n")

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
            str(ROOT / "dynamic_range/tools/prepare_flir_matched_variant.py"),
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
        for model in DETECTORS
        if not completed(label, model) and not running(label, model)
    ]
    reused = [
        {"method": label, "model": model, "run_dir": str(run_dir(label, model))}
        for label, _, _ in METHODS
        for model in DETECTORS
        if completed(label, model)
    ]
    active: dict[tuple[str, str], tuple[subprocess.Popen, object, int]] = {}
    observed = {
        (label, model): recorded_gpu(label, model)
        for label, _, _ in METHODS
        for model in DETECTORS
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
                for model in DETECTORS
            ]
            write_json(QUEUE_DIR / "matrix.json", matrix)
            (QUEUE_DIR / "COMPLETED").write_text(now() + "\n")
    finally:
        (QUEUE_DIR / "RUNNING").unlink(missing_ok=True)
        write_json(QUEUE_DIR / "status.json", snapshot())


if __name__ == "__main__":
    main()
