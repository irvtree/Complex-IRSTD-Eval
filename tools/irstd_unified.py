#!/usr/bin/env python3
"""Run, audit, inspect, and summarize the unified IRSTD segmentation benchmark."""

from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import queue
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("IRSTD_DATA_ROOT", ROOT / "datasets/IRSTD_Combined_512"))
LOG_ROOT = Path(os.environ.get("IRSTD_LOG_ROOT", ROOT / "logs/irstd_unified"))
ENV_ROOT = Path(os.environ["IRSTD_ENV_ROOT"]) if os.environ.get("IRSTD_ENV_ROOT") else None
SEEDS = (42, 1337, 2727)
SAM_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"
METRICS = ("iou", "niou", "niou_positive", "precision", "recall", "f1", "negative_image_accuracy")


@dataclass(frozen=True)
class Method:
    name: str
    workdir: str
    environment: str
    epochs: int
    batch_size: int
    pretrained: str = "none"
    amp: bool = True
    extra_args: tuple[str, ...] = ()


METHODS = {
    item.name: item for item in (
        Method("alcnet", "models/alcnet/pytorch", "irstd_alcnet", 300, 2),
        Method("isnet", "models/isnet/unified", "irstd_isnet", 3000, 6, amp=False,
               extra_args=("--segmentation-bce-weight", "1.0", "--positive-weight", "20.0")),
        Method("dnanet", "models/dnanet/unified", "irstd_dnanet", 1500, 4),
        Method("uiunet", "models/uiunet/unified", "irstd_uiunet", 500, 3, amp=False),
        Method("sctransnet", "models/sctransnet/unified", "irstd_sctransnet", 1000, 4, amp=False),
        Method("mim_istd", "models/mim_istd/unified", "irstd_mim_istd", 1000, 16,
               amp=False, extra_args=("--lr", "0.01", "--bce-weight", "0.0")),
        Method("drpca_net", "models/drpca_net/unified", "irstd_drpca_net", 400, 2,
               amp=False, extra_args=("--reconstruction-weight", "0.05", "--bce-weight", "0.5",
                                      "--positive-weight", "20.0")),
        Method("bgm", "models/bgm/unified", "irstd_bgm", 400, 4, amp=False),
        Method("sam_spl", "models/sam_spl/unified", "irstd_sam_spl", 300, 8,
               "sam2.1_hiera_tiny", amp=False, extra_args=("--lr", "0.001")),
        Method("dhif", "models/dhif/unified", "irstd_dhif", 500, 16, amp=False),
        Method("durd", "models/durd/unified", "irstd_durd", 300, 8, amp=False),
        Method("mshnet", "models/mshnet/unified", "irstd_mshnet", 400, 4,
               extra_args=("--variant", "mshnet", "--loss", "sdm", "--lr", "0.05")),
    )
}


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_list(value: str, allowed: set[str] | None = None) -> list[str]:
    values = [part.strip() for part in value.split(",") if part.strip()]
    if not values:
        raise ValueError("empty comma-separated list")
    unknown = set(values) - allowed if allowed is not None else set()
    if unknown:
        raise ValueError(f"unknown values: {sorted(unknown)}")
    return values


def environment_python(name: str) -> Path:
    candidates = []
    if ENV_ROOT is not None:
        candidates.append(ENV_ROOT / name / "bin/python")
    candidates.extend([
        Path.home() / "anaconda3/envs" / name / "bin/python",
        Path.home() / "miniconda3/envs" / name / "bin/python",
        Path.home() / "micromamba/envs" / name / "bin/python",
    ])
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0] if candidates else Path(name) / "bin/python"


def git_state(path: Path) -> dict[str, str]:
    def git(*args: str) -> str:
        result = subprocess.run(["git", "-C", str(path), *args], text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False)
        return result.stdout.strip()
    return {"commit": git("rev-parse", "HEAD"), "status": git("status", "--short")}


def dataset_summary() -> dict:
    return json.loads((DATA_ROOT / "validation_report.json").read_text())


def verify_dataset_checksums() -> int:
    checksum_file = DATA_ROOT / "checksums.sha256"
    if not checksum_file.is_file():
        raise FileNotFoundError(f"missing dataset checksum manifest: {checksum_file}")
    checked = 0
    for line in checksum_file.read_text().splitlines():
        expected, relative = line.split(maxsplit=1)
        path = DATA_ROOT / relative.strip()
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"dataset checksum mismatch: {relative}")
        checked += 1
    return checked


def preflight(methods: list[str], min_free_gb: float, require_gpu: bool = True,
              verify_data: bool = False) -> dict:
    report = dataset_summary()
    expected = {"train": 3271, "val": 1381}
    for split, count in expected.items():
        actual = int(report["totals"][split]["images"])
        if actual != count:
            raise RuntimeError(f"dataset {split} count is {actual}, expected {count}")
    if report["protocol"].get("output_size") != [512, 512]:
        raise RuntimeError("dataset is not the fixed 512x512 derivative")
    for name in methods:
        method = METHODS[name]
        python = environment_python(method.environment)
        if not python.exists():
            raise FileNotFoundError(f"missing environment interpreter: {python}")
        if not (ROOT / method.workdir / "train.py").exists():
            raise FileNotFoundError(f"missing train adapter for {name}")
    sam = ROOT / "models/sam_spl/sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt"
    if "sam_spl" in methods and (not sam.exists() or sha256(sam) != SAM_SHA256):
        raise RuntimeError("SAM-SPL requires the whitelisted official SAM2.1 Hiera-Tiny checkpoint")
    free_gb = shutil.disk_usage(ROOT).free / 1024**3
    if free_gb < min_free_gb:
        raise RuntimeError(f"only {free_gb:.1f} GiB free; minimum is {min_free_gb:.1f} GiB")
    gpu_probe = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader"],
                               text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if require_gpu and gpu_probe.returncode != 0:
        raise RuntimeError(f"GPU preflight failed: {gpu_probe.stderr.strip()}")
    checksum_file = DATA_ROOT / "checksums.sha256"
    if not checksum_file.is_file():
        raise FileNotFoundError(f"missing dataset checksum manifest: {checksum_file}")
    verified = verify_dataset_checksums() if verify_data else 0
    return {"dataset": report, "dataset_files_verified": verified, "disk_free_gib": free_gb,
            "gpus": gpu_probe.stdout.strip().splitlines() if gpu_probe.returncode == 0 else []}


def run_dir(experiment: str, model: str, seed: int) -> Path:
    return LOG_ROOT / experiment / model / f"seed_{seed}"


def command_for(method: Method, output: Path, seed: int, gpu: str, resume: bool,
                smoke: bool, evaluate: bool, predictions: bool) -> list[str]:
    python = environment_python(method.environment)
    command = [str(python), "train.py", "--device", "cuda:0", "--output-dir", str(output),
               "--data-root", str(DATA_ROOT), "--seed", str(seed), "--threshold", "0.5",
               "--epochs", str(method.epochs), "--batch-size", str(method.batch_size), "--deterministic"]
    if method.amp:
        command.append("--amp")
    command.extend(method.extra_args)
    checkpoint = output.parent / "last.pt" if evaluate else output / "last.pt"
    if resume:
        command.extend(["--resume", str(checkpoint)])
    if evaluate:
        command.extend(["--eval", "--checkpoint", str(checkpoint)])
        if predictions:
            command.append("--save-predictions")
    if smoke:
        command.extend(["--epochs", "1", "--max-train-batches", "1", "--max-val-batches", "1"])
    return command


def validate_run_state(output: Path, resume: bool) -> None:
    if resume:
        if (output / "COMPLETED").exists():
            raise RuntimeError(f"refusing to resume completed run: {output}")
        if not (output / "last.pt").is_file() or not (output / "run_manifest.json").is_file():
            raise RuntimeError(f"resume requires this run's manifest and last.pt: {output}")
        manifest = json.loads((output / "run_manifest.json").read_text())
        if Path(manifest["run_dir"]).resolve() != output.resolve():
            raise RuntimeError("manifest run directory mismatch")
        return
    if output.exists() and any(output.iterdir()):
        raise RuntimeError(f"a fresh run requires an empty directory: {output}")


def prediction_rows(prediction_dir: Path) -> list[dict]:
    import numpy as np
    from PIL import Image

    rows = []
    with (DATA_ROOT / "manifest.csv").open(newline="") as handle:
        samples = [row for row in csv.DictReader(handle) if row["split"] == "val"]
    for sample in samples:
        sample_id = sample["unified_id"]
        pred_path = prediction_dir / f"{sample_id}.png"
        mask_path = DATA_ROOT / "masks/val" / f"{sample_id}.png"
        if not pred_path.exists():
            raise FileNotFoundError(f"missing prediction: {pred_path}")
        pred = np.asarray(Image.open(pred_path).convert("L")) > 127
        target = np.asarray(Image.open(mask_path).convert("L")) > 127
        intersection = int(np.logical_and(pred, target).sum())
        predicted, truth = int(pred.sum()), int(target.sum())
        union = predicted + truth - intersection
        precision = intersection / predicted if predicted else 0.0
        recall = intersection / truth if truth else 0.0
        rows.append({"sample_id": sample_id, "source": sample["source"], "intersection": intersection,
                     "union": union, "predicted_pixels": predicted, "target_pixels": truth,
                     "iou": intersection / union if union else 0.0, "precision": precision, "recall": recall,
                     "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
                     "correct_negative": int(truth == 0 and predicted == 0)})
    return rows


def write_per_image(evaluation: Path) -> None:
    rows = prediction_rows(evaluation / "predictions")
    with (evaluation / "per_image_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def monitored_process(command: list[str], cwd: Path, env: dict[str, str], log,
                      min_free_gb: float, silence_seconds: float = 900) -> None:
    process = subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    assert process.stdout is not None
    output: queue.Queue[str | None] = queue.Queue()

    def read_output() -> None:
        for line in process.stdout:
            output.put(line)
        output.put(None)

    threading.Thread(target=read_output, daemon=True).start()
    last_output, reader_done = time.monotonic(), False
    error: str | None = None
    while process.poll() is None or not reader_done:
        try:
            line = output.get(timeout=30)
            if line is None:
                reader_done = True
            else:
                sys.stdout.write(line); sys.stdout.flush(); log.write(line)
                last_output = time.monotonic()
                if re.search(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", line, re.I):
                    error = f"non-finite output: {line.strip()}"
        except queue.Empty:
            pass
        if shutil.disk_usage(ROOT).free / 1024**3 < min_free_gb:
            error = "disk free space fell below safety threshold"
        if time.monotonic() - last_output > silence_seconds:
            error = f"no process output for {silence_seconds:.0f} seconds"
        if error and process.poll() is None:
            log.write(f"[{now()}] MONITOR ERROR {error}\n"); log.flush(); process.terminate()
    return_code = process.wait()
    if error:
        raise RuntimeError(error)
    if return_code:
        raise RuntimeError(f"process exited with code {return_code}")


def execute_one(experiment: str, model: str, seed: int, gpu: str, resume: bool,
                smoke: bool, min_free_gb: float, save_predictions: bool) -> None:
    method = METHODS[model]
    output = run_dir(experiment, model, seed)
    validate_run_state(output, resume)
    output.mkdir(parents=True, exist_ok=True)
    train_command = command_for(method, output, seed, gpu, resume, smoke, False, False)
    manifest = {
        "schema_version": 1, "experiment": experiment, "model": model, "seed": seed,
        "run_dir": str(output.resolve()), "started_at": now(), "formal": not smoke,
        "input_size": [512, 512], "threshold": 0.5, "epochs": 1 if smoke else method.epochs,
        "batch_size": method.batch_size, "training_command": train_command,
        "precision": "amp" if method.amp else "fp32_stability_exception",
        "initialization": {"task_weights": None, "random_trainable_parameters": True,
                           "generic_pretrained": method.pretrained},
        "source": git_state(ROOT / method.workdir), "dataset": dataset_summary()["totals"],
        "dataset_checksums_sha256": sha256(DATA_ROOT / "checksums.sha256"),
        "selection_policy": "fixed final epoch; last.pt only; validation is not used for checkpoint selection",
    }
    if method.pretrained != "none":
        sam = ROOT / "models/sam_spl/sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt"
        manifest["initialization"]["generic_pretrained_sha256"] = sha256(sam)
        manifest["initialization"]["generic_pretrained_frozen"] = True
    (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    for marker in ("FAILED", "COMPLETED"):
        (output / marker).unlink(missing_ok=True)
    (output / "RUNNING").write_text(now() + "\n")
    env = os.environ.copy(); env.update({"CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONUNBUFFERED": "1"})
    try:
        with (output / "console.log").open("a", buffering=1) as log:
            monitored_process(train_command, ROOT / method.workdir, env, log, min_free_gb)
        if not (output / "last.pt").is_file():
            raise RuntimeError("training succeeded without last.pt")
        evaluation = output / "evaluation"; evaluation.mkdir(exist_ok=True)
        eval_command = command_for(method, evaluation, seed, gpu, False, False, True, save_predictions)
        with (output / "eval_console.log").open("w", buffering=1) as log:
            monitored_process(eval_command, ROOT / method.workdir, env, log, min_free_gb)
        if not (evaluation / "eval_metrics.json").is_file():
            raise RuntimeError("last.pt evaluation did not produce eval_metrics.json")
        if save_predictions:
            write_per_image(evaluation)
        manifest["finished_at"] = now(); manifest["last_checkpoint_sha256"] = sha256(output / "last.pt")
        manifest["evaluation_command"] = eval_command
        (output / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (output / "COMPLETED").write_text(now() + "\n")
    except Exception as error:
        (output / "FAILED").write_text(f"{now()} {type(error).__name__}: {error}\n")
        raise
    finally:
        (output / "RUNNING").unlink(missing_ok=True)


def audit_one(output: Path) -> list[str]:
    errors = []
    required = ("run_manifest.json", "last.pt", "COMPLETED", "evaluation/eval_metrics.json")
    for relative in required:
        if not (output / relative).exists(): errors.append(f"missing {relative}")
    if errors: return errors
    manifest = json.loads((output / "run_manifest.json").read_text())
    model = manifest.get("model")
    if model not in METHODS: errors.append("unknown model")
    if manifest.get("seed") not in SEEDS: errors.append("non-protocol seed")
    if manifest.get("input_size") != [512, 512]: errors.append("non-protocol input size")
    if manifest.get("threshold") != 0.5: errors.append("non-protocol threshold")
    if model in METHODS and manifest.get("formal", True) and manifest.get("epochs") != METHODS[model].epochs:
        errors.append("protocol epoch count mismatch")
    if manifest.get("dataset", {}).get("train", {}).get("images") != 3271 or manifest.get("dataset", {}).get("val", {}).get("images") != 1381:
        errors.append("dataset sample count mismatch")
    dataset_checksums = DATA_ROOT / "checksums.sha256"
    if not dataset_checksums.is_file():
        errors.append("dataset checksum manifest is unavailable")
    elif manifest.get("dataset_checksums_sha256") != sha256(dataset_checksums):
        errors.append("dataset checksum manifest mismatch")
    init = manifest.get("initialization", {})
    if init.get("task_weights") is not None or not init.get("random_trainable_parameters"):
        errors.append("task-pretrained or non-random trainable initialization")
    if manifest.get("model") == "sam_spl" and init.get("generic_pretrained_sha256") != SAM_SHA256:
        errors.append("SAM checkpoint is not whitelisted")
    if manifest.get("last_checkpoint_sha256") != sha256(output / "last.pt"):
        errors.append("last.pt hash mismatch")
    if manifest.get("formal", True):
        if not (output / "evaluation/per_image_metrics.csv").is_file():
            errors.append("missing per-image metrics")
        metrics_path = output / "metrics.jsonl"
        if not metrics_path.is_file():
            errors.append("missing epoch metrics")
        else:
            lines = [line for line in metrics_path.read_text().splitlines() if line.strip()]
            try:
                last_epoch = json.loads(lines[-1])["epoch"]
            except (IndexError, KeyError, json.JSONDecodeError):
                errors.append("invalid epoch metrics")
            else:
                if model in METHODS and last_epoch != METHODS[model].epochs - 1:
                    errors.append("last checkpoint is not the fixed final epoch")
    return errors


def summarize(experiment: str) -> dict:
    base = LOG_ROOT / experiment
    runs, summary = [], {"experiment": experiment, "generated_at": now(),
                         "warning": "No independent test split: fixed-epoch validation results are not an unbiased test estimate.",
                         "methods": {}}
    for model in METHODS:
        valid = []
        for seed in SEEDS:
            output = run_dir(experiment, model, seed); errors = audit_one(output)
            row = {"model": model, "seed": seed, "status": "valid" if not errors else "invalid",
                   "errors": "; ".join(errors)}
            if not errors:
                metrics = json.loads((output / "evaluation/eval_metrics.json").read_text())
                row.update({metric: metrics["overall"][metric] for metric in METRICS}); valid.append(row)
            runs.append(row)
        method_summary = {"valid_runs": len(valid), "required_runs": len(SEEDS), "protocol_compliant": len(valid) == len(SEEDS)}
        for metric in METRICS:
            values = [float(row[metric]) for row in valid]
            method_summary[metric] = {"mean": statistics.fmean(values) if values else None,
                                      "std": statistics.stdev(values) if len(values) > 1 else (0.0 if values else None)}
        summary["methods"][model] = method_summary
    base.mkdir(parents=True, exist_ok=True)
    (base / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    fields = ["model", "seed", "status", "errors", *METRICS]
    with (base / "runs.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore"); writer.writeheader(); writer.writerows(runs)
    return summary


def status(experiment: str) -> list[dict]:
    rows = []
    for model in METHODS:
        for seed in SEEDS:
            output = run_dir(experiment, model, seed)
            state = next((name.lower() for name in ("COMPLETED", "RUNNING", "FAILED") if (output / name).exists()), "missing")
            rows.append({"model": model, "seed": seed, "state": state, "path": str(output)})
    return rows


def list_methods() -> None:
    print(f"{'method':14s} {'epochs':>6s} {'batch':>5s} {'precision':10s} environment")
    for method in METHODS.values():
        precision = "AMP" if method.amp else "FP32"
        print(f"{method.name:14s} {method.epochs:6d} {method.batch_size:5d} "
              f"{precision:10s} {method.environment}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("list", help="show available methods and their default runtime settings")
    check = sub.add_parser("preflight", help="check data, environments, weights, disk, and GPUs")
    check.add_argument("--models", default="all")
    check.add_argument("--min-free-gb", type=float, default=50)
    check.add_argument("--no-gpu", action="store_true")
    check.add_argument("--verify-data", action="store_true", help="hash every dataset file")
    run = sub.add_parser("run", help="train and evaluate one or more methods")
    run.add_argument("--experiment", required=True)
    run.add_argument("--models", default="all")
    run.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    run.add_argument("--gpus", default="0")
    run.add_argument("--jobs", type=int, default=1)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--dry-run", action="store_true", help="print commands without checking or running them")
    run.add_argument("--smoke", action="store_true")
    run.add_argument("--min-free-gb", type=float, default=50)
    run.add_argument("--verify-data", action="store_true", help="hash every dataset file before starting")
    run.add_argument("--no-predictions", action="store_true")
    for name in ("status", "audit", "summarize"):
        command = sub.add_parser(name); command.add_argument("--experiment", required=True)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.action == "list":
        list_methods(); return
    if args.action == "preflight":
        models = list(METHODS) if args.models == "all" else parse_list(args.models, set(METHODS))
        print(json.dumps(preflight(models, args.min_free_gb, require_gpu=not args.no_gpu,
                                   verify_data=args.verify_data), indent=2))
        return
    if args.action == "status":
        print(json.dumps(status(args.experiment), indent=2)); return
    if args.action == "summarize":
        print(json.dumps(summarize(args.experiment), indent=2)); return
    if args.action == "audit":
        result = [{"model": model, "seed": seed, "errors": audit_one(run_dir(args.experiment, model, seed))}
                  for model in METHODS for seed in SEEDS]
        print(json.dumps(result, indent=2));
        if any(item["errors"] for item in result): raise SystemExit(1)
        return
    models = list(METHODS) if args.models == "all" else parse_list(args.models, set(METHODS))
    seeds = [int(value) for value in parse_list(args.seeds)]
    if any(seed not in SEEDS for seed in seeds): raise ValueError(f"protocol seeds must be in {SEEDS}")
    gpus = parse_list(args.gpus)
    preflight_report = ({"skipped": True, "reason": "dry-run only"} if args.dry_run else
                        preflight(models, args.min_free_gb, require_gpu=True,
                                  verify_data=args.verify_data))
    if args.jobs < 1:
        raise ValueError("--jobs must be positive")
    if args.jobs > len(gpus):
        raise ValueError("--jobs cannot exceed the number of listed GPUs")
    if not args.dry_run:
        detected = {line.split(",", 1)[0].strip() for line in preflight_report["gpus"]}
        missing = set(gpus) - detected
        if missing:
            raise ValueError(f"requested GPUs were not detected: {sorted(missing)}")
    tasks = [(model, seed, gpus[index % len(gpus)]) for index, (model, seed) in enumerate((m, s) for m in models for s in seeds)]
    if args.dry_run:
        print(json.dumps({"preflight": preflight_report, "tasks": [
            {"model": model, "seed": seed, "gpu": gpu,
             "command": command_for(METHODS[model], run_dir(args.experiment, model, seed), seed, gpu, args.resume, args.smoke, False, False)}
            for model, seed, gpu in tasks]}, indent=2)); return
    failures = []
    with ThreadPoolExecutor(max_workers=args.jobs) as executor:
        futures = {executor.submit(execute_one, args.experiment, model, seed, gpu, args.resume, args.smoke,
                                   args.min_free_gb, not args.no_predictions): (model, seed) for model, seed, gpu in tasks}
        for future in as_completed(futures):
            try: future.result()
            except Exception as error: failures.append(f"{futures[future]}: {type(error).__name__}: {error}")
    if failures: raise RuntimeError("; ".join(failures))
    summarize(args.experiment)


if __name__ == "__main__":
    main()
