#!/usr/bin/env python3
"""Wait for Fieldscale evaluation, then evaluate three traditional FLIR variants."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
PYTHON = ENV_ROOT / "irstd_yolov8/bin/python"
VARIANTS = (
    ("guided_filter_dde", 2),
    ("gradient_domain_zhang2014", 4),
    ("drce_loc_2023", 5),
)


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--wait-for", type=Path, required=True)
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument(
        "--variant-gpus", nargs="+", metavar="VARIANT:GPU",
        help="override the default variant/GPU assignments",
    )
    args = parser.parse_args()

    variants = VARIANTS
    if args.variant_gpus:
        parsed = []
        for value in args.variant_gpus:
            name, separator, gpu = value.rpartition(":")
            if not separator or not name:
                raise ValueError(f"invalid --variant-gpus value: {value}")
            parsed.append((name, int(gpu)))
        variants = tuple(parsed)

    wait_for = args.wait_for.resolve()
    queue_dir = ROOT / "logs/flir_raw_preprocess" / args.run_id
    queue_dir.mkdir(parents=True, exist_ok=True)
    (queue_dir / "QUEUE_RUNNING").write_text(now() + "\n")
    manifest = {
        "created_at": now(),
        "run_id": args.run_id,
        "wait_for": str(wait_for),
        "variants": {name: {"gpu": gpu} for name, gpu in variants},
        "policy": "three variants in parallel; three models sequentially within each variant",
    }
    (queue_dir / "queue_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    completed_marker = wait_for if wait_for.is_file() or wait_for.name.endswith("COMPLETED") else wait_for / "COMPLETED"
    failed_marker = wait_for.with_name("QUEUE_FAILED") if wait_for.name == "QUEUE_COMPLETED" else wait_for / "FAILED"
    print(f"[{now()}] waiting for {completed_marker}", flush=True)
    while not completed_marker.exists():
        if failed_marker.exists():
            raise RuntimeError(f"upstream Fieldscale evaluation failed: {wait_for}")
        time.sleep(args.poll_seconds)

    print(f"[{now()}] Fieldscale completed; launching traditional variants", flush=True)
    processes: dict[str, tuple[subprocess.Popen, object]] = {}
    for variant, gpu in variants:
        log = (queue_dir / f"{variant}_launcher.log").open("a", buffering=1)
        command = [
            str(PYTHON), "-u", str(ROOT / "tools/evaluate_flir_raw_preprocess.py"),
            "--variant", str(ROOT / "datasets/FLIR_ADAS/derived" / variant),
            "--run-id", args.run_id,
            "--models", "yolov8", "dqdetr", "rtdetr",
            "--gpus", str(gpu),
        ]
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes[variant] = (process, log)
        print(f"[{now()}] {variant} started on GPU {gpu}, pid={process.pid}", flush=True)

    failures = {}
    for variant, (process, log) in processes.items():
        code = process.wait()
        log.write(f"[{now()}] EXIT code={code}\n")
        log.close()
        if code:
            failures[variant] = code
        print(f"[{now()}] {variant} exit={code}", flush=True)

    (queue_dir / "QUEUE_RUNNING").unlink(missing_ok=True)
    if failures:
        (queue_dir / "QUEUE_FAILED").write_text(json.dumps(failures, indent=2) + "\n")
        raise SystemExit(1)
    (queue_dir / "QUEUE_COMPLETED").write_text(now() + "\n")


if __name__ == "__main__":
    main()
