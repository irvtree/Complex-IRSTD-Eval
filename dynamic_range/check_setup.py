#!/usr/bin/env python3
"""Check source and data prerequisites for the dynamic-range experiments."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]


def report(ok: bool, label: str, detail: str) -> int:
    print(f"[{'ok' if ok else 'missing'}] {label}: {detail}")
    return 0 if ok else 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    errors = report(shutil.which("git") is not None, "Git", shutil.which("git") or "not found")
    gpu = subprocess.run(
        ["nvidia-smi", "-L"], text=True, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, check=False,
    ) if shutil.which("nvidia-smi") else None
    errors += report(
        gpu is not None and gpu.returncode == 0,
        "NVIDIA GPU",
        gpu.stdout.strip() if gpu and not gpu.returncode else "not detected",
    )
    payload = json.loads((ROOT / "dynamic_range/configs/upstreams.json").read_text())
    for name, item in payload.items():
        destination = ROOT / item["destination"]
        errors += report((destination / ".git").is_dir(), f"{name} source", item["destination"])

    data = Path(os.environ.get("FLIR_DATA_ROOT", ROOT / "data/FLIR_ADAS"))
    train = data / "processed/images/train"
    val = data / "processed/images/val"
    train_count = len(list(train.glob("*"))) if train.is_dir() else 0
    val_count = len(list(val.glob("*"))) if val.is_dir() else 0
    errors += report(
        train_count == 10742 and val_count == 1144,
        "cleaned FLIR ADAS v2",
        f"{data} ({train_count}/{val_count})",
    )
    if errors:
        raise SystemExit(f"\n{errors} required item(s) are missing; see dynamic_range/README.md")
    print("\nReady to run the dynamic-range experiments.")


if __name__ == "__main__":
    main()
