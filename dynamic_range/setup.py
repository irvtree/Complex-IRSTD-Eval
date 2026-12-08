#!/usr/bin/env python3
"""Fetch and patch the detector implementations used by the dynamic-range study."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "dynamic_range"
CONFIG = HERE / "configs/upstreams.json"


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def revision(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True, stdout=subprocess.PIPE, check=True,
    ).stdout.strip()


def fetch(name: str, item: dict[str, str]) -> Path:
    destination = ROOT / item["destination"]
    expected = item["commit"]
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", item["url"], str(destination)])
    if not (destination / ".git").is_dir():
        raise RuntimeError(f"{destination} exists but is not a Git checkout")
    if revision(destination) != expected:
        status = subprocess.run(
            ["git", "-C", str(destination), "status", "--porcelain"],
            text=True, stdout=subprocess.PIPE, check=True,
        ).stdout.strip()
        if status:
            raise RuntimeError(f"refusing to change dirty checkout: {destination}")
        run(["git", "-C", str(destination), "fetch", "origin", expected])
        run(["git", "-C", str(destination), "checkout", "--detach", expected])
    if revision(destination) != expected:
        raise RuntimeError(f"{name}: expected {expected}, found {revision(destination)}")
    return destination


def apply_patch(checkout: Path, patch: Path) -> None:
    check = subprocess.run(
        ["git", "-C", str(checkout), "apply", "--check", str(patch)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if check.returncode == 0:
        run(["git", "-C", str(checkout), "apply", str(patch)])
        return
    reverse = subprocess.run(
        ["git", "-C", str(checkout), "apply", "--reverse", "--check", str(patch)],
        text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    if reverse.returncode:
        raise RuntimeError(f"patch cannot be applied cleanly: {patch}\n{check.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    payload = json.loads(CONFIG.read_text())
    if args.dry_run:
        for name, item in payload.items():
            print(f"{name:16s} {item['commit'][:12]} -> {item['destination']}")
        return

    checkouts = {name: fetch(name, item) for name, item in payload.items()}
    patch_targets = {
        "yolov8": "yolov8_flir.patch",
        "dq_detr": "dq_detr_flir.patch",
        "rt_detr": "rt_detr_flir.patch",
        "yolov8_pconv": "yolov8_pconv.patch",
    }
    for name, filename in patch_targets.items():
        apply_patch(checkouts[name], HERE / "patches" / filename)
        overlay = HERE / "overlays" / name
        if overlay.exists():
            shutil.copytree(overlay, checkouts[name], dirs_exist_ok=True)
    print("dynamic-range sources are ready; model weights were not downloaded")


if __name__ == "__main__":
    main()
