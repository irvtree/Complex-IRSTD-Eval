#!/usr/bin/env python3
"""Fetch pinned upstream repositories and install local experiment overlays."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/upstreams.json"


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def revision(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.strip()


def fetch(name: str, item: dict[str, str]) -> Path:
    destination = ROOT / item["destination"]
    expected = item["commit"]
    if not destination.exists():
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", item["url"], str(destination)])
    if not (destination / ".git").exists():
        raise RuntimeError(f"{destination} exists but is not a Git checkout")
    if not revision(destination).startswith(expected):
        status = subprocess.run(
            ["git", "-C", str(destination), "status", "--porcelain"],
            text=True,
            stdout=subprocess.PIPE,
            check=True,
        ).stdout.strip()
        if status:
            raise RuntimeError(f"refusing to change dirty checkout: {destination}")
        run(["git", "-C", str(destination), "fetch", "origin", expected])
        run(["git", "-C", str(destination), "checkout", "--detach", expected])
    current = revision(destination)
    if not current.startswith(expected):
        raise RuntimeError(f"{name}: expected {expected}, found {current}")
    return destination


def copy_tree(source: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", "*.pyc"),
    )


def install_single_frame() -> None:
    mapping = {
        "alcnet": ("adapters/alcnet/pytorch", "models/alcnet/pytorch"),
        "isnet": ("adapters/isnet/unified", "models/isnet/unified"),
        "dnanet": ("adapters/dnanet/unified", "models/dnanet/unified"),
        "uiunet": ("adapters/uiunet/unified", "models/uiunet/unified"),
        "sctransnet": ("adapters/sctransnet/unified", "models/sctransnet/unified"),
        "mim_istd": ("adapters/mim_istd/unified", "models/mim_istd/unified"),
        "drpca_net": ("adapters/drpca_net/unified", "models/drpca_net/unified"),
        "bgm": ("adapters/bgm/unified", "models/bgm/unified"),
        "sam_spl": ("adapters/sam_spl/unified", "models/sam_spl/unified"),
        "dhif": ("adapters/dhif/unified", "models/dhif/unified"),
        "durd": ("adapters/durd/unified", "models/durd/unified"),
        "mshnet": ("adapters/mshnet/unified", "models/pconv/unified"),
    }
    for name, (source, destination) in mapping.items():
        copy_tree(ROOT / source, ROOT / destination)
        print(f"installed {name} adapter -> {destination}")


def apply_patch(checkout: Path, patch: Path) -> None:
    if not patch.exists() or not patch.read_text().strip():
        return
    check = subprocess.run(
        ["git", "-C", str(checkout), "apply", "--check", str(patch)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if check.returncode == 0:
        run(["git", "-C", str(checkout), "apply", str(patch)])
        return
    reverse = subprocess.run(
        ["git", "-C", str(checkout), "apply", "--reverse", "--check", str(patch)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if reverse.returncode != 0:
        raise RuntimeError(f"patch cannot be applied cleanly: {patch}\n{check.stderr}")
    print(f"already applied: {patch.name}")


def install_dynamic_range(payload: dict) -> None:
    patch_targets = {
        "yolov8": "patches/yolov8_flir.patch",
        "dq_detr": "patches/dq_detr_flir.patch",
        "rt_detr": "patches/rt_detr_flir.patch",
        "yolov8_pconv": "patches/yolov8_pconv.patch",
    }
    for name, relative in patch_targets.items():
        checkout = ROOT / payload["dynamic_range"][name]["destination"]
        apply_patch(checkout, ROOT / relative)
        overlay = ROOT / "overlays" / name
        if overlay.exists():
            copy_tree(overlay, checkout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--track", choices=("single-frame", "dynamic-range", "all"), default="all"
    )
    args = parser.parse_args()
    payload = json.loads(CONFIG.read_text())
    tracks = (
        ("single_frame", "dynamic_range")
        if args.track == "all"
        else (args.track.replace("-", "_"),)
    )
    for track in tracks:
        for name, item in payload[track].items():
            fetch(name, item)
    if "single_frame" in tracks:
        install_single_frame()
    if "dynamic_range" in tracks:
        install_dynamic_range(payload)
    print("bootstrap complete; no model weights were downloaded")


if __name__ == "__main__":
    main()
