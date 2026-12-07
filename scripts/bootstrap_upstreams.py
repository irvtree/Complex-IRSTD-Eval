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
SINGLE_FRAME_METHODS = (
    "alcnet", "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
    "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
)
SINGLE_FRAME_DEPENDENCIES = {"mshnet": ("pconv_source", "mshnet")}


def run(command: list[str], cwd: Path | None = None) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def parse_names(value: str, allowed: tuple[str, ...]) -> list[str]:
    if value == "all":
        return list(allowed)
    names = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ValueError(f"unknown method names: {', '.join(unknown)}")
    if not names:
        raise ValueError("at least one method is required")
    return names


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


def install_single_frame(methods: list[str]) -> None:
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
        "mshnet": ("adapters/mshnet/unified", "models/mshnet/unified"),
    }
    for name in methods:
        source, destination = mapping[name]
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
    parser.add_argument(
        "--models",
        default="all",
        help="comma-separated single-frame methods, or 'all' (default: all)",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="show repositories without cloning or patching"
    )
    args = parser.parse_args()
    payload = json.loads(CONFIG.read_text())
    methods = parse_names(args.models, SINGLE_FRAME_METHODS)
    if args.track == "dynamic-range" and args.models != "all":
        parser.error("--models applies only to the single-frame track")
    tracks = (
        ("single_frame", "dynamic_range")
        if args.track == "all"
        else (args.track.replace("-", "_"),)
    )
    repositories: list[tuple[str, dict[str, str]]] = []
    if "single_frame" in tracks:
        keys: list[str] = []
        for method in methods:
            keys.extend(SINGLE_FRAME_DEPENDENCIES.get(method, (method,)))
        repositories.extend((name, payload["single_frame"][name]) for name in dict.fromkeys(keys))
    if "dynamic_range" in tracks:
        repositories.extend(payload["dynamic_range"].items())
    if args.dry_run:
        for name, item in repositories:
            print(f"{name:16s} {item['commit']:12s} -> {item['destination']}")
        return
    for name, item in repositories:
        fetch(name, item)
    if "single_frame" in tracks:
        install_single_frame(methods)
    if "dynamic_range" in tracks:
        install_dynamic_range(payload)
    print("bootstrap complete; no model weights were downloaded")


if __name__ == "__main__":
    main()
