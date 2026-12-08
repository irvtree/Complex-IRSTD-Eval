#!/usr/bin/env python3
"""Fetch pinned official implementations and install single-frame adapters."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "single_frame/configs/upstreams.json"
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
        "alcnet": ("single_frame/methods/alcnet", "models/alcnet/pytorch"),
        **{
            name: (f"single_frame/methods/{name}", f"models/{name}/unified")
            for name in SINGLE_FRAME_METHODS if name != "alcnet"
        },
    }
    for name in methods:
        source, destination = mapping[name]
        copy_tree(ROOT / source, ROOT / destination)
        print(f"installed {name} adapter -> {destination}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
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
    keys: list[str] = []
    for method in methods:
        keys.extend(SINGLE_FRAME_DEPENDENCIES.get(method, (method,)))
    repositories = [(name, payload[name]) for name in dict.fromkeys(keys)]
    if args.dry_run:
        for name, item in repositories:
            print(f"{name:16s} {item['commit']:12s} -> {item['destination']}")
        return
    for name, item in repositories:
        fetch(name, item)
    install_single_frame(methods)
    print("bootstrap complete; no model weights were downloaded")


if __name__ == "__main__":
    main()
