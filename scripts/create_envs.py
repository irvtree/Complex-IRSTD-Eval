#!/usr/bin/env python3
"""Create the per-method Conda environments used by the single-frame benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
ENV_FILES = {
    "alcnet": ROOT / "adapters/alcnet/pytorch/environment.yml",
    **{
        name: ROOT / f"adapters/{name}/unified/environment.yml"
        for name in (
            "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
            "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
        )
    },
}


def parse_models(value: str) -> list[str]:
    if value == "all":
        return list(ENV_FILES)
    models = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(models) - set(ENV_FILES))
    if unknown:
        raise ValueError(f"unknown method names: {', '.join(unknown)}")
    if not models:
        raise ValueError("at least one method is required")
    return models


def environment_name(path: Path) -> str:
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("name:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"missing environment name in {path}")


def existing_environments(manager: str) -> set[str]:
    result = subprocess.run(
        [manager, "env", "list", "--json"], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
    )
    return {Path(path).name for path in json.loads(result.stdout).get("envs", [])}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", default="all", help="comma-separated names, or 'all'")
    parser.add_argument("--manager", choices=("auto", "conda", "mamba"), default="auto")
    parser.add_argument("--dry-run", action="store_true", help="print commands without creating environments")
    args = parser.parse_args()

    models = parse_models(args.models)
    manager = args.manager
    if manager == "auto":
        manager = "mamba" if shutil.which("mamba") else "conda"
    if not args.dry_run and not shutil.which(manager):
        parser.error(f"{manager!r} is not available; install Conda/Mamba or select another manager")

    existing = set() if args.dry_run else existing_environments(manager)
    for model in models:
        spec = ENV_FILES[model]
        name = environment_name(spec)
        command = [manager, "env", "create", "--file", str(spec)]
        if name in existing:
            print(f"[skip] {model}: environment {name!r} already exists")
        elif args.dry_run:
            print("+", " ".join(command))
        else:
            print(f"[create] {model}: {name}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
