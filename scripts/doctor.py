#!/usr/bin/env python3
"""Check whether a local checkout is ready to run the selected experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[1]
METHODS = (
    "alcnet", "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
    "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
)
ENVIRONMENTS = {
    "alcnet": "irstd_alcnet", "isnet": "irstd_isnet", "dnanet": "irstd_dnanet",
    "uiunet": "irstd_uiunet", "sctransnet": "irstd_sctransnet",
    "mim_istd": "irstd_mim_istd", "drpca_net": "irstd_drpca_net",
    "bgm": "irstd_bgm", "sam_spl": "irstd_sam_spl", "dhif": "irstd_dhif",
    "durd": "irstd_durd", "mshnet": "irstd_mshnet",
}
SAM_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"


def parse_models(value: str) -> list[str]:
    if value == "all":
        return list(METHODS)
    models = [item.strip() for item in value.split(",") if item.strip()]
    unknown = sorted(set(models) - set(METHODS))
    if unknown:
        raise ValueError(f"unknown method names: {', '.join(unknown)}")
    return models


def conda_environments() -> dict[str, Path]:
    conda = shutil.which("conda") or shutil.which("mamba")
    if not conda:
        return {}
    result = subprocess.run(
        [conda, "env", "list", "--json"], text=True,
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=False,
    )
    if result.returncode:
        return {}
    return {Path(path).name: Path(path) for path in json.loads(result.stdout).get("envs", [])}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Report:
    def __init__(self) -> None:
        self.errors = 0

    def check(self, ok: bool, label: str, detail: str) -> None:
        print(f"[{'ok' if ok else 'missing'}] {label}: {detail}")
        if not ok:
            self.errors += 1


def check_single_frame(report: Report, models: list[str]) -> None:
    payload = json.loads((ROOT / "configs/upstreams.json").read_text())
    envs = conda_environments()
    env_root = os.environ.get("IRSTD_ENV_ROOT")
    if env_root:
        envs.update({name: Path(env_root) / name for name in ENVIRONMENTS.values()})

    for model in models:
        destination = ROOT / payload["single_frame"][model]["destination"]
        adapter = destination / ("pytorch/train.py" if model == "alcnet" else "unified/train.py")
        report.check(adapter.is_file(), f"{model} source", str(adapter.relative_to(ROOT)))
        env = envs.get(ENVIRONMENTS[model])
        python = env / "bin/python" if env else Path("/")
        report.check(python.is_file(), f"{model} environment", ENVIRONMENTS[model])

    if "mshnet" in models:
        dependency = ROOT / payload["single_frame"]["pconv_source"]["destination"]
        report.check((dependency / "model/APConv.py").is_file(), "MSHNet SD-loss dependency",
                     str(dependency.relative_to(ROOT)))

    data = Path(os.environ.get("IRSTD_DATA_ROOT", ROOT / "datasets/IRSTD_Combined_512"))
    train = data / "splits/train.txt"
    val = data / "splits/val.txt"
    train_count = len(train.read_text().splitlines()) if train.is_file() else 0
    val_count = len(val.read_text().splitlines()) if val.is_file() else 0
    report.check(train_count == 3271 and val_count == 1381, "IRSTD dataset", f"{data} ({train_count}/{val_count})")
    report.check((data / "checksums.sha256").is_file(), "IRSTD checksums", str(data / "checksums.sha256"))

    if "sam_spl" in models:
        checkpoint = ROOT / "models/sam_spl/sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt"
        valid = checkpoint.is_file() and sha256(checkpoint) == SAM_SHA256
        report.check(valid, "SAM2.1 Hiera-Tiny", str(checkpoint.relative_to(ROOT)))


def check_dynamic_range(report: Report) -> None:
    payload = json.loads((ROOT / "configs/upstreams.json").read_text())["dynamic_range"]
    for name, item in payload.items():
        destination = ROOT / item["destination"]
        report.check((destination / ".git").exists(), f"{name} source", item["destination"])
    data = Path(os.environ.get("FLIR_DATA_ROOT", ROOT / "datasets/FLIR_ADAS"))
    train = data / "processed/images/train"
    val = data / "processed/images/val"
    train_count = len(list(train.glob("*"))) if train.is_dir() else 0
    val_count = len(list(val.glob("*"))) if val.is_dir() else 0
    report.check(train_count == 10742 and val_count == 1144, "cleaned FLIR ADAS v2", f"{data} ({train_count}/{val_count})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("single-frame", "dynamic-range", "all"), default="single-frame")
    parser.add_argument("--models", default="all", help="comma-separated single-frame methods, or 'all'")
    args = parser.parse_args()
    models = parse_models(args.models)

    report = Report()
    report.check(shutil.which("git") is not None, "Git", shutil.which("git") or "not found")
    gpu = subprocess.run(["nvidia-smi", "-L"], text=True, stdout=subprocess.PIPE,
                         stderr=subprocess.DEVNULL, check=False) if shutil.which("nvidia-smi") else None
    report.check(gpu is not None and gpu.returncode == 0, "NVIDIA GPU", gpu.stdout.strip() if gpu and not gpu.returncode else "not detected")
    if args.track in ("single-frame", "all"):
        check_single_frame(report, models)
    if args.track in ("dynamic-range", "all"):
        check_dynamic_range(report)
    if report.errors:
        raise SystemExit(f"\n{report.errors} required item(s) are missing; see docs/getting_started.md")
    print("\nReady to run the selected experiments.")


if __name__ == "__main__":
    main()
