#!/usr/bin/env python3
"""Fail when the publication tree contains private paths or forbidden artifacts."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
METHODS = {
    "alcnet", "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
    "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
}
FORBIDDEN_SUFFIXES = {
    ".pt", ".pth", ".ckpt", ".onnx", ".engine", ".params", ".tar", ".zip",
}
FORBIDDEN_TEXT = ("/home/zhanghong", "BEGIN OPENSSH PRIVATE KEY", "github_pat_")


def candidate_files() -> list[Path]:
    ignored_roots = {
        ".git", "models", "third_party", "logs", "outputs", "weights",
        "IRSTD_Combined", "IRSTD_Combined_512", "FLIR_ADAS", "source_datasets",
    }
    return [
        path for path in ROOT.rglob("*")
        if path.is_file() and not ignored_roots.intersection(path.relative_to(ROOT).parts)
        and path.name != "checksums.sha256"
    ]


def audit_files(errors: list[str]) -> None:
    for path in candidate_files():
        relative = path.relative_to(ROOT)
        if path.suffix.lower() in FORBIDDEN_SUFFIXES:
            errors.append(f"forbidden binary/archive: {relative}")
        if path.stat().st_size > 20 * 1024 * 1024:
            errors.append(f"file exceeds 20 MiB: {relative}")
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        for token in FORBIDDEN_TEXT if path.resolve() != Path(__file__).resolve() else ():
            if token in text:
                errors.append(f"private or secret-like token {token!r}: {relative}")


def audit_methods(errors: list[str]) -> None:
    payload = json.loads((ROOT / "single_frame/configs/methods.json").read_text())
    configured = set(payload["methods"])
    if configured != METHODS:
        errors.append(f"method configuration mismatch: {sorted(configured ^ METHODS)}")
    adapter_names = {
        path.name for path in (ROOT / "single_frame/methods").iterdir()
        if path.is_dir()
    }
    if adapter_names != METHODS:
        errors.append(f"adapter set mismatch: {sorted(adapter_names ^ METHODS)}")


def audit_split(errors: list[str]) -> None:
    metadata = ROOT / "data/metadata/irstd_combined_512"
    with (metadata / "manifest.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    train = {row["unified_id"] for row in rows if row["split"] == "train"}
    val = {row["unified_id"] for row in rows if row["split"] == "val"}
    expected = {"train": 3271, "val": 1381}
    if len(train) != expected["train"] or len(val) != expected["val"]:
        errors.append(f"split counts are train={len(train)}, val={len(val)}")
    if train & val:
        errors.append(f"train/val overlap contains {len(train & val)} IDs")
    for split, ids in (("train", train), ("val", val)):
        listed = set((metadata / "splits" / f"{split}.txt").read_text().splitlines())
        if listed != ids:
            errors.append(f"{split}.txt differs from manifest.csv")
    sources = {row["source"] for row in rows}
    if sources != {"irdst", "irstd1k", "nudtsirst", "sirstv2"}:
        errors.append(f"unexpected dataset sources: {sorted(sources)}")


def main() -> None:
    errors: list[str] = []
    audit_files(errors)
    audit_methods(errors)
    audit_split(errors)
    if (ROOT / "results").exists():
        errors.append("top-level results directory must not be published")
    if errors:
        raise SystemExit("release audit failed:\n- " + "\n- ".join(errors))
    print("release audit passed: 12 methods, fixed 3271/1381 split, no forbidden artifacts")


if __name__ == "__main__":
    main()
