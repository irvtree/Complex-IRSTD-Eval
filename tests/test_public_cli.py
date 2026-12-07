from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]


def run(*arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, *arguments],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )


def test_single_frame_list_contains_exact_public_methods() -> None:
    result = run("tools/irstd_unified.py", "list")
    names = {line.split()[0] for line in result.stdout.splitlines()[1:]}
    assert names == {
        "alcnet", "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
        "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
    }


def test_single_frame_dry_run_needs_no_local_data() -> None:
    result = run(
        "tools/irstd_unified.py", "run", "--experiment", "cli_test",
        "--models", "alcnet", "--seeds", "42", "--gpus", "0", "--dry-run",
    )
    payload = json.loads(result.stdout)
    assert payload["preflight"]["skipped"] is True
    assert payload["tasks"][0]["model"] == "alcnet"


def test_bootstrap_mshnet_includes_declared_dependency() -> None:
    result = run(
        "scripts/bootstrap_upstreams.py", "--track", "single-frame",
        "--models", "mshnet", "--dry-run",
    )
    assert "pconv_source" in result.stdout
    assert "mshnet" in result.stdout


def test_environment_creation_has_safe_dry_run() -> None:
    result = run("scripts/create_envs.py", "--models", "alcnet", "--dry-run")
    assert "env create" in result.stdout
    assert "environment.yml" in result.stdout


def test_dynamic_matrix_dry_run_has_sixteen_jobs() -> None:
    result = run(
        "tools/run_flir_8method_training_matrix.py", "--gpus", "0,1",
        "--run-tag", "cli_test", "--dry-run",
    )
    payload = json.loads(result.stdout)
    assert len(payload["jobs"]) == 16
    assert {job["detector"] for job in payload["jobs"]} == {"pconv", "rtdetr"}
