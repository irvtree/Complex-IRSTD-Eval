from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[2]


def test_dynamic_matrix_dry_run_has_sixteen_jobs() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "dynamic_range/tools/run_flir_8method_training_matrix.py",
            "--gpus", "0,1", "--run-tag", "cli_test", "--dry-run",
        ],
        cwd=ROOT,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    )
    payload = json.loads(result.stdout)
    assert len(payload["jobs"]) == 16
    assert {job["detector"] for job in payload["jobs"]} == {"pconv", "rtdetr"}
