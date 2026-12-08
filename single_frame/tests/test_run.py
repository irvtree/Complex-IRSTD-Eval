import importlib.util
import json
from pathlib import Path
import sys

import pytest


SPEC = importlib.util.spec_from_file_location(
    "irstd_unified", Path(__file__).resolve().parents[1] / "run.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_protocol_contains_all_methods_and_seeds():
    assert len(MODULE.METHODS) == 12
    assert set(MODULE.METHODS) == {
        "alcnet", "isnet", "dnanet", "uiunet", "sctransnet", "mim_istd",
        "drpca_net", "bgm", "sam_spl", "dhif", "durd", "mshnet",
    }
    assert MODULE.SEEDS == (42, 1337, 2727)
    assert all(method.epochs > 0 and method.batch_size > 0 for method in MODULE.METHODS.values())


def test_fresh_run_rejects_reused_directory(tmp_path):
    (tmp_path / "artifact").write_text("existing")
    with pytest.raises(RuntimeError, match="empty directory"):
        MODULE.validate_run_state(tmp_path, resume=False)


def test_resume_is_scoped_to_same_unfinished_run(tmp_path):
    (tmp_path / "last.pt").write_bytes(b"checkpoint")
    (tmp_path / "run_manifest.json").write_text(json.dumps({"run_dir": str(tmp_path.resolve())}))
    MODULE.validate_run_state(tmp_path, resume=True)
    (tmp_path / "COMPLETED").write_text("done")
    with pytest.raises(RuntimeError, match="completed"):
        MODULE.validate_run_state(tmp_path, resume=True)


def test_sam_command_never_accepts_task_pretrained_weight(tmp_path):
    command = MODULE.command_for(MODULE.METHODS["sam_spl"], tmp_path, 42, "0", False, False, False, False)
    assert "--checkpoint" not in command
    assert "--resume" not in command
    assert command[command.index("--seed") + 1] == "42"
    assert command[command.index("--threshold") + 1] == "0.5"


def test_audit_rejects_non_whitelisted_sam_hash(tmp_path):
    (tmp_path / "evaluation").mkdir()
    (tmp_path / "last.pt").write_bytes(b"checkpoint")
    (tmp_path / "COMPLETED").write_text("done")
    (tmp_path / "evaluation/eval_metrics.json").write_text("{}")
    manifest = {
        "seed": 42, "input_size": [512, 512], "model": "sam_spl",
        "initialization": {"task_weights": None, "random_trainable_parameters": True,
                           "generic_pretrained_sha256": "wrong"},
        "last_checkpoint_sha256": MODULE.sha256(tmp_path / "last.pt"),
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(manifest))
    assert "SAM checkpoint is not whitelisted" in MODULE.audit_one(tmp_path)
