#!/usr/bin/env python3
"""Evaluate last checkpoints for official AGC and eight matched FLIR domains."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from finalize_flir_run import filtered_predictions


ROOT = Path(__file__).resolve().parents[1]
ENV_ROOT = Path(os.environ.get("IRSTD_ENV_ROOT", Path.home() / "anaconda3/envs"))
RT_SOURCE = ROOT / "models/rt_detr/rtdetr_pytorch"
PCONV_SOURCE = ROOT / "models/yolov8_pconv"


@dataclass(frozen=True)
class Job:
    method: str
    slug: str
    model: str
    run_dir: Path
    checkpoint: Path
    data_config: Path | None
    rt_config: Path | None
    ground_truth: Path


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jobs() -> list[Job]:
    processed = ROOT / "datasets/FLIR_ADAS/processed"
    domains = [
        ("官方默认 8-bit（AGC）", "official_agc", None),
        ("Min–max", "minmax", "minmax_linear"),
        ("P1–P99", "p01p99", "percentile_p01_p99"),
        ("Gamma（γ=0.5）", "gamma05", "gamma_exp05"),
        ("CLAHE", "clahe", "clahe_clip2_tile8"),
        ("Guided DDE", "guided_dde", "guided_filter_dde"),
        ("Gradient-domain", "gradient_domain", "gradient_domain_zhang2014"),
        ("DRCE-LOC", "drce", "drce_loc_2023"),
        ("Fieldscale", "fieldscale", "fieldscale"),
    ]
    result: list[Job] = []
    for method, slug, dataset_name in domains:
        if slug == "official_agc":
            pconv_run = ROOT / "logs/yolov8_pconv/flir_v2_pconv_seed42_20260718_150000"
            rt_run = ROOT / "logs/rtdetr/flir_v2_seed42_20260713_182806"
            data_config = processed / "flir_yolo.yaml"
            ground_truth = processed / "annotations/instances_val.json"
            rt_config = RT_SOURCE / "configs/rtdetr/rtdetr_r18vd_flir.yml"
        else:
            date = "20260720" if slug in {"drce", "fieldscale"} else "20260731"
            pconv_run = ROOT / f"logs/yolov8_pconv/flir_{slug}_pconv_seed42_{date}"
            rt_run = ROOT / f"logs/rtdetr_matched/flir_{slug}_rtdetr_seed42_{date}"
            dataset = ROOT / "datasets/FLIR_ADAS/matched" / str(dataset_name)
            data_config = dataset / "flir_yolo.yaml"
            ground_truth = dataset / "annotations/instances_val.json"
            rt_config = rt_run / "resolved_config.yml"
        result.extend(
            [
                Job(
                    method, slug, "YOLOv8-PConv", pconv_run,
                    pconv_run / "weights/last.pt", data_config, None, ground_truth,
                ),
                Job(
                    method, slug, "RT-DETR-R18", rt_run,
                    rt_run / "checkpoint.pth", None, rt_config, ground_truth,
                ),
            ]
        )
    return result


def run_logged(command: list[str], cwd: Path, env: dict[str, str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"[{now()}] START {' '.join(command)}\n")
        process = subprocess.run(
            command, cwd=cwd, env=env, stdout=log, stderr=subprocess.STDOUT,
            text=True, check=False,
        )
        log.write(f"[{now()}] EXIT code={process.returncode}\n")
    if process.returncode:
        raise RuntimeError(f"command failed with exit code {process.returncode}")


def evaluate(job: Job, gpu: int) -> dict:
    result_path = job.run_dir / "last_metrics.json"
    if result_path.is_file() and (job.run_dir / "LAST_EVAL_COMPLETED").is_file():
        return json.loads(result_path.read_text())
    for required in (job.checkpoint, job.ground_truth):
        if not required.is_file():
            raise FileNotFoundError(required)
    eval_dir = job.run_dir / "predictions/last_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    log_path = eval_dir / "console.log"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "MPLCONFIGDIR": f"/tmp/irstd_mpl_last_gpu{gpu}",
            "YOLO_CONFIG_DIR": f"/tmp/irstd_ultralytics_last_gpu{gpu}",
        }
    )
    if job.model == "YOLOv8-PConv":
        assert job.data_config is not None
        if not job.data_config.is_file():
            raise FileNotFoundError(job.data_config)
        env["PYTHONPATH"] = str(PCONV_SOURCE)
        command = [
            str(ENV_ROOT / "irstd_yolov8/bin/yolo"), "detect", "val",
            f"model={job.checkpoint}", f"data={job.data_config}", "imgsz=640", "batch=16",
            f"device={gpu}", "conf=0.001", "max_det=300", "save_json=True",
            f"project={job.run_dir / 'predictions'}", "name=last_eval", "exist_ok=True",
        ]
        run_logged(command, ROOT, env, log_path)
        raw_predictions = eval_dir / "predictions.json"
    else:
        assert job.rt_config is not None
        if not job.rt_config.is_file():
            raise FileNotFoundError(job.rt_config)
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        command = [
            str(ENV_ROOT / "irstd_rtdetr/bin/python"), "tools/train.py", "-c", str(job.rt_config),
            "--seed", "42", "--output-dir", str(eval_dir), "--resume", str(job.checkpoint),
            "--test-only",
        ]
        run_logged(command, RT_SOURCE, env, log_path)
        raw_predictions = eval_dir / "predictions/coco_predictions.json"
    if not raw_predictions.is_file():
        raise FileNotFoundError(raw_predictions)
    predictions = eval_dir / "coco_predictions_conf0001_maxdet300.json"
    prediction_count = filtered_predictions(raw_predictions, predictions, job.ground_truth)
    metrics_path = eval_dir / "coco_metrics.json"
    run_logged(
        [
            str(ENV_ROOT / "irstd_rtdetr/bin/python"),
            str(ROOT / "tools/evaluate_coco_small.py"), str(job.ground_truth), str(predictions),
            "--max-dets", "300", "--output", str(metrics_path),
        ],
        ROOT,
        env,
        log_path,
    )
    result = {
        "method": job.method,
        "slug": job.slug,
        "model": job.model,
        "gpu": gpu,
        "evaluated_at": now(),
        "checkpoint": str(job.checkpoint),
        "checkpoint_sha256": sha256(job.checkpoint),
        "prediction_count": prediction_count,
        "protocol": {"confidence": 0.001, "max_dets": 300, "val_images": 1144},
        "metrics": json.loads(metrics_path.read_text()),
    }
    result_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    (job.run_dir / "LAST_EVAL_COMPLETED").write_text(now() + "\n")
    (job.run_dir / "LAST_EVAL_FAILED").unlink(missing_ok=True)
    return result


def worker(gpu: int, assigned: list[Job]) -> list[dict]:
    results = []
    for job in assigned:
        try:
            results.append(evaluate(job, gpu))
        except Exception as error:
            (job.run_dir / "LAST_EVAL_FAILED").write_text(
                f"{now()} {type(error).__name__}: {error}\n"
            )
            raise
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 2, 4, 5, 6, 7])
    args = parser.parse_args()
    all_jobs = jobs()
    for job in all_jobs:
        if not job.checkpoint.is_file():
            raise FileNotFoundError(job.checkpoint)
    assignments = {gpu: all_jobs[index :: len(args.gpus)] for index, gpu in enumerate(args.gpus)}
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as executor:
        futures = {executor.submit(worker, gpu, assigned): gpu for gpu, assigned in assignments.items()}
        for future in as_completed(futures):
            results.extend(future.result())
    results.sort(key=lambda item: (item["model"], item["slug"]))
    output = ROOT / "reports/flir_preprocess_with_official_agc_last_20260801"
    output.mkdir(parents=True, exist_ok=True)
    (output / "evaluation_results.json").write_text(
        json.dumps({"generated_at": now(), "experiments": results}, ensure_ascii=False, indent=2) + "\n"
    )
    print(f"completed {len(results)}/{len(all_jobs)} last-checkpoint evaluations")


if __name__ == "__main__":
    main()
