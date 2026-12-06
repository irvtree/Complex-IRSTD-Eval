#!/usr/bin/env python3
"""Train or evaluate official MiM-ISTD on IRSTD_Combined_512."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

UNIFIED_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = UNIFIED_DIR.parent
ROOT = OFFICIAL_DIR.parents[1]
sys.path.insert(0, str(OFFICIAL_DIR))
sys.path.insert(0, str(UNIFIED_DIR))

try:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn as _selective_scan_fn  # noqa: F401,E402
except Exception as error:
    raise RuntimeError("MiM-ISTD could not load the mamba-ssm selective-scan extension") from error

from mim_network import MiM  # noqa: E402
from dataset import IRSTDCombined512, TRAIN_MEAN, TRAIN_STD  # noqa: E402
from metrics import SourcewiseMetrics  # noqa: E402

OFFICIAL_COMMIT = "b1cace9bf4c682456b351682f608d4f3e701e42d"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/mim_istd_irstd_combined")
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.06)
    parser.add_argument("--weight-decay", type=float, default=0.0004)
    parser.add_argument("--bce-weight", type=float, default=0.0)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--eval", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--max-train-batches", type=int, default=0, help=argparse.SUPPRESS)
    parser.add_argument("--max-val-batches", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.eval and not (args.checkpoint or args.resume):
        parser.error("--eval requires --checkpoint or --resume")
    if args.device == "cpu":
        parser.error("MiM-ISTD requires the CUDA selective-scan extension")
    if args.grad_accum_steps < 1:
        parser.error("--grad-accum-steps must be at least 1")
    return args


def build_model() -> MiM:
    # The released constructor example is stale. These channels match the
    # fixed [32, 64, 128, 256] encoder outputs in the official network.
    return MiM(layer_blocks=[2, 2, 2], channels=[16, 32, 64, 128, 256])


def dice_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probability = logits.float().sigmoid().flatten(1)
    target = target.float().flatten(1)
    intersection = (probability * target).sum(1)
    score = (2 * intersection + smooth) / (probability.sum(1) + target.sum(1) + smooth)
    return (1 - score).mean()


def hybrid_loss(logits: torch.Tensor, target: torch.Tensor, bce_weight: float,
                positive_weight: float) -> torch.Tensor:
    bce = torch.nn.functional.binary_cross_entropy_with_logits(
        logits.float(), target.float(), pos_weight=logits.new_tensor(positive_weight))
    return dice_loss(logits, target) + bce_weight * bce


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def make_loaders(args: argparse.Namespace, device: torch.device) -> tuple[DataLoader, DataLoader]:
    train_set = IRSTDCombined512(args.data_root, "train", True)
    val_set = IRSTDCombined512(args.data_root, "val", False)
    common = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_set, args.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed), **common,
    )
    val_loader = DataLoader(val_set, args.val_batch_size, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader


def checkpoint_payload(model, optimizer, epoch, best_iou, best_niou, args) -> dict:
    return {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch,
        "best_iou": best_iou, "best_niou": best_niou, "official_source_commit": OFFICIAL_COMMIT,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


def load_checkpoint(path: Path, model, optimizer, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def train_epoch(model, loader, optimizer, device, amp: bool, max_batches: int,
                bce_weight: float, positive_weight: float, grad_accum_steps: int) -> float:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = 0.0
    batches = 0
    optimizer.zero_grad(set_to_none=True)
    effective_batches = min(len(loader), max_batches) if max_batches else len(loader)
    for images, masks, _, _ in (progress := tqdm(loader, desc="train", leave=False)):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=amp):
            logits = model(images)
        with torch.autocast(device_type="cuda", enabled=False):
            loss = hybrid_loss(logits, masks, bce_weight, positive_weight)
        scaler.scale(loss / grad_accum_steps).backward()
        batches += 1
        total += loss.item()
        if batches % grad_accum_steps == 0 or batches == effective_batches:
            scale_before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if amp and scaler.get_scale() < scale_before:
                raise FloatingPointError("AMP skipped the optimizer update; rerun without --amp")
        progress.set_postfix(loss=f"{total / batches:.4f}")
        if max_batches and batches >= max_batches:
            break
    if not batches:
        raise RuntimeError("Training loader produced no batches")
    return total / batches


@torch.inference_mode()
def validate(model, loader, device, threshold: float, prediction_dir: Path | None, max_batches: int) -> dict:
    model.eval()
    metrics = SourcewiseMetrics(threshold)
    if prediction_dir:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    for batch, (images, masks, sample_ids, sources) in enumerate(tqdm(loader, desc="val", leave=False), 1):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        logits = model(images)
        metrics.update(logits, masks, sources)
        if prediction_dir:
            predictions = ((logits.sigmoid() > threshold).byte() * 255).cpu().numpy()
            for prediction, sample_id in zip(predictions, sample_ids):
                Image.fromarray(prediction[0], mode="L").save(prediction_dir / f"{sample_id}.png")
        if max_batches and batch >= max_batches:
            break
    return metrics.compute()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, args.deterministic)
    device = torch.device(args.device)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; MiM-ISTD requires selective_scan_cuda")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, device)
    model = build_model().to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    best_iou = best_niou = -1.0
    resume_path = args.checkpoint if args.eval and args.checkpoint else args.resume
    if resume_path:
        payload = load_checkpoint(resume_path, model, None if args.eval else optimizer, device)
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_iou = float(payload.get("best_iou", -1))
        best_niou = float(payload.get("best_niou", -1))
    info = {
        "device": str(device), "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset), "input_size": [512, 512],
        "normalization": {"mean": TRAIN_MEAN, "std": TRAIN_STD, "source": "train_only"},
        "official_source_commit": OFFICIAL_COMMIT, "pretrained_used": False,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    if args.eval:
        results = validate(model, val_loader, device, args.threshold, args.output_dir / "predictions" if args.save_predictions else None, args.max_val_batches)
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))
        return
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        loss = train_epoch(model, train_loader, optimizer, device, args.amp, args.max_train_batches,
                           args.bce_weight, args.positive_weight, args.grad_accum_steps)
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches)
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {"epoch": epoch, "dice_loss": loss, "seconds": time.time() - started, "metrics": results}
        with (args.output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True))
        is_best_iou, is_best_niou = iou > best_iou, niou > best_niou
        best_iou, best_niou = max(best_iou, iou), max(best_niou, niou)
        payload = checkpoint_payload(model, optimizer, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_best_iou:
            torch.save(payload, args.output_dir / "best_iou.pt")
        if is_best_niou:
            torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__":
    main()
