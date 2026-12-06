#!/usr/bin/env python3
"""Train or evaluate ISNet on IRSTD_Combined."""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import IRSTDCombined
from metrics import SourcewiseMetrics
from model import GradientMagnitude, ISNet, initialize_official, isnet_loss

ROOT = Path(__file__).resolve().parents[3]
OFFICIAL_COMMIT = "c5a7548a9abca04208fdf7bd5a5ee97e33cc056d"
INPUT_SIZE = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/isnet_irstd_combined")
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--blocks-per-layer", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scheduler-t-max", type=int, default=30)
    parser.add_argument("--segmentation-bce-weight", type=float, default=0.0)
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
    if args.amp:
        parser.error("--amp is disabled: official FP32 is required for stable ISNet DCN/edge-loss updates")
    return args


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(_: int) -> None:
    seed = torch.initial_seed() % 2**32
    random.seed(seed); np.random.seed(seed)


def make_loaders(args: argparse.Namespace, device: torch.device) -> tuple[DataLoader, DataLoader]:
    train_set = IRSTDCombined(args.data_root, "train", INPUT_SIZE, True)
    val_set = IRSTDCombined(args.data_root, "val", INPUT_SIZE, False)
    common = {"num_workers": args.workers, "pin_memory": device.type == "cuda", "worker_init_fn": seed_worker,
              "persistent_workers": args.workers > 0}
    train = DataLoader(train_set, args.batch_size, shuffle=True, drop_last=True,
                       generator=torch.Generator().manual_seed(args.seed), **common)
    val = DataLoader(val_set, args.val_batch_size, shuffle=False, drop_last=False, **common)
    return train, val


def save_payload(model: ISNet, optimizer: torch.optim.Optimizer, scheduler: torch.optim.lr_scheduler.LRScheduler,
                 epoch: int, best_iou: float, best_niou: float, args: argparse.Namespace) -> dict:
    return {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
            "epoch": epoch, "best_iou": best_iou, "best_niou": best_niou, "official_source_commit": OFFICIAL_COMMIT,
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}


def load(path: Path, model: ISNet, optimizer: torch.optim.Optimizer | None, scheduler, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload: scheduler.load_state_dict(payload["scheduler"])
    return payload


def train_epoch(model: ISNet, gradient: GradientMagnitude, loader: DataLoader, optimizer, device: torch.device,
                amp: bool, max_batches: int, bce_weight: float, positive_weight: float) -> dict[str, float]:
    model.train(); totals = {"loss": 0.0, "segmentation": 0.0, "segmentation_iou": 0.0,
                             "segmentation_bce": 0.0, "edge": 0.0}; batches = 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    for images, masks, _, _ in (progress := tqdm(loader, desc="train", leave=False)):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits, edge = model(images, gradient(images))
        # Probability-form BCE is intentionally kept from the official recipe;
        # compute all loss terms in FP32 because PyTorch disallows BCE autocast.
        with torch.autocast(device_type=device.type, enabled=False):
            loss, parts = isnet_loss(logits.float(), edge.float(), masks.float(), gradient,
                                     bce_weight, positive_weight)
        scaler.scale(loss).backward(); scaler.step(optimizer); scaler.update(); batches += 1
        totals["loss"] += loss.item()
        for name in ("segmentation", "segmentation_iou", "segmentation_bce", "edge"):
            totals[name] += parts[name].item()
        progress.set_postfix(loss=f"{totals['loss'] / batches:.4f}")
        if max_batches and batches >= max_batches: break
    if not batches: raise RuntimeError("Training loader produced no batches")
    return {name: value / batches for name, value in totals.items()}


@torch.inference_mode()
def validate(model: ISNet, gradient: GradientMagnitude, loader: DataLoader, device: torch.device,
             threshold: float, prediction_dir: Path | None, max_batches: int) -> dict:
    model.eval(); metrics = SourcewiseMetrics(threshold)
    if prediction_dir: prediction_dir.mkdir(parents=True, exist_ok=True)
    for batch, (images, masks, sample_ids, sources) in enumerate(tqdm(loader, desc="val", leave=False), 1):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        logits, _ = model(images, gradient(images)); metrics.update(logits, masks, sources)
        if prediction_dir:
            predictions = ((logits.sigmoid() > threshold).byte() * 255).cpu().numpy()
            for prediction, sample_id in zip(predictions, sample_ids):
                Image.fromarray(prediction[0], mode="L").save(prediction_dir / f"{sample_id}.png")
        if max_batches and batch >= max_batches: break
    return metrics.compute()


def main() -> None:
    args = parse_args(); seed_everything(args.seed, args.deterministic); device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available(): raise RuntimeError("CUDA unavailable; use --device cpu")
    if args.amp and device.type != "cuda": raise ValueError("--amp requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, device)
    model, gradient = ISNet(args.blocks_per_layer), GradientMagnitude().to(device)
    model.apply(initialize_official)
    model = model.to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.scheduler_t_max)
    start_epoch = 0; best_iou = best_niou = 0.0
    checkpoint = args.checkpoint if args.eval and args.checkpoint else args.resume
    if checkpoint:
        payload = load(checkpoint, model, None if args.eval else optimizer, scheduler, device)
        start_epoch = int(payload.get("epoch", -1)) + 1; best_iou = float(payload.get("best_iou", 0)); best_niou = float(payload.get("best_niou", 0))
    info = {"device": str(device), "parameters": sum(p.numel() for p in model.parameters()),
            "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
            "input_size": [INPUT_SIZE, INPUT_SIZE],
            "official_source_commit": OFFICIAL_COMMIT, "dcn_backend": "torchvision.ops.deform_conv2d",
            "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    (args.output_dir / "run_config.json").write_text(json.dumps(info, indent=2) + "\n"); print(json.dumps(info, indent=2))
    if args.eval:
        results = validate(model, gradient, val_loader, device, args.threshold,
                           args.output_dir / "predictions" if args.save_predictions else None, args.max_val_batches)
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n"); print(json.dumps(results, indent=2)); return
    for epoch in range(start_epoch, args.epochs):
        started = time.time(); losses = train_epoch(model, gradient, train_loader, optimizer, device, args.amp,
                                                    args.max_train_batches, args.segmentation_bce_weight,
                                                    args.positive_weight)
        results = validate(model, gradient, val_loader, device, args.threshold, None, args.max_val_batches); scheduler.step()
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - started, "losses": losses, "metrics": results}
        with (args.output_dir / "metrics.jsonl").open("a") as handle: handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True)); is_iou, is_niou = iou > best_iou, niou > best_niou
        best_iou, best_niou = max(best_iou, iou), max(best_niou, niou)
        payload = save_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_iou: torch.save(payload, args.output_dir / "best_iou.pt")
        if is_niou: torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__": main()
