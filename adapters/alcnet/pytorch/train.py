#!/usr/bin/env python3
"""Train or evaluate the PyTorch ALCNet port on IRSTD_Combined."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

from alcnet import ALCNet, SoftIoULoss
from dataset import IRSTDCombinedSegmentation
from metrics import SourcewiseMetrics


ROOT = Path(__file__).resolve().parents[3]
INPUT_SIZE = 512


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/alcnet_irstd_combined")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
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
    return args


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cudnn.deterministic = deterministic


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def resolve_device(value: str) -> torch.device:
    device = torch.device(value)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available; use --device cpu for a CPU run")
    return device


def make_loaders(args: argparse.Namespace, device: torch.device) -> tuple[DataLoader, DataLoader]:
    train_set = IRSTDCombinedSegmentation(
        args.data_root, "train", expected_size=INPUT_SIZE, training=True
    )
    val_set = IRSTDCombinedSegmentation(
        args.data_root, "val", expected_size=INPUT_SIZE, training=False
    )
    generator = torch.Generator().manual_seed(args.seed)
    common = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker,
        "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(val_set, batch_size=args.val_batch_size, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader


def checkpoint_payload(
    model: ALCNet,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    best_iou: float,
    best_niou: float,
    args: argparse.Namespace,
) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_iou": best_iou,
        "best_niou": best_niou,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "official_source_commit": "5f71be58e2b703505005a75edbdf780647540fee",
    }


def load_checkpoint(
    path: Path, model: ALCNet, optimizer: torch.optim.Optimizer | None, device: torch.device
) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Missing checkpoint: {path}")
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None and "optimizer" in payload:
        optimizer.load_state_dict(payload["optimizer"])
    return payload


def train_one_epoch(
    model: ALCNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SoftIoULoss,
    device: torch.device,
    amp: bool,
    max_batches: int,
) -> float:
    model.train()
    total_loss = 0.0
    batches = 0
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    progress = tqdm(loader, desc="train", leave=False)
    for images, masks, _, _ in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            logits = model(images)
            loss = criterion(logits, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item()
        batches += 1
        progress.set_postfix(loss=f"{total_loss / batches:.4f}")
        if max_batches and batches >= max_batches:
            break
    if not batches:
        raise RuntimeError("Training loader produced no batches")
    return total_loss / batches


@torch.inference_mode()
def validate(
    model: ALCNet,
    loader: DataLoader,
    device: torch.device,
    threshold: float,
    output_dir: Path | None,
    max_batches: int,
) -> dict[str, dict[str, float | int]]:
    model.eval()
    metrics = SourcewiseMetrics(threshold)
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
    progress = tqdm(loader, desc="val", leave=False)
    for batch_index, (images, masks, sample_ids, sources) in enumerate(progress, start=1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        logits = model(images)
        metrics.update(logits, masks, sources)
        if output_dir is not None:
            predictions = ((logits.sigmoid() > threshold).to(torch.uint8) * 255).cpu().numpy()
            for prediction, sample_id in zip(predictions, sample_ids):
                Image.fromarray(prediction[0], mode="L").save(output_dir / f"{sample_id}.png")
        overall = metrics.compute()["overall"]
        progress.set_postfix(iou=f"{overall['iou']:.4f}", niou=f"{overall['niou']:.4f}")
        if max_batches and batch_index >= max_batches:
            break
    return metrics.compute()


def append_jsonl(path: Path, payload: dict) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed, args.deterministic)
    device = resolve_device(args.device)
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires a CUDA device")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, device)
    model = ALCNet(blocks=args.blocks).to(device)
    criterion = SoftIoULoss()
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    start_epoch = 0
    best_iou = 0.0
    best_niou = 0.0

    resume_path = args.checkpoint if args.eval and args.checkpoint else args.resume
    if resume_path is not None:
        payload = load_checkpoint(resume_path, model, None if args.eval else optimizer, device)
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_iou = float(payload.get("best_iou", 0.0))
        best_niou = float(payload.get("best_niou", 0.0))

    model_parameters = sum(parameter.numel() for parameter in model.parameters())
    run_info = {
        "device": str(device),
        "parameters": model_parameters,
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "input_size": [INPUT_SIZE, INPUT_SIZE],
        "official_source_commit": "5f71be58e2b703505005a75edbdf780647540fee",
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(run_info, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(run_info, indent=2))

    if args.eval:
        prediction_dir = args.output_dir / "predictions" if args.save_predictions else None
        results = validate(model, val_loader, device, args.threshold, prediction_dir, args.max_val_batches)
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(results, indent=2))
        return

    log_path = args.output_dir / "metrics.jsonl"
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, device, args.amp, args.max_train_batches
        )
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches)
        iou = float(results["overall"]["iou"])
        niou = float(results["overall"]["niou"])
        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "seconds": time.time() - started,
            "metrics": results,
        }
        append_jsonl(log_path, record)
        print(json.dumps(record, sort_keys=True))

        is_best_iou = iou > best_iou
        is_best_niou = niou > best_niou
        best_iou = max(best_iou, iou)
        best_niou = max(best_niou, niou)
        payload = checkpoint_payload(model, optimizer, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_best_iou:
            torch.save(payload, args.output_dir / "best_iou.pt")
        if is_best_niou:
            torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__":
    main()
