#!/usr/bin/env python3
"""Train or evaluate official DNANet on IRSTD_Combined_512."""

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

from model.model_DNANet import DNANet, Res_CBAM_block  # noqa: E402
from dataset import IRSTDCombined512  # noqa: E402
from metrics import SourcewiseMetrics  # noqa: E402

OFFICIAL_COMMIT = "21584be00d19bc3080c78deee0953af250bed99b"
FILTERS = [16, 32, 64, 128, 256]
BLOCKS = [2, 2, 2, 2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/dnanet_irstd_combined")
    parser.add_argument("--epochs", type=int, default=1500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--val-batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--min-lr", type=float, default=1e-5)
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


def build_model() -> DNANet:
    return DNANet(1, 3, Res_CBAM_block, BLOCKS, FILTERS, deep_supervision=True)


def soft_iou_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    prediction = logits.sigmoid()
    intersection = (prediction * target).sum()
    return 1 - (intersection + 1) / (prediction.sum() + target.sum() - intersection + 1)


def deep_supervision_loss(outputs: list[torch.Tensor], target: torch.Tensor) -> torch.Tensor:
    return torch.stack([soft_iou_loss(output, target) for output in outputs]).mean()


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


def checkpoint_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args) -> dict:
    return {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "epoch": epoch,
        "best_iou": best_iou,
        "best_niou": best_niou,
        "official_source_commit": OFFICIAL_COMMIT,
        "architecture": "DNANet-ResNet-18-channel-three-deep-supervision",
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


def load_checkpoint(path: Path, model, optimizer, scheduler, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
        if "scheduler" in payload:
            scheduler.load_state_dict(payload["scheduler"])
    return payload


def train_epoch(model, loader, optimizer, device, amp: bool, max_batches: int) -> float:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = 0.0
    batches = 0
    for images, masks, _, _ in (progress := tqdm(loader, desc="train", leave=False)):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(images)
            loss = deep_supervision_loss(outputs, masks)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batches += 1
        total += loss.item()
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
        logits = model(images)[-1]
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
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; use --device cpu")
    if args.amp and device.type != "cuda":
        raise ValueError("--amp requires CUDA")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, device)
    model = build_model().to(device)
    model.apply(lambda module: torch.nn.init.xavier_normal_(module.weight) if isinstance(module, torch.nn.Conv2d) else None)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.min_lr)
    start_epoch = 0
    best_iou = best_niou = 0.0
    resume_path = args.checkpoint if args.eval and args.checkpoint else args.resume
    if resume_path:
        payload = load_checkpoint(resume_path, model, None if args.eval else optimizer, scheduler, device)
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_iou = float(payload.get("best_iou", 0))
        best_niou = float(payload.get("best_niou", 0))
    info = {
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "input_size": [512, 512],
        "architecture": "DNANet-ResNet-18-channel-three-deep-supervision",
        "official_source_commit": OFFICIAL_COMMIT,
        "official_pretrained_used": False,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    if args.eval:
        results = validate(
            model, val_loader, device, args.threshold,
            args.output_dir / "predictions" if args.save_predictions else None, args.max_val_batches,
        )
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))
        return
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, device, args.amp, args.max_train_batches)
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches)
        scheduler.step()
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {
            "epoch": epoch, "train_loss": train_loss, "lr": optimizer.param_groups[0]["lr"],
            "seconds": time.time() - started, "metrics": results,
        }
        with (args.output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True))
        is_best_iou, is_best_niou = iou > best_iou, niou > best_niou
        best_iou, best_niou = max(best_iou, iou), max(best_niou, niou)
        payload = checkpoint_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_best_iou:
            torch.save(payload, args.output_dir / "best_iou.pt")
        if is_best_niou:
            torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__":
    main()
