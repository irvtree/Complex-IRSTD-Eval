#!/usr/bin/env python3
"""Train or evaluate MSHNet-PConv(4,3)+SDM on IRSTD_Combined_512."""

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
from torch.nn import functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

from dataset import IRSTDCombined512  # noqa: E402
from metrics import SourcewiseMetrics  # noqa: E402
from model_adapter import PConv, build_model  # noqa: E402

PCONV_COMMIT = "a801f043c83f73aa9af9ab2f689e59ebef928fc4"
MSHNET_COMMIT = "7c5194b8caeb3329ba8a67c75a6928d4dbeb3582"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/pconv_irstd_combined")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--variant", choices=("pconv", "mshnet"), default="pconv")
    parser.add_argument("--loss", choices=("sdm", "sls"), default="sdm")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--scheduler", choices=("none", "cosine"), default="none")
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--warm-epochs", type=int, default=5)
    parser.add_argument("--delta", type=float, default=0.5)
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


def location_loss(probability: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    batch, _, height, width = probability.shape
    x_index = torch.arange(width, device=probability.device, dtype=probability.dtype).view(1, 1, width) / width
    y_index = torch.arange(height, device=probability.device, dtype=probability.dtype).view(1, height, 1) / height
    loss = probability.new_zeros(())
    for index in range(batch):
        pred_x = (x_index * probability[index]).mean()
        pred_y = (y_index * probability[index]).mean()
        target_x = (x_index * target[index]).mean()
        target_y = (y_index * target[index]).mean()
        angle = (4 / torch.pi**2) * torch.square(
            torch.atan(pred_y / (pred_x + 1e-8)) - torch.atan(target_y / (target_x + 1e-8))
        )
        pred_length = torch.sqrt(pred_x.square() + pred_y.square() + 1e-8)
        target_length = torch.sqrt(target_x.square() + target_y.square() + 1e-8)
        length = torch.minimum(pred_length, target_length) / (torch.maximum(pred_length, target_length) + 1e-8)
        loss = loss + (1 - length + angle) / batch
    return loss


def sdm_loss(logits: torch.Tensor, target: torch.Tensor, warm_epochs: int, epoch: int, delta: float) -> torch.Tensor:
    probability = logits.float().sigmoid()
    target = target.float()
    intersection = (probability * target).sum((1, 2, 3))
    predicted = probability.sum((1, 2, 3))
    targets = target.sum((1, 2, 3))
    union_score = intersection / (predicted + targets - intersection).clamp_min(1e-7)
    if epoch <= warm_epochs:
        return 1 - union_score.mean()
    difference = ((predicted - targets) / 2).square()
    alpha = (torch.minimum(predicted, targets) + difference) / (
        torch.maximum(predicted, targets) + difference
    ).clamp_min(1e-7)
    scale_iou = alpha * union_score
    resolution_factor = 512 * 512 / (logits.shape[-2] * logits.shape[-1])
    beta = (targets * delta * resolution_factor / 81).clamp_max(delta).mean()
    return (1 + beta) * (1 - scale_iou.mean()) + (1 - beta) * location_loss(probability, target)


def sls_iou_loss(logits: torch.Tensor, target: torch.Tensor, warm_epochs: int, epoch: int) -> torch.Tensor:
    """Official MSHNet scale-and-location-sensitive IoU loss."""
    probability = logits.float().sigmoid()
    target = target.float()
    intersection = (probability * target).sum((1, 2, 3))
    predicted = probability.sum((1, 2, 3))
    targets = target.sum((1, 2, 3))
    union_score = intersection / (predicted + targets - intersection).clamp_min(1e-8)
    if epoch <= warm_epochs:
        return 1 - union_score.mean()
    difference = ((predicted - targets) / 2).square()
    alpha = (torch.minimum(predicted, targets) + difference) / (
        torch.maximum(predicted, targets) + difference
    ).clamp_min(1e-8)
    return 1 - (alpha * union_score).mean() + location_loss(probability, target)


def resize_target(target: torch.Tensor, logits: torch.Tensor) -> torch.Tensor:
    return F.interpolate(target, size=logits.shape[-2:], mode="nearest")


def combined_loss(outputs, target: torch.Tensor, warm_epochs: int, epoch: int,
                  delta: float, loss_name: str) -> torch.Tensor:
    auxiliary, final = outputs
    loss_fn = (
        (lambda logits, mask: sls_iou_loss(logits, mask, warm_epochs, epoch))
        if loss_name == "sls"
        else (lambda logits, mask: sdm_loss(logits, mask, warm_epochs, epoch, delta))
    )
    losses = [loss_fn(final, target)]
    losses.extend(loss_fn(logits, resize_target(target, logits)) for logits in auxiliary)
    return torch.stack(losses).mean()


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
        "num_workers": args.workers, "pin_memory": device.type == "cuda",
        "worker_init_fn": seed_worker, "persistent_workers": args.workers > 0,
    }
    train_loader = DataLoader(
        train_set, args.batch_size, shuffle=True, drop_last=True,
        generator=torch.Generator().manual_seed(args.seed), **common,
    )
    val_loader = DataLoader(val_set, args.val_batch_size, shuffle=False, drop_last=False, **common)
    return train_loader, val_loader


def checkpoint_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args) -> dict:
    return {
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler is not None else None, "epoch": epoch,
        "best_iou": best_iou, "best_niou": best_niou,
        "official_pconv_commit": PCONV_COMMIT, "official_mshnet_commit": MSHNET_COMMIT,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


def load_checkpoint(path: Path, model, optimizer, scheduler, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return payload


def train_epoch(model, loader, optimizer, device, amp, warm_epochs, epoch, delta,
                loss_name, grad_clip, max_batches) -> float:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = 0.0
    batches = 0
    deep_supervision = epoch > warm_epochs
    for images, masks, _, _ in (progress := tqdm(loader, desc="train", leave=False)):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(images, deep_supervision)
        with torch.autocast(device_type=device.type, enabled=False):
            loss = combined_loss(outputs, masks, warm_epochs, epoch, delta, loss_name)
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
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
def validate(model, loader, device, threshold, prediction_dir, max_batches) -> dict:
    model.eval()
    metrics = SourcewiseMetrics(threshold)
    if prediction_dir:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    for batch, (images, masks, sample_ids, sources) in enumerate(tqdm(loader, desc="val", leave=False), 1):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        probability = model(images, False)[1].sigmoid()
        metrics.update(probability, masks, sources)
        if prediction_dir:
            predictions = ((probability > threshold).byte() * 255).cpu().numpy()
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
    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader = make_loaders(args, device)
    model = build_model(args.variant).to(device)
    optimizer = torch.optim.Adagrad(model.parameters(), lr=args.lr)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
        if args.scheduler == "cosine" else None
    )
    start_epoch = 0
    best_iou = best_niou = -1.0
    resume_path = args.checkpoint if args.eval and args.checkpoint else args.resume
    if resume_path:
        payload = load_checkpoint(
            resume_path, model, None if args.eval else optimizer,
            None if args.eval else scheduler, device,
        )
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_iou = float(payload.get("best_iou", -1))
        best_niou = float(payload.get("best_niou", -1))
    info = {
        "device": str(device), "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "variant": args.variant,
        "pconv_layers": sum(isinstance(module, PConv) for module in model.modules()),
        "pconv_kernel_lengths": [4, 3] if args.variant == "pconv" else [],
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset), "input_size": [512, 512], "input_channels": 3,
        "physical_batch": args.batch_size, "normalization": "grayscale_to_rgb_imagenet",
        "architecture": (
            f"MSHNet-PConv(4,3)+{args.loss.upper()}"
            if args.variant == "pconv" else f"MSHNet+{args.loss.upper()}"
        ),
        "loss": args.loss,
        "pretrained_used": False,
        "official_pconv_commit": PCONV_COMMIT, "official_mshnet_commit": MSHNET_COMMIT,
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
        loss = train_epoch(
            model, train_loader, optimizer, device, args.amp, args.warm_epochs,
            epoch, args.delta, args.loss, args.grad_clip, args.max_train_batches,
        )
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches)
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "loss": loss, "seconds": time.time() - started, "metrics": results}
        with (args.output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True))
        is_best_iou, is_best_niou = iou > best_iou, niou > best_niou
        best_iou, best_niou = max(best_iou, iou), max(best_niou, niou)
        if scheduler is not None:
            scheduler.step()
        payload = checkpoint_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_best_iou:
            torch.save(payload, args.output_dir / "best_iou.pt")
        if is_best_niou:
            torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__":
    main()
