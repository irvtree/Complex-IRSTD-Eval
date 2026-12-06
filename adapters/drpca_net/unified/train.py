#!/usr/bin/env python3
"""Train or evaluate official DRPCA-Net on IRSTD_Combined_512."""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

UNIFIED_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = UNIFIED_DIR.parent
ROOT = OFFICIAL_DIR.parents[1]
sys.path.insert(0, str(OFFICIAL_DIR))
sys.path.insert(0, str(UNIFIED_DIR))

from models.DRPCANet import DRPCANet  # noqa: E402
from dataset import IRSTDCombined512  # noqa: E402
from metrics import SourcewiseMetrics  # noqa: E402

OFFICIAL_COMMIT = "fe8250cf483674653ab38db31cee214d2a82b081"
OFFICIAL_WEIGHT_HASHES = {
    "IRSTD1K_mIoU_64.14.pkl": "31b0fdbfff195f1d284d9a5bd35a6d6a205e453d270095d0ffa3bb40dc6a1bdb",
    "NUDTIRSTD_mIoU_94.16.pkl": "27eb485f112b1149a6fbed7170a2b5f63f28c300cc33645dea459ea1b239d98e",
    "SIRSTAUG_mIoU_76.50.pkl": "03d631dbf4afd4e96d8b62b88c7cd7e1f9ac618939f22aa134d338efcb5445f9",
    "SIRSTv1_mIoU_75.52.pkl": "24d54bc1f6b741c75a79fddc600ea639a05f5bcf94ac15417e005e70e5642780",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/drpca_net_irstd_combined")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--poly-power", type=float, default=0.9)
    parser.add_argument("--reconstruction-weight", type=float, default=0.1)
    parser.add_argument("--bce-weight", type=float, default=0.0)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--amp-dtype", choices=("float16", "bfloat16"), default="float16")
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


def build_model() -> DRPCANet:
    return DRPCANet(stage_num=6, slayers=6, llayers=3, mlayers=5, channel=32, mode="train")


def soft_iou_loss(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1.0) -> torch.Tensor:
    probability = logits.float().sigmoid()
    intersection = (probability * target.float()).sum(dim=(1, 2, 3))
    union = probability.sum(dim=(1, 2, 3)) + target.float().sum(dim=(1, 2, 3)) - intersection
    return 1 - ((intersection + smooth) / (union + smooth)).mean()


def decomposition_loss(reconstruction, target_logits, image, mask, weight: float,
                       bce_weight: float = 0.0, positive_weight: float = 1.0) -> tuple[torch.Tensor, dict[str, float]]:
    target_loss = soft_iou_loss(target_logits, mask)
    target_bce = F.binary_cross_entropy_with_logits(
        target_logits.float(), mask.float(), pos_weight=target_logits.new_tensor(positive_weight))
    reconstruction_loss = F.mse_loss(reconstruction.float(), image.float())
    total = target_loss + bce_weight * target_bce + weight * reconstruction_loss
    return total, {"soft_iou": target_loss.item(), "target_bce": target_bce.item(),
                   "reconstruction_mse": reconstruction_loss.item()}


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


def train_epoch(model, loader, optimizer, device, args, epoch: int) -> dict[str, float]:
    model.train()
    amp_dtype = torch.bfloat16 if args.amp_dtype == "bfloat16" else torch.float16
    use_scaler = args.amp and amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    totals = {"total": 0.0, "soft_iou": 0.0, "target_bce": 0.0, "reconstruction_mse": 0.0}
    batches = 0
    total_steps = args.epochs * len(loader)
    for batch_index, (images, masks, _, _) in enumerate(progress := tqdm(loader, desc="train", leave=False)):
        step = epoch * len(loader) + batch_index
        lr = args.lr * max(0.0, 1 - step / total_steps) ** args.poly_power
        for group in optimizer.param_groups:
            group["lr"] = lr
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=args.amp):
            reconstruction, target_logits = model(images)
        with torch.autocast(device_type=device.type, enabled=False):
            loss, parts = decomposition_loss(reconstruction, target_logits, images, masks,
                                             args.reconstruction_weight, args.bce_weight, args.positive_weight)
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if use_scaler and scaler.get_scale() < scale_before:
            raise FloatingPointError("AMP skipped the optimizer update; rerun without --amp")
        batches += 1
        totals["total"] += loss.item()
        totals["soft_iou"] += parts["soft_iou"]
        totals["target_bce"] += parts["target_bce"]
        totals["reconstruction_mse"] += parts["reconstruction_mse"]
        progress.set_postfix(loss=f"{totals['total'] / batches:.4f}", lr=f"{lr:.2e}")
        if args.max_train_batches and batches >= args.max_train_batches:
            break
    if not batches:
        raise RuntimeError("Training loader produced no batches")
    return {name: value / batches for name, value in totals.items()}


@torch.inference_mode()
def validate(model, loader, device, threshold: float, prediction_dir: Path | None, max_batches: int,
             amp: bool = False, amp_dtype: str = "float16") -> dict:
    model.eval()
    metrics = SourcewiseMetrics(threshold)
    if prediction_dir:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    for batch, (images, masks, sample_ids, sources) in enumerate(tqdm(loader, desc="val", leave=False), 1):
        images, masks = images.to(device, non_blocking=True), masks.to(device, non_blocking=True)
        dtype = torch.bfloat16 if amp_dtype == "bfloat16" else torch.float16
        with torch.autocast(device_type=device.type, dtype=dtype, enabled=amp):
            _, target_logits = model(images)
        metrics.update(target_logits, masks, sources)
        if prediction_dir:
            predictions = ((target_logits.sigmoid() > threshold).byte() * 255).cpu().numpy()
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
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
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
        "stages": 6, "input_normalization": "divide_by_255", "official_source_commit": OFFICIAL_COMMIT,
        "pretrained_used": False, "excluded_official_weights": OFFICIAL_WEIGHT_HASHES,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(info, indent=2) + "\n")
    print(json.dumps(info, indent=2))
    if args.eval:
        results = validate(model, val_loader, device, args.threshold,
                           args.output_dir / "predictions" if args.save_predictions else None,
                           args.max_val_batches, args.amp, args.amp_dtype)
        (args.output_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2))
        return
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        losses = train_epoch(model, train_loader, optimizer, device, args, epoch)
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches,
                           args.amp, args.amp_dtype)
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {"epoch": epoch, "losses": losses, "seconds": time.time() - started, "metrics": results}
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
