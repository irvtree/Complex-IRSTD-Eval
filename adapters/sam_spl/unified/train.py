#!/usr/bin/env python3
"""Train or evaluate official SAM-SPL on IRSTD_Combined_512."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

UNIFIED_DIR = Path(__file__).resolve().parent
OFFICIAL_DIR = UNIFIED_DIR.parent
ROOT = OFFICIAL_DIR.parents[1]
sys.path.insert(0, str(OFFICIAL_DIR))
sys.path.insert(0, str(UNIFIED_DIR))

from sam_spl.base_model import make_adaptor  # noqa: E402
from dataset import IRSTDCombined512, TRAIN_MEAN, TRAIN_STD  # noqa: E402
from metrics import SourcewiseMetrics  # noqa: E402

OFFICIAL_COMMIT = "1bde7b510ba00eb0ba92a8705f37bac298070e66"
SAM_SHA256 = "7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69"


def load_official_adan():
    module_path = OFFICIAL_DIR / "training/Adan.py"
    spec = importlib.util.spec_from_file_location("sam_spl_official_adan", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load official Adan optimizer from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Adan


Adan = load_official_adan()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT / "datasets/IRSTD_Combined_512")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "logs/sam_spl_irstd_combined")
    parser.add_argument("--config", type=Path, default=OFFICIAL_DIR / "sam_spl/configs/spl_t.yaml")
    parser.add_argument("--sam-checkpoint", type=Path, default=OFFICIAL_DIR / "sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--val-batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eta-min", type=float, default=1e-6)
    parser.add_argument("--positive-weight", type=float, default=1.0)
    parser.add_argument("--dice-weight", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=0.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=2727)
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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_model(config_path: Path, sam_checkpoint: Path):
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not sam_checkpoint.is_file():
        raise FileNotFoundError(
            f"Missing SAM2.1 checkpoint: {sam_checkpoint}. See unified/README.md."
        )
    actual_hash = sha256(sam_checkpoint)
    if actual_hash != SAM_SHA256:
        raise ValueError(f"Unexpected SAM checkpoint SHA-256: {actual_hash}")
    config = yaml.safe_load(config_path.read_text())
    config["sam_ckpt_path"] = str(sam_checkpoint)
    model = make_adaptor(**config)
    model._freeze_encoder()
    return model


def multiscale_bce(
    outputs: list[torch.Tensor], target: torch.Tensor, positive_weight: float = 1.0,
    dice_weight: float = 0.0,
) -> torch.Tensor:
    target = target.float()
    pos_weight = target.new_tensor([positive_weight])
    total = target.new_zeros(())
    for output in outputs:
        logits = output.float()
        bce = F.binary_cross_entropy_with_logits(logits, target, pos_weight=pos_weight)
        probability = logits.sigmoid()
        intersection = (probability * target).sum((1, 2, 3))
        denominator = probability.sum((1, 2, 3)) + target.sum((1, 2, 3))
        dice = 1 - ((2 * intersection + 1) / (denominator + 1)).mean()
        total = total + bce + dice_weight * dice
    return total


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
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "epoch": epoch, "best_iou": best_iou, "best_niou": best_niou,
        "official_source_commit": OFFICIAL_COMMIT, "sam_checkpoint_sha256": SAM_SHA256,
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    }


def load_checkpoint(path: Path, model, optimizer, scheduler, device: torch.device) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    payload = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return payload


def train_epoch(model, loader, optimizer, device, amp: bool, max_batches: int,
                positive_weight: float, dice_weight: float, grad_clip: float) -> float:
    model.train()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    total = 0.0
    batches = 0
    for images, masks, _, _ in (progress := tqdm(loader, desc="train", leave=False)):
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=amp):
            outputs = model(images)
        with torch.autocast(device_type=device.type, enabled=False):
            loss = multiscale_bce(outputs, masks, positive_weight, dice_weight)
        scale_before = scaler.get_scale()
        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [parameter for group in optimizer.param_groups for parameter in group["params"]], grad_clip
            )
        scaler.step(optimizer)
        scaler.update()
        if amp and scaler.get_scale() < scale_before:
            raise FloatingPointError("AMP skipped the optimizer update; rerun without --amp")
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
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)
        probability = model(images)[0].sigmoid()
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
    model = build_model(args.config, args.sam_checkpoint).to(device)
    trainable_parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = Adan(trainable_parameters, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.eta_min)
    start_epoch = 0
    best_iou = best_niou = -1.0
    resume_path = args.checkpoint if args.eval and args.checkpoint else args.resume
    if resume_path:
        payload = load_checkpoint(resume_path, model, None if args.eval else optimizer, None if args.eval else scheduler, device)
        start_epoch = int(payload.get("epoch", -1)) + 1
        best_iou = float(payload.get("best_iou", -1))
        best_niou = float(payload.get("best_niou", -1))
    info = {
        "device": str(device),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(parameter.numel() for parameter in trainable_parameters),
        "train_images": len(train_loader.dataset), "val_images": len(val_loader.dataset),
        "input_size": [512, 512], "input_channels": 3, "physical_batch": args.batch_size,
        "normalization": {"mean": TRAIN_MEAN, "std": TRAIN_STD, "source": "train_only", "channels": "replicated_gray"},
        "official_source_commit": OFFICIAL_COMMIT,
        "sam_pretraining": {"name": "SAM2.1 Hiera-Tiny", "sha256": SAM_SHA256, "frozen_trunk": True},
        "task_pretrained_used": False,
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
            model, train_loader, optimizer, device, args.amp, args.max_train_batches,
            args.positive_weight, args.dice_weight, args.grad_clip,
        )
        results = validate(model, val_loader, device, args.threshold, None, args.max_val_batches)
        iou, niou = float(results["overall"]["iou"]), float(results["overall"]["niou"])
        record = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"], "multiscale_bce": loss, "seconds": time.time() - started, "metrics": results}
        with (args.output_dir / "metrics.jsonl").open("a") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
        print(json.dumps(record, sort_keys=True))
        is_best_iou, is_best_niou = iou > best_iou, niou > best_niou
        best_iou, best_niou = max(best_iou, iou), max(best_niou, niou)
        scheduler.step()
        payload = checkpoint_payload(model, optimizer, scheduler, epoch, best_iou, best_niou, args)
        torch.save(payload, args.output_dir / "last.pt")
        if is_best_iou:
            torch.save(payload, args.output_dir / "best_iou.pt")
        if is_best_niou:
            torch.save(payload, args.output_dir / "best_niou.pt")


if __name__ == "__main__":
    main()
