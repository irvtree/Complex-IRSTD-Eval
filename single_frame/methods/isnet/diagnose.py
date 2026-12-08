"""One-batch numerical audit for the unified ISNet runtime."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import IRSTDCombined
from model import GradientMagnitude, ISNet, initialize_official, isnet_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--bce-weight", type=float, default=1.0)
    parser.add_argument("--positive-weight", type=float, default=20.0)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = torch.device(args.device)
    dataset = IRSTDCombined(args.data_root, "train", training=False)
    # Select positive samples explicitly so foreground-gradient statistics are meaningful.
    positives = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if sample[1].sum() > 0:
            positives.append(sample)
        if len(positives) == args.batch_size:
            break
    images = torch.stack([sample[0] for sample in positives]).to(device)
    masks = torch.stack([sample[1] for sample in positives]).to(device)

    model = ISNet().to(device)
    model.apply(initialize_official)
    gradient = GradientMagnitude().to(device)
    image_gradient = gradient(images)
    logits, edge = model(images, image_gradient)
    logits.retain_grad()
    loss, parts = isnet_loss(
        logits, edge, masks, gradient,
        bce_weight=args.bce_weight,
        positive_weight=args.positive_weight,
    )
    loss.backward()

    probability = logits.sigmoid().detach()
    foreground = masks.bool()
    background = ~foreground
    parameter_gradients = {}
    for group in ("stem", "dsn1", "edge_fuse", "head"):
        module = getattr(model, group)
        values = [p.grad.detach().norm() for p in module.parameters() if p.grad is not None]
        parameter_gradients[group] = float(torch.stack(values).norm()) if values else 0.0

    report = {
        "sample_ids": [sample[2] for sample in positives],
        "foreground_fraction": float(masks.mean()),
        "logit": {"min": float(logits.min()), "mean": float(logits.mean()), "max": float(logits.max())},
        "probability": {
            "foreground_mean": float(probability[foreground].mean()),
            "background_mean": float(probability[background].mean()),
            "fraction_over_0.5": float((probability > 0.5).float().mean()),
        },
        "edge": {"min": float(edge.min()), "mean": float(edge.mean()), "max": float(edge.max())},
        "loss": float(loss),
        "loss_parts": {name: float(value) for name, value in parts.items()},
        "absolute_logit_gradient": {
            "foreground_mean": float(logits.grad[foreground].abs().mean()),
            "background_mean": float(logits.grad[background].abs().mean()),
        },
        "parameter_gradient_norm": parameter_gradients,
        "finite": bool(torch.isfinite(loss) and torch.isfinite(logits.grad).all()),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
