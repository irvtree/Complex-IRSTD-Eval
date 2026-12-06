"""Probe one full 512x512 DHiF optimization step and report peak CUDA memory."""

from __future__ import annotations

import argparse
import json

import torch

from train import build_model, soft_iou_loss


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", action="store_true")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats()
    model = build_model().to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=5e-4)
    image = torch.randn(args.batch_size, 1, 512, 512, device=device)
    mask = (torch.rand(args.batch_size, 1, 512, 512, device=device) > 0.999).float()
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type="cuda", enabled=args.amp):
        prediction = model(image)
    with torch.autocast(device_type="cuda", enabled=False):
        loss = soft_iou_loss(prediction, mask)
    loss.backward()
    optimizer.step()
    print(json.dumps({
        "batch_size": args.batch_size,
        "amp": args.amp,
        "loss": float(loss),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
    }))


if __name__ == "__main__":
    main()
