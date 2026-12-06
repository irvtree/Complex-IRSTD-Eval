from __future__ import annotations

from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from alcnet import ALCNet, SoftIoULoss, pcm
from dataset import IRSTDCombinedSegmentation
from metrics import SourcewiseMetrics


ROOT = Path(__file__).resolve().parents[3]


def test_pcm_shape_and_gradient() -> None:
    tensor = torch.randn(2, 4, 32, 32, requires_grad=True)
    output = pcm(tensor, 13)
    assert output.shape == tensor.shape
    output.mean().backward()
    assert tensor.grad is not None


def test_alcnet_forward_and_loss() -> None:
    model = ALCNet(blocks=1)
    image = torch.randn(2, 3, 96, 96)
    mask = torch.zeros(2, 1, 96, 96)
    mask[:, :, 45:49, 45:49] = 1
    logits = model(image)
    loss = SoftIoULoss()(logits, mask)
    assert logits.shape == mask.shape
    assert torch.isfinite(loss)
    loss.backward()


def test_combined_dataset_val_sample() -> None:
    dataset = IRSTDCombinedSegmentation(ROOT / "datasets/IRSTD_Combined_512", "val")
    image, mask, sample_id, source = dataset[0]
    assert image.shape == (3, 512, 512)
    assert mask.shape == (1, 512, 512)
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert sample_id.startswith(f"{source}_")


def test_combined_dataset_train_uses_full_fixed_size() -> None:
    dataset = IRSTDCombinedSegmentation(
        ROOT / "datasets/IRSTD_Combined_512", "train", training=True
    )
    image, mask, _, _ = dataset[0]
    assert image.shape == (3, 512, 512)
    assert mask.shape == (1, 512, 512)


def test_sourcewise_metrics_background_semantics() -> None:
    logits = torch.full((2, 1, 8, 8), -20.0)
    target = torch.zeros_like(logits)
    target[0, :, 3:5, 3:5] = 1
    logits[0, :, 3:5, 3:5] = 20.0
    metrics = SourcewiseMetrics()
    metrics.update(logits, target, ("irdst", "sirstv2"))
    result = metrics.compute()["overall"]
    assert result["iou"] == 1.0
    assert result["niou"] == 0.5
    assert result["niou_positive"] == 1.0
    assert result["negative_image_accuracy"] == 1.0
