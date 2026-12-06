import sys
from pathlib import Path

import torch

UNIFIED = Path(__file__).resolve().parent
OFFICIAL = UNIFIED.parent
ROOT = OFFICIAL.parents[1]
sys.path.insert(0, str(UNIFIED))

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import build_model, dice_loss


def test_official_model_configuration() -> None:
    model = build_model()
    assert sum(parameter.numel() for parameter in model.parameters()) == 8_597_681
    assert model.mim_backbone.patch_embed.common_conv[0].in_channels == 3
    assert model.head.block[-1].out_channels == 1


def test_dice_loss_is_finite_and_differentiable() -> None:
    logits = torch.zeros(2, 1, 16, 16, requires_grad=True)
    target = torch.zeros_like(logits)
    target[0, :, 7:9, 7:9] = 1
    loss = dice_loss(logits, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert logits.grad is not None


def test_pre_resized_dataset_train_and_val() -> None:
    root = ROOT / "datasets/IRSTD_Combined_512"
    for split, training in (("train", True), ("val", False)):
        image, mask, sample_id, source = IRSTDCombined512(root, split, training)[0]
        assert image.shape == (3, 512, 512)
        assert mask.shape == (1, 512, 512)
        assert set(mask.unique().tolist()) <= {0.0, 1.0}
        assert sample_id.startswith(source + "_")


def test_sourcewise_metrics_background_semantics() -> None:
    logits = torch.tensor([[[[-10.0]]], [[[10.0]]]])
    target = torch.tensor([[[[0.0]]], [[[1.0]]]])
    metrics = SourcewiseMetrics()
    metrics.update(logits, target, ["sirstv2", "irdst"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1
    assert result["negative_image_accuracy"] == 1
