from pathlib import Path

import torch

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import DHiF, build_model, soft_iou_loss

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[2] / "datasets/IRSTD_Combined_512"


def test_dataset_train_and_val() -> None:
    train_set = IRSTDCombined512(DATA_ROOT, "train", True)
    val_set = IRSTDCombined512(DATA_ROOT, "val", False)
    image, mask, sample_id, source = train_set[0]
    assert len(train_set) == 3271 and len(val_set) == 1381
    assert image.shape == (1, 512, 512) and mask.shape == (1, 512, 512)
    assert sample_id.startswith(source + "_")
    assert set(mask.unique().tolist()) <= {0.0, 1.0}


def test_official_model_structure() -> None:
    model = build_model()
    assert sum(parameter.numel() for parameter in model.parameters()) == 12753374
    assert sum(isinstance(module, DHiF) for module in model.modules()) == 4


def test_dhif_and_loss_backward() -> None:
    layer = DHiF(2, 4, kernel_size=3, padding=1)
    image = torch.randn(2, 2, 16, 16, requires_grad=True)
    output = layer(image)
    assert output.shape == (2, 4, 16, 16)
    probability = output[:, :1].sigmoid()
    target = torch.zeros_like(probability)
    target[:, :, 3:5, 4:6] = 1
    loss = soft_iou_loss(probability, target)
    loss.backward()
    assert loss.isfinite() and image.grad is not None


def test_probability_metrics() -> None:
    probability = torch.tensor([[[[0.9, 0.1]]], [[[0.1, 0.1]]]])
    target = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 0.0]]]])
    metrics = SourcewiseMetrics(0.5)
    metrics.update(probability, target, ["irdst", "sirstv2"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1.0
    assert result["niou_positive"] == 1.0
    assert result["negative_image_accuracy"] == 1.0
