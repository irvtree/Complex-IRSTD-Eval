from pathlib import Path

import torch

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import build_model, durd_loss

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[2] / "datasets/IRSTD_Combined_512"


def test_dataset_train_and_val() -> None:
    train_set = IRSTDCombined512(DATA_ROOT, "train")
    val_set = IRSTDCombined512(DATA_ROOT, "val")
    image, mask, sample_id, source = train_set[0]
    assert len(train_set) == 3271 and len(val_set) == 1381
    assert image.shape == (1, 512, 512) and mask.shape == (1, 512, 512)
    assert image.min() >= 0 and image.max() <= 1
    assert sample_id.startswith(source + "_")
    assert set(mask.unique().tolist()) <= {0.0, 1.0}


def test_official_model_structure() -> None:
    model = build_model()
    assert sum(parameter.numel() for parameter in model.parameters()) == 2466035
    assert len(model.ASD.decos) == 6


def test_model_and_loss_backward() -> None:
    model = build_model()
    image = torch.rand(1, 1, 64, 64)
    target = torch.zeros_like(image)
    target[:, :, 30:33, 30:33] = 1
    outputs = model(image)
    assert len(outputs) == 7 and outputs[-1].shape == target.shape
    loss = durd_loss(outputs, image, target, 0.1)
    loss.backward()
    assert loss.isfinite() and any(parameter.grad is not None for parameter in model.parameters())


def test_probability_metrics() -> None:
    probability = torch.tensor([[[[0.9, 0.1]]], [[[0.1, 0.1]]]])
    target = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 0.0]]]])
    metrics = SourcewiseMetrics(0.5)
    metrics.update(probability, target, ["irdst", "sirstv2"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1.0
    assert result["niou_positive"] == 1.0
    assert result["negative_image_accuracy"] == 1.0
