import sys
from pathlib import Path

import torch

UNIFIED = Path(__file__).resolve().parent
OFFICIAL = UNIFIED.parent
ROOT = OFFICIAL.parents[1]
sys.path.insert(0, str(UNIFIED))

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import build_model, deep_supervision_bce


def test_official_model_forward_and_backward() -> None:
    model = build_model(image_size=64)
    image = torch.randn(1, 1, 64, 64)
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 30:34, 30:34] = 1
    outputs = model(image)
    assert len(outputs) == 6
    assert all(output.shape == target.shape for output in outputs)
    loss = deep_supervision_bce(outputs, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.outc.weight.grad is not None


def test_pre_resized_dataset_train_and_val() -> None:
    root = ROOT / "datasets/IRSTD_Combined_512"
    for split, training in (("train", True), ("val", False)):
        image, mask, sample_id, source = IRSTDCombined512(root, split, training)[0]
        assert image.shape == (1, 512, 512)
        assert mask.shape == (1, 512, 512)
        assert set(mask.unique().tolist()) <= {0.0, 1.0}
        assert sample_id.startswith(source + "_")


def test_sourcewise_probability_metrics() -> None:
    probability = torch.tensor([[[[0.1]]], [[[0.9]]]])
    target = torch.tensor([[[[0.0]]], [[[1.0]]]])
    metrics = SourcewiseMetrics()
    metrics.update(probability, target, ["sirstv2", "irdst"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1
    assert result["negative_image_accuracy"] == 1
