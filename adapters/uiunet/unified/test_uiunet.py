import sys
from pathlib import Path

import torch

UNIFIED = Path(__file__).resolve().parent
OFFICIAL = UNIFIED.parent
ROOT = OFFICIAL.parents[1]
sys.path.insert(0, str(OFFICIAL))
sys.path.insert(0, str(UNIFIED))

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import build_model, seven_output_bce


def test_official_model_outputs_and_backward() -> None:
    model = build_model()
    image = torch.randn(2, 3, 32, 32)
    target = torch.zeros(2, 1, 32, 32)
    target[:, :, 14:18, 14:18] = 1
    outputs = model(image)
    assert len(outputs) == 7
    assert all(output.shape == target.shape for output in outputs)
    assert all(0 <= output.min() and output.max() <= 1 for output in outputs)
    loss, primary = seven_output_bce(outputs, target)
    assert torch.isfinite(loss) and torch.isfinite(primary)
    loss.backward()
    assert model.outconv.weight.grad is not None


def test_pre_resized_dataset_and_official_normalization() -> None:
    root = ROOT / "datasets/IRSTD_Combined_512"
    for split, training in (("train", True), ("val", False)):
        image, mask, sample_id, source = IRSTDCombined512(root, split, training)[0]
        assert image.shape == (3, 512, 512)
        assert mask.shape == (1, 512, 512)
        assert set(mask.unique().tolist()) <= {0.0, 1.0}
        assert sample_id.startswith(source + "_")
        assert torch.isfinite(image).all()


def test_sourcewise_metrics_background_semantics() -> None:
    probability = torch.tensor([[[[0.0]]], [[[1.0]]]])
    target = torch.tensor([[[[0.0]]], [[[1.0]]]])
    metrics = SourcewiseMetrics()
    metrics.update(probability, target, ["sirstv2", "irdst"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1
    assert result["negative_image_accuracy"] == 1
