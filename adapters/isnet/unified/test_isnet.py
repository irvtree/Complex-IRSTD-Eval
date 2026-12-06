import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from dataset import IRSTDCombined
from metrics import SourcewiseMetrics
from model import GradientMagnitude, ISNet, isnet_loss


def test_forward_loss_and_backward():
    model, gradient = ISNet(blocks_per_layer=1), GradientMagnitude()
    image = torch.randn(2, 3, 64, 64); target = torch.zeros(2, 1, 64, 64); target[:, :, 30:33, 30:33] = 1
    logits, edge = model(image, gradient(image)); loss, parts = isnet_loss(logits, edge, target, gradient)
    assert logits.shape == edge.shape == target.shape
    assert set(parts) == {"segmentation", "segmentation_iou", "segmentation_bce", "edge"} and torch.isfinite(loss)
    loss.backward()
    assert model.ttoa_low.row_dcn.weight.grad is not None


def test_gradient_supports_one_and_three_channels():
    gradient = GradientMagnitude()
    assert gradient(torch.zeros(1, 1, 8, 8)).shape == (1, 1, 8, 8)
    assert gradient(torch.zeros(1, 3, 8, 8)).shape == (1, 3, 8, 8)


def test_real_combined_dataset():
    root = Path(__file__).resolve().parents[3] / "datasets/IRSTD_Combined_512"
    dataset = IRSTDCombined(root, "val", training=False)
    image, mask, sample_id, source = dataset[0]
    assert image.shape == (3, 512, 512) and mask.shape == (1, 512, 512)
    assert sample_id.startswith(source + "_") and set(mask.unique().tolist()) <= {0.0, 1.0}


def test_real_train_dataset_uses_full_fixed_size():
    root = Path(__file__).resolve().parents[3] / "datasets/IRSTD_Combined_512"
    image, mask, _, _ = IRSTDCombined(root, "train", training=True)[0]
    assert image.shape == (3, 512, 512) and mask.shape == (1, 512, 512)


def test_sourcewise_metrics_include_background_accuracy():
    metrics = SourcewiseMetrics(); logits = torch.tensor([[[[-10.0]]], [[[10.0]]]])
    target = torch.tensor([[[[0.0]]], [[[1.0]]]])
    metrics.update(logits, target, ["sirstv2", "irdst"]); result = metrics.compute()
    assert result["overall"]["iou"] == 1 and result["overall"]["negative_image_accuracy"] == 1
