import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

UNIFIED = Path(__file__).resolve().parent
OFFICIAL = UNIFIED.parent
ROOT = OFFICIAL.parents[1]
sys.path.insert(0, str(UNIFIED))

from dataset import IRSTDCombined512, background_masked_proxy
from metrics import SourcewiseMetrics
from train import build_model, soft_iou_loss


def test_official_model_forward_and_backward() -> None:
    model = build_model()
    image = torch.randn(2, 1, 64, 64)
    target = torch.zeros(2, 1, 64, 64)
    target[:, :, 30:34, 30:34] = 1
    probability = model(image)
    assert probability.shape == target.shape
    assert torch.all((probability >= 0) & (probability <= 1))
    loss = soft_iou_loss(probability, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.final.weight.grad is not None


def test_background_proxy_masks_only_background() -> None:
    np.random.seed(42)
    image = np.arange(64 * 64, dtype=np.float32).reshape(64, 64)
    target = np.zeros((64, 64), dtype=np.float32)
    target[30:34, 30:34] = 1
    proxy, masking = background_masked_proxy(image, target, region_size=16, mask_ratio=0.2)
    protected = F.max_pool2d(torch.from_numpy(target)[None, None], 7, 1, 3)[0, 0].numpy() > 0
    assert not masking[protected].any()
    assert np.all(proxy[masking == 1] == image.mean())
    assert masking.sum() > 0


def test_pre_resized_dataset_train_and_val() -> None:
    root = ROOT / "datasets/IRSTD_Combined_512"
    for split, training in (("train", True), ("val", False)):
        image, mask, proxy, sample_id, source = IRSTDCombined512(root, split, training)[0]
        assert image.shape == proxy.shape == (1, 512, 512)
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
