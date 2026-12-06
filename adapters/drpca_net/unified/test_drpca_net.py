import sys
from pathlib import Path

import torch

UNIFIED = Path(__file__).resolve().parent
OFFICIAL = UNIFIED.parent
ROOT = OFFICIAL.parents[1]
sys.path.insert(0, str(UNIFIED))

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import build_model, decomposition_loss


def test_official_model_forward_and_backward() -> None:
    model = build_model()
    image = torch.rand(1, 1, 32, 32)
    mask = torch.zeros_like(image)
    mask[:, :, 15:17, 15:17] = 1
    reconstruction, target_logits = model(image)
    assert reconstruction.shape == image.shape == target_logits.shape
    loss, parts = decomposition_loss(reconstruction, target_logits, image, mask, 0.1)
    assert torch.isfinite(loss) and set(parts) == {"soft_iou", "target_bce", "reconstruction_mse"}
    loss.backward()
    assert model.decos[-1].sparse.convs[-1].weight.grad is not None


def test_official_checkpoints_are_strictly_compatible() -> None:
    model = build_model()
    for path in sorted((OFFICIAL / "checkpoints").glob("*.pkl")):
        state = torch.load(path, map_location="cpu", weights_only=True)
        result = model.load_state_dict(state, strict=True)
        assert not result.missing_keys and not result.unexpected_keys


def test_pre_resized_dataset_train_and_val() -> None:
    root = ROOT / "datasets/IRSTD_Combined_512"
    for split, training in (("train", True), ("val", False)):
        image, mask, sample_id, source = IRSTDCombined512(root, split, training)[0]
        assert image.shape == (1, 512, 512)
        assert mask.shape == (1, 512, 512)
        assert 0 <= image.min() <= image.max() <= 1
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
