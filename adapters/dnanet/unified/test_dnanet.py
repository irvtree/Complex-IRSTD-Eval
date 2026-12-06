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
from train import build_model, deep_supervision_loss


def test_official_model_forward_and_backward() -> None:
    model = build_model()
    image = torch.randn(1, 3, 64, 64)
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 30:34, 30:34] = 1
    outputs = model(image)
    assert len(outputs) == 4
    assert all(output.shape == target.shape for output in outputs)
    loss = deep_supervision_loss(outputs, target)
    assert torch.isfinite(loss)
    loss.backward()
    assert model.conv0_4_final[0].conv1.weight.grad is not None


def test_official_pretrained_checkpoint_is_strictly_compatible() -> None:
    payload = torch.load(OFFICIAL / "pretrain_DNANet_model.tar", map_location="cpu", weights_only=False)
    model = build_model()
    result = model.load_state_dict(payload["state_dict"], strict=True)
    assert not result.missing_keys and not result.unexpected_keys
    assert payload["epoch"] == 1327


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
