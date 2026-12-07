from pathlib import Path

import torch

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from model_adapter import PConv, build_model
from train import combined_loss, sdm_loss

HERE = Path(__file__).resolve().parent
DATA_ROOT = HERE.parents[2] / "datasets/IRSTD_Combined_512"


def test_dataset_train_and_val() -> None:
    train_set = IRSTDCombined512(DATA_ROOT, "train", True)
    val_set = IRSTDCombined512(DATA_ROOT, "val", False)
    image, mask, sample_id, source = train_set[0]
    assert len(train_set) == 3271 and len(val_set) == 1381
    assert image.shape == (3, 512, 512) and mask.shape == (1, 512, 512)
    assert sample_id.startswith(source + "_")
    assert set(mask.unique().tolist()) <= {0.0, 1.0}


def test_official_p43_structure() -> None:
    model = build_model("pconv")
    layers = [module for module in model.modules() if isinstance(module, PConv)]
    assert len(layers) == 2
    assert layers[0].cw.conv.weight.shape[-1] == 4
    assert layers[1].cw.conv.weight.shape[-1] == 3
    assert all(not isinstance(module, PConv) for module in model.encoder_1.modules())


def test_mshnet_variant_has_no_pconv_layers() -> None:
    model = build_model("mshnet")
    assert not any(isinstance(module, PConv) for module in model.modules())
    auxiliary, output = model(torch.randn(1, 3, 64, 64), False)
    assert auxiliary == []
    assert output.shape == (1, 1, 64, 64)


def test_model_and_sdm_backward() -> None:
    model = build_model("pconv")
    image = torch.randn(1, 3, 64, 64)
    target = torch.zeros(1, 1, 64, 64)
    target[:, :, 30:33, 30:33] = 1
    outputs = model(image, True)
    loss = combined_loss(outputs, target, warm_epochs=5, epoch=6, delta=0.5)
    loss.backward()
    assert loss.isfinite() and any(parameter.grad is not None for parameter in model.parameters())
    background_loss = sdm_loss(torch.full((1, 1, 16, 16), -100.0), torch.zeros(1, 1, 16, 16), 5, 6, 0.5)
    assert background_loss.isfinite()


def test_probability_metrics() -> None:
    probability = torch.tensor([[[[0.9, 0.1]]], [[[0.1, 0.1]]]])
    target = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 0.0]]]])
    metrics = SourcewiseMetrics(0.5)
    metrics.update(probability, target, ["irdst", "sirstv2"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1.0
    assert result["niou_positive"] == 1.0
    assert result["negative_image_accuracy"] == 1.0
