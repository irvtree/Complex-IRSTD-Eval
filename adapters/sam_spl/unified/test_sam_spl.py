from pathlib import Path

import torch

from dataset import IRSTDCombined512
from metrics import SourcewiseMetrics
from train import SAM_SHA256, build_model, multiscale_bce, sha256

HERE = Path(__file__).resolve().parent
OFFICIAL = HERE.parent
DATA_ROOT = OFFICIAL.parents[1] / "datasets/IRSTD_Combined_512"
CONFIG = OFFICIAL / "sam_spl/configs/spl_t.yaml"
SAM_CHECKPOINT = OFFICIAL / "sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt"


def test_dataset_train_and_val() -> None:
    train_set = IRSTDCombined512(DATA_ROOT, "train", True)
    val_set = IRSTDCombined512(DATA_ROOT, "val", False)
    image, mask, sample_id, source = train_set[0]
    assert len(train_set) == 3271 and len(val_set) == 1381
    assert image.shape == (3, 512, 512) and mask.shape == (1, 512, 512)
    assert torch.equal(image[0], image[1]) and torch.equal(image[1], image[2])
    assert sample_id.startswith(source + "_")
    assert set(mask.unique().tolist()) <= {0.0, 1.0}


def test_sam_checkpoint_and_freezing() -> None:
    assert sha256(SAM_CHECKPOINT) == SAM_SHA256
    model = build_model(CONFIG, SAM_CHECKPOINT)
    parameters = dict(model.named_parameters())
    assert not parameters["image_encoder.trunk.blocks.0.attn.qkv.weight"].requires_grad
    assert parameters["image_encoder.trunk.promote_genertor.blocks.0.blk.0.weight"].requires_grad
    assert parameters["decoder_transformer.layers.0.self_attn.q_proj.weight"].requires_grad


def test_multiscale_bce_backward() -> None:
    target = torch.zeros(2, 1, 8, 8)
    outputs = [torch.randn(2, 1, 8, 8, requires_grad=True) for _ in range(3)]
    loss = multiscale_bce(outputs, target)
    loss.backward()
    assert loss.isfinite()
    assert all(output.grad is not None for output in outputs)


def test_probability_metrics() -> None:
    probability = torch.tensor([[[[0.9, 0.1]]], [[[0.1, 0.1]]]])
    target = torch.tensor([[[[1.0, 0.0]]], [[[0.0, 0.0]]]])
    metrics = SourcewiseMetrics(0.5)
    metrics.update(probability, target, ["irdst", "sirstv2"])
    result = metrics.compute()["overall"]
    assert result["iou"] == 1.0
    assert result["niou_positive"] == 1.0
    assert result["negative_image_accuracy"] == 1.0
