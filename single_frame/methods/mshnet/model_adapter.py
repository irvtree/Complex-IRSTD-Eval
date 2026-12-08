"""MSHNet adapter with the optional PConv ablation used by this benchmark."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MSHNET_ROOT = HERE.parent
PCONV_ROOT = ROOT / "third_party/pconv_sd_loss"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PConv = _load_module("pconv_official_apconv", PCONV_ROOT / "model" / "APConv.py").PConv
MSHNet = _load_module("pconv_official_mshnet", MSHNET_ROOT / "model" / "MSHNet.py").MSHNet


class PinwheelResidualBlock(nn.Module):
    def __init__(self, channels: int = 16) -> None:
        super().__init__()
        base_model = MSHNet(3)
        reference = base_model.encoder_0[0]
        self.conv1 = PConv(channels, channels, 4, 1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = PConv(channels, channels, 3, 1)
        self.bn2 = nn.BatchNorm2d(channels)
        self.shortcut = None
        self.ca = reference.ca
        self.sa = reference.sa

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        output = self.relu(self.bn1(self.conv1(x)))
        output = self.bn2(self.conv2(output))
        output = self.ca(output) * output
        output = self.sa(output) * output
        return self.relu(output + residual)


def build_model(variant: str = "mshnet") -> nn.Module:
    model = MSHNet(3)
    if variant == "pconv":
        model.encoder_0 = nn.Sequential(PinwheelResidualBlock(16))
    elif variant != "mshnet":
        raise ValueError(f"Unsupported model variant: {variant}")
    return model
