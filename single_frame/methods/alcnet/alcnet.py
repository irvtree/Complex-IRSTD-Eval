"""Faithful PyTorch implementation of the official MXNet ALCNet model."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def circular_shift_neighbors(x: torch.Tensor, shift: int) -> tuple[torch.Tensor, ...]:
    """Return the eight cyclically shifted neighbors used by ALCNet."""
    directions = (
        (-shift, -shift),
        (-shift, 0),
        (-shift, shift),
        (0, shift),
        (shift, shift),
        (shift, 0),
        (shift, -shift),
        (0, -shift),
    )
    return tuple(torch.roll(x, shifts=offset, dims=(-2, -1)) for offset in directions)


def pcm(x: torch.Tensor, shift: int) -> torch.Tensor:
    """Dilated local contrast measure from the official cyclic-shift formulation."""
    b1, b2, b3, b4, b5, b6, b7, b8 = circular_shift_neighbors(x, shift)
    contrasts = (
        (b1 - x) * (b5 - x),
        (b2 - x) * (b6 - x),
        (b3 - x) * (b7 - x),
        (b4 - x) * (b8 - x),
    )
    return torch.stack(contrasts, dim=0).amin(dim=0)


def mpcm(x: torch.Tensor) -> torch.Tensor:
    """Official two-scale local contrast integration with shifts 13 and 17."""
    return torch.maximum(pcm(x, 13), pcm(x, 17))


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        self.downsample = None
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + residual)


def make_stage(in_channels: int, channels: int, blocks: int, stride: int) -> nn.Sequential:
    layers = [BasicBlock(in_channels, channels, stride)]
    layers.extend(BasicBlock(channels, channels) for _ in range(1, blocks))
    return nn.Sequential(*layers)


class BottomUpLocalFuse(nn.Module):
    """Bottom-up local attentional modulation (BLAM) from the ALCNet paper."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.top_bn = nn.BatchNorm2d(channels)
        self.bottom_bn = nn.BatchNorm2d(channels)
        self.bottom_attention = nn.Sequential(
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    def forward(self, top: torch.Tensor, bottom: torch.Tensor) -> torch.Tensor:
        top = self.top_bn(top)
        bottom = self.bottom_bn(bottom)
        return self.bottom_attention(bottom) * top + bottom


class SegmentationHead(nn.Sequential):
    def __init__(self, in_channels: int) -> None:
        inter_channels = in_channels // 4
        super().__init__(
            nn.Conv2d(in_channels, inter_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(inter_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(inter_channels, 1, 1),
        )


class ALCNet(nn.Module):
    """MPCMResNetFPN with Multiple-scale contrast and Bottom-Up Local fusion."""

    def __init__(self, blocks: int = 4) -> None:
        super().__init__()
        self.input_bn = nn.BatchNorm2d(3, affine=False)
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.layer1 = make_stage(16, 16, blocks, stride=1)
        self.layer2 = make_stage(16, 32, blocks, stride=2)
        self.layer3 = make_stage(32, 64, blocks, stride=2)
        self.reduce2 = nn.Sequential(
            nn.Conv2d(32, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.reduce3 = nn.Sequential(
            nn.Conv2d(64, 16, 1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.fuse32 = BottomUpLocalFuse(16)
        self.fuse21 = BottomUpLocalFuse(16)
        self.head = SegmentationHead(16)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                if module.affine:
                    nn.init.ones_(module.weight)
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output_size = x.shape[-2:]
        x1 = self.layer1(self.stem(self.input_bn(x)))
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)

        contrast3 = self.reduce3(mpcm(x3))
        contrast3 = F.interpolate(contrast3, size=x2.shape[-2:], mode="bilinear", align_corners=False)
        contrast2 = self.reduce2(mpcm(x2))
        fused2 = self.fuse32(contrast3, contrast2)

        fused2 = F.interpolate(fused2, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        fused1 = self.fuse21(fused2, mpcm(x1))
        logits = self.head(fused1)
        return F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)


class SoftIoULoss(nn.Module):
    """Batch-global Soft-IoU loss used by the official ALCNet training code."""

    def __init__(self, smooth: float = 1.0) -> None:
        super().__init__()
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = logits.sigmoid()
        intersection = (prediction * target).sum()
        union = prediction.sum() + target.sum() - intersection
        return 1.0 - (intersection + self.smooth) / (union + self.smooth)
