"""Modern PyTorch implementation of the official ISNet architecture."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import deform_conv2d


class ModulatedDeformConv2d(nn.Module):
    """Official DCNv2 DCN module backed by torchvision's maintained operator."""

    def __init__(self, channels: int, kernel_size: tuple[int, int], padding: tuple[int, int]) -> None:
        super().__init__()
        self.kernel_size = kernel_size
        self.padding = padding
        points = kernel_size[0] * kernel_size[1]
        self.weight = nn.Parameter(torch.empty(channels, channels, *kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.offset_mask = nn.Conv2d(channels, 3 * points, kernel_size, padding=padding)
        bound = 1 / math.sqrt(channels * points)
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.zeros_(self.offset_mask.weight)
        nn.init.zeros_(self.offset_mask.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        offset_x, offset_y, mask = self.offset_mask(inputs).chunk(3, dim=1)
        offsets = torch.cat((offset_x, offset_y), dim=1)
        return deform_conv2d(
            inputs, offsets, self.weight, self.bias, padding=self.padding, mask=mask.sigmoid()
        )


class TTOA(nn.Module):
    """Two-orientation attention aggregation from the official implementation."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.preprocess = nn.Sequential(nn.Conv2d(channels, channels // 2, 1), nn.Conv2d(channels // 2, channels, 1))
        self.column_dcn = ModulatedDeformConv2d(channels, (3, 1), (1, 0))
        self.row_dcn = ModulatedDeformConv2d(channels, (1, 3), (0, 1))

    def forward(self, low: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
        low = self.preprocess(low)
        high = self.preprocess(high)
        column = low + self.column_dcn(low).sigmoid() * high
        row = low + self.row_dcn(low).sigmoid() * high
        return column + row


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, 1, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.downsample = (
            nn.Sequential(nn.Conv2d(in_channels, out_channels, 1, stride, bias=False), nn.BatchNorm2d(out_channels))
            if in_channels != out_channels or stride != 1
            else nn.Identity()
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.relu(self.body(inputs) + self.downsample(inputs), inplace=True)


class BasicBlockTFD(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        delta = self.bn2(self.conv2(F.relu(self.bn1(self.conv1(inputs)), inplace=True)))
        return F.relu(inputs + delta, inplace=True), F.relu(delta, inplace=True)


class GatedSpatialConv2d(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gate = nn.Sequential(
            nn.BatchNorm2d(channels + 1),
            nn.Conv2d(channels + 1, channels + 1, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels + 1, 1, 1),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.weight = nn.Parameter(torch.empty(channels, channels, 1, 1))
        nn.init.xavier_normal_(self.weight)

    def forward(self, features: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        alpha = self.gate(torch.cat((features, gate), dim=1))
        return F.conv2d(features * (alpha + 1), self.weight)


class TFD(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.res1 = BasicBlockTFD(channels)
        self.res2 = BasicBlockTFD(channels)
        self.gate = GatedSpatialConv2d(channels)

    def forward(self, inputs: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        stage1, delta = self.res1(inputs)
        _, stage2 = self.res2(stage1)
        return 3 * delta + stage2 + self.gate(stage2, gate)


class FCNHead(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels // 4, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels // 4),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Conv2d(channels // 4, 1, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


class ISNet(nn.Module):
    def __init__(self, blocks_per_layer: int = 4) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.BatchNorm2d(3), nn.Conv2d(3, 8, 3, 2, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(True),
            nn.Conv2d(8, 8, 3, 1, 1, bias=False), nn.BatchNorm2d(8), nn.ReLU(True),
            nn.Conv2d(8, 16, 3, 1, 1, bias=False), nn.BatchNorm2d(16), nn.ReLU(True), nn.MaxPool2d(3, 2, 1),
        )
        self.layer1 = self._layer(blocks_per_layer, 16, 16, 1)
        self.layer2 = self._layer(blocks_per_layer, 16, 32, 2)
        self.layer3 = self._layer(blocks_per_layer, 32, 64, 2)
        self.deconv2 = nn.ConvTranspose2d(64, 32, 4, 2, 1)
        self.ttoa_low = TTOA(32)
        self.uplayer2 = self._layer(blocks_per_layer, 32, 32, 1)
        self.deconv1 = nn.ConvTranspose2d(32, 16, 4, 2, 1)
        self.ttoa_high = TTOA(16)
        self.uplayer1 = self._layer(blocks_per_layer, 16, 16, 1)
        self.dsn1, self.dsn2, self.dsn3 = nn.Conv2d(64, 1, 1), nn.Conv2d(32, 1, 1), nn.Conv2d(16, 1, 1)
        self.gradient_projection = nn.Conv2d(3, 64, 1)
        self.tfd1, self.tfd2, self.tfd3 = TFD(64), TFD(64), TFD(64)
        self.edge_fuse = nn.Conv2d(64, 1, 1, bias=False)
        self.head = FCNHead(16)

    @staticmethod
    def _layer(count: int, in_channels: int, out_channels: int, stride: int) -> nn.Sequential:
        return nn.Sequential(ResidualBlock(in_channels, out_channels, stride), *[ResidualBlock(out_channels, out_channels) for _ in range(count - 1)])

    def forward(self, image: torch.Tensor, image_gradient: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        size = image.shape[-2:]
        c1 = self.layer1(self.stem(image))
        c2 = self.layer2(c1)
        c3 = self.layer3(c2)
        up2 = self.uplayer2(self.ttoa_low(self.deconv2(c3), c2))
        up1 = self.uplayer1(self.ttoa_high(self.deconv1(up2), c1))
        s1 = F.interpolate(self.dsn1(c3), size=size, mode="bilinear", align_corners=True)
        s2 = F.interpolate(self.dsn2(up2), size=size, mode="bilinear", align_corners=True)
        s3 = F.interpolate(self.dsn3(up1), size=size, mode="bilinear", align_corners=True)
        shape = self.gradient_projection(F.interpolate(image_gradient, size=size, mode="bilinear", align_corners=True))
        shape = self.tfd3(self.tfd2(self.tfd1(shape, s1), s2), s3)
        edge = self.edge_fuse(shape).sigmoid()
        up1 = F.interpolate(up1, size=size, mode="bilinear", align_corners=False)
        logits = self.head(edge * up1 + up1)
        return logits, edge


class GradientMagnitude(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        horizontal = torch.tensor([[0, 0, 0], [-1, 0, 1], [0, 0, 0]], dtype=torch.float32)
        vertical = torch.tensor([[0, -1, 0], [0, 0, 0], [0, 1, 0]], dtype=torch.float32)
        self.register_buffer("horizontal", horizontal.view(1, 1, 3, 3))
        self.register_buffer("vertical", vertical.view(1, 1, 3, 3))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        channels = []
        for channel in inputs.split(1, dim=1):
            dx = F.conv2d(channel, self.horizontal, padding=1)
            dy = F.conv2d(channel, self.vertical, padding=1)
            channels.append(torch.sqrt(dx.square() + dy.square() + 1e-6))
        return torch.cat(channels, dim=1)


class SoftIoULoss(nn.Module):
    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        prediction = logits.sigmoid()
        intersection = (prediction * target).sum(dim=(1, 2, 3))
        union = prediction.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) - intersection
        return 1 - (intersection / union.clamp_min(1e-12)).mean()


def isnet_loss(logits: torch.Tensor, edge: torch.Tensor, target: torch.Tensor, gradient: GradientMagnitude,
               bce_weight: float = 0.0, positive_weight: float = 1.0) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    edge_target = gradient(target).clamp_max(1)
    soft_iou = SoftIoULoss()
    segmentation_iou = soft_iou(logits, target)
    segmentation_bce = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=logits.new_tensor(positive_weight))
    segmentation = segmentation_iou + bce_weight * segmentation_bce
    # The official loss applies its internal sigmoid to the already-sigmoid edge output.
    edge_loss = 10 * F.binary_cross_entropy(edge, edge_target) + soft_iou(edge, edge_target)
    return segmentation + edge_loss, {"segmentation": segmentation.detach(),
                                      "segmentation_iou": segmentation_iou.detach(),
                                      "segmentation_bce": segmentation_bce.detach(),
                                      "edge": edge_loss.detach()}


def initialize_official(module: nn.Module) -> None:
    """Match the recursive initialization used by the author training script."""
    if isinstance(module, nn.Conv2d):
        nn.init.normal_(module.weight, 0, 0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)
