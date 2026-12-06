"""BGM adapter for the fixed 512x512 unified dataset."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

TRAIN_MEAN = 99.8725847380127
TRAIN_STD = 43.766553011391736
SOURCES = ("irdst", "irstd1k", "sirstv2", "nudtsirst")


def source_from_id(sample_id: str) -> str:
    for source in SOURCES:
        if sample_id.startswith(source + "_"):
            return source
    raise ValueError(f"Unknown source prefix: {sample_id}")


def background_masked_proxy(
    image: np.ndarray,
    target: np.ndarray,
    region_size: int = 16,
    mask_ratio: float = 0.2,
) -> tuple[np.ndarray, np.ndarray]:
    height, width = target.shape
    if height % region_size or width % region_size:
        raise ValueError("BGM proxy masking requires dimensions divisible by region_size")
    grid_height, grid_width = height // region_size, width // region_size
    block_mask = np.zeros(grid_height * grid_width, dtype=np.float32)
    block_mask[:round(block_mask.size * mask_ratio)] = 1
    np.random.shuffle(block_mask)
    pixel_mask = block_mask.reshape(grid_height, grid_width)
    pixel_mask = pixel_mask.repeat(region_size, axis=0).repeat(region_size, axis=1)
    dilated_target = F.max_pool2d(
        torch.from_numpy(target).float().unsqueeze(0).unsqueeze(0),
        kernel_size=7, stride=1, padding=3,
    )[0, 0].numpy()
    pixel_mask[dilated_target > 0] = 0
    proxy = image.copy()
    proxy[pixel_mask == 1] = float(image.mean())
    return proxy, pixel_mask


class IRSTDCombined512(Dataset):
    def __init__(self, root: str | Path, split: str, training: bool | None = None) -> None:
        self.root = Path(root).resolve()
        self.split = split
        self.training = split == "train" if training is None else training
        split_file = self.root / "splits" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(f"Missing split file: {split_file}")
        self.sample_ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]
        if not self.sample_ids:
            raise ValueError(f"Empty split file: {split_file}")

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, str, str]:
        sample_id = self.sample_ids[index]
        image_path = self.root / "images" / self.split / f"{sample_id}.png"
        mask_path = self.root / "masks" / self.split / f"{sample_id}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image/mask pair for {sample_id}")
        with Image.open(image_path) as handle:
            image = np.array(handle.convert("L"), dtype=np.float32, copy=True)
        with Image.open(mask_path) as handle:
            mask = np.array(handle.convert("L"), dtype=np.uint8, copy=True)
        if image.shape != (512, 512) or mask.shape != (512, 512):
            raise ValueError(f"Expected pre-resized 512x512 image/mask for {sample_id}")
        if self.training and random.random() < 0.5:
            image, mask = image[::-1, :], mask[::-1, :]
        if self.training and random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if self.training and random.random() < 0.5:
            image, mask = image.T, mask.T
        image = (image - TRAIN_MEAN) / TRAIN_STD
        target = (mask > 127).astype(np.float32)
        proxy = background_masked_proxy(image, target)[0] if self.training else image.copy()
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
        target_tensor = torch.from_numpy(np.ascontiguousarray(target)).unsqueeze(0)
        proxy_tensor = torch.from_numpy(np.ascontiguousarray(proxy)).unsqueeze(0)
        return image_tensor, target_tensor, proxy_tensor, sample_id, source_from_id(sample_id)
