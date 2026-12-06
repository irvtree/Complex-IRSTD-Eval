"""SCTransNet adapter for the fixed 512x512 unified dataset."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# Average of per-image statistics over the 3,271 training images. This matches
# the official repository's normalization convention without using val data.
TRAIN_MEAN = 99.8725847380127
TRAIN_STD = 43.766553011391736
SOURCES = ("irdst", "irstd1k", "sirstv2", "nudtsirst")


def source_from_id(sample_id: str) -> str:
    for source in SOURCES:
        if sample_id.startswith(source + "_"):
            return source
    raise ValueError(f"Unknown source prefix: {sample_id}")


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

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        sample_id = self.sample_ids[index]
        image_path = self.root / "images" / self.split / f"{sample_id}.png"
        mask_path = self.root / "masks" / self.split / f"{sample_id}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image/mask pair for {sample_id}")
        with Image.open(image_path) as handle:
            image = np.asarray(handle.convert("L"), dtype=np.float32)
        with Image.open(mask_path) as handle:
            mask = np.asarray(handle.convert("L"), dtype=np.uint8)
        if image.shape != (512, 512) or mask.shape != (512, 512):
            raise ValueError(f"Expected pre-resized 512x512 image/mask for {sample_id}")

        # The official augmentation independently flips both axes and transposes.
        if self.training and random.random() < 0.5:
            image, mask = image[::-1, :], mask[::-1, :]
        if self.training and random.random() < 0.5:
            image, mask = image[:, ::-1], mask[:, ::-1]
        if self.training and random.random() < 0.5:
            image, mask = image.T, mask.T

        image = (image - TRAIN_MEAN) / TRAIN_STD
        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).unsqueeze(0)
        mask_tensor = torch.from_numpy(np.ascontiguousarray(mask > 127)).float().unsqueeze(0)
        return image_tensor, mask_tensor, sample_id, source_from_id(sample_id)
