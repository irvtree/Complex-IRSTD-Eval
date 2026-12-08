"""Adapter for the pre-resized IRSTD_Combined_512 dataset."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

MEAN = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
SOURCES = ("irdst", "irstd1k", "sirstv2", "nudtsirst")


def source_from_id(sample_id: str) -> str:
    for source in SOURCES:
        if sample_id.startswith(source + "_"):
            return source
    raise ValueError(f"Unknown source prefix: {sample_id}")


def tensors(image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255).unsqueeze(0).repeat(3, 1, 1)
    label = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)).unsqueeze(0)
    return (values - MEAN) / STD, label


class IRSTDCombined(Dataset):
    def __init__(self, root: str | Path, split: str, expected_size: int = 512, training: bool | None = None) -> None:
        self.root, self.split = Path(root).resolve(), split
        self.expected_size = expected_size
        self.training = split == "train" if training is None else training
        split_file = self.root / "splits" / f"{split}.txt"
        if not split_file.is_file():
            raise FileNotFoundError(split_file)
        self.sample_ids = [line.strip() for line in split_file.read_text().splitlines() if line.strip()]

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        sample_id = self.sample_ids[index]
        with Image.open(self.root / "images" / self.split / f"{sample_id}.png") as handle:
            image = handle.convert("L")
        with Image.open(self.root / "masks" / self.split / f"{sample_id}.png") as handle:
            mask = handle.convert("L")
        if image.size != mask.size:
            raise ValueError(f"Size mismatch for {sample_id}")
        if image.size != (self.expected_size, self.expected_size):
            raise ValueError(
                f"Expected pre-resized {self.expected_size}x{self.expected_size} sample "
                f"for {sample_id}, found {image.size}"
            )
        if self.training:
            image, mask = self._train_transform(image, mask)
        image_tensor, mask_tensor = tensors(image, mask)
        return image_tensor, mask_tensor, sample_id, source_from_id(sample_id)

    def _train_transform(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image, mask = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT), mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if random.random() < 0.5:
            image = image.filter(ImageFilter.GaussianBlur(random.random()))
        return image, mask
