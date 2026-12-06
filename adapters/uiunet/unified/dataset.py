"""Adapter for UIU-Net on the pre-resized IRSTD_Combined_512 dataset."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset

MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)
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
            image = handle.convert("L")
        with Image.open(mask_path) as handle:
            mask = handle.convert("L")
        if image.size != (512, 512) or mask.size != (512, 512):
            raise ValueError(f"Expected pre-resized 512x512 image/mask for {sample_id}")
        if self.training and random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if self.training and random.random() < 0.5:
            image = image.filter(ImageFilter.GaussianBlur(random.random()))

        pixels = np.asarray(image, dtype=np.float32) / 255
        maximum = float(pixels.max())
        if maximum > 1e-6:
            pixels = pixels / maximum
        image_tensor = torch.from_numpy(pixels).unsqueeze(0).repeat(3, 1, 1)
        image_tensor = (image_tensor - MEAN) / STD
        mask_tensor = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32)).unsqueeze(0)
        return image_tensor, mask_tensor, sample_id, source_from_id(sample_id)
