"""Dataset adapter for the pre-resized IRSTD_Combined_512 images and masks."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset


IMAGENET_MEAN = torch.tensor((0.485, 0.456, 0.406), dtype=torch.float32).view(3, 1, 1)
IMAGENET_STD = torch.tensor((0.229, 0.224, 0.225), dtype=torch.float32).view(3, 1, 1)
SOURCES = ("irdst", "irstd1k", "sirstv2", "nudtsirst")


def source_from_id(sample_id: str) -> str:
    for source in SOURCES:
        if sample_id.startswith(f"{source}_"):
            return source
    raise ValueError(f"Cannot infer source dataset from ID: {sample_id}")


def to_tensor(image: Image.Image, mask: Image.Image) -> tuple[torch.Tensor, torch.Tensor]:
    image_array = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).unsqueeze(0).repeat(3, 1, 1)
    image_tensor = (image_tensor - IMAGENET_MEAN) / IMAGENET_STD
    mask_array = (np.asarray(mask.convert("L"), dtype=np.uint8) > 127).astype(np.float32)
    return image_tensor, torch.from_numpy(mask_array).unsqueeze(0)


class IRSTDCombinedSegmentation(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str,
        expected_size: int = 512,
        training: bool | None = None,
    ) -> None:
        self.root = Path(root).resolve()
        self.split = split
        self.expected_size = expected_size
        self.training = split == "train" if training is None else training
        split_path = self.root / "splits" / f"{split}.txt"
        if not split_path.is_file():
            raise FileNotFoundError(f"Missing combined-dataset split: {split_path}")
        self.sample_ids = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
        if not self.sample_ids:
            raise ValueError(f"Empty combined-dataset split: {split_path}")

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
        if image.size != mask.size:
            raise ValueError(f"Image/mask size mismatch for {sample_id}: {image.size} vs {mask.size}")
        if image.size != (self.expected_size, self.expected_size):
            raise ValueError(
                f"Expected pre-resized {self.expected_size}x{self.expected_size} sample "
                f"for {sample_id}, found {image.size}"
            )
        if self.training:
            image, mask = self._train_transform(image, mask)
        image_tensor, mask_tensor = to_tensor(image, mask)
        return image_tensor, mask_tensor, sample_id, source_from_id(sample_id)

    def _train_transform(self, image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

        if random.random() < 0.5:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.random()))
        return image, mask
