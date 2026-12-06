"""MSHNet/PConv adapter for the fixed 512x512 unified dataset."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps
from torch.utils.data import Dataset

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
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

    @staticmethod
    def _augment(image: Image.Image, mask: Image.Image) -> tuple[Image.Image, Image.Image]:
        if random.random() < 0.5:
            image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        long_size = random.randint(256, 1024)
        width, height = image.size
        if height > width:
            output_height = long_size
            output_width = int(width * long_size / height + 0.5)
        else:
            output_width = long_size
            output_height = int(height * long_size / width + 0.5)
        image = image.resize((output_width, output_height), Image.Resampling.BILINEAR)
        mask = mask.resize((output_width, output_height), Image.Resampling.NEAREST)
        pad_width = max(0, 512 - output_width)
        pad_height = max(0, 512 - output_height)
        if pad_width or pad_height:
            image = ImageOps.expand(image, border=(0, 0, pad_width, pad_height), fill=0)
            mask = ImageOps.expand(mask, border=(0, 0, pad_width, pad_height), fill=0)
        width, height = image.size
        left = random.randint(0, width - 512)
        top = random.randint(0, height - 512)
        image = image.crop((left, top, left + 512, top + 512))
        mask = mask.crop((left, top, left + 512, top + 512))
        if random.random() < 0.5:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.random()))
        return image, mask

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, str, str]:
        sample_id = self.sample_ids[index]
        image_path = self.root / "images" / self.split / f"{sample_id}.png"
        mask_path = self.root / "masks" / self.split / f"{sample_id}.png"
        if not image_path.is_file() or not mask_path.is_file():
            raise FileNotFoundError(f"Missing image/mask pair for {sample_id}")
        with Image.open(image_path) as handle:
            image = handle.convert("RGB")
        with Image.open(mask_path) as handle:
            mask = handle.convert("L")
        if image.size != (512, 512) or mask.size != (512, 512):
            raise ValueError(f"Expected pre-resized 512x512 image/mask for {sample_id}")
        if self.training:
            image, mask = self._augment(image, mask)
        image_array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
        image_array = (image_array - IMAGENET_MEAN) / IMAGENET_STD
        mask_array = (np.asarray(mask, dtype=np.uint8) > 127).astype(np.float32)[None]
        return (
            torch.from_numpy(np.ascontiguousarray(image_array)),
            torch.from_numpy(np.ascontiguousarray(mask_array)),
            sample_id,
            source_from_id(sample_id),
        )
