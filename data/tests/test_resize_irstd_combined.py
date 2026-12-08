import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from resize_irstd_combined import resize_binary_mask


def test_downsampling_preserves_tiny_target() -> None:
    mask = np.zeros((1024, 1024), dtype=np.uint8)
    mask[511:513, 511:513] = 255
    resized = resize_binary_mask(Image.fromarray(mask), (512, 512))
    assert resized.shape == (512, 512)
    assert set(np.unique(resized)) <= {0, 255}
    assert resized.max() == 255
