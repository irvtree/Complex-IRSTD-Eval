# Tested environments

The single-frame adapters were tested primarily with Python 3.10, PyTorch
2.4.0, torchvision 0.19.0, CUDA 12.4, and NVIDIA A100 GPUs. Each adapter has a
method-specific `environment.yml`; use those files instead of forcing every
method into one environment.

Notable method-specific dependencies include:

| Method | Additional dependencies |
|---|---|
| SCTransNet | einops 0.8.1, ml-collections 0.1.1 |
| MiM-ISTD | einops 0.8.1, timm 0.4.12 and the official Mamba dependencies |
| SAM-SPL | einops 0.8.1, iopath 0.1.10 |
| DHiF | einops 0.8.1, scikit-image 0.25.2 |
| DURD | scikit-image, scikit-learn |

The dynamic-range detector environments used in the recorded experiments were:

| Detector | Python | PyTorch | torchvision | CUDA |
|---|---:|---:|---:|---:|
| YOLOv8 / YOLOv8-PConv | 3.10 | 2.4.0 | 0.19.0 | 12.4 |
| DQ-DETR | 3.9 | 2.4.0 | 0.19.0 | 12.4 |
| RT-DETR-R18 | 3.9 | 2.0.1 | 0.15.2 | 11.7 |

Pinned upstream revisions are stored in `configs/upstreams.json`. CUDA extension
builds, such as DQ-DETR operators, must use the compiler toolchain compatible
with the selected PyTorch/CUDA environment.
