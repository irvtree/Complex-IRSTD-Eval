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

Pinned upstream revisions are stored in `configs/upstreams.json`.
