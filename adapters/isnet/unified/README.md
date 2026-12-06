# ISNet on IRSTD_Combined

This directory is a modern runtime for the official ISNet source preserved in
the parent directory at commit `c5a7548a9abca04208fdf7bd5a5ee97e33cc056d`.
The architecture, TFD shape branch, TTOA, gradient supervision, Soft-IoU loss,
and official optimization defaults are retained. The obsolete local DCNv2
extension is replaced with the equivalent maintained
`torchvision.ops.deform_conv2d` operator.
Modern PyTorch requires BCE targets in `[0,1]`, so gradient-mask magnitudes are
saturated at one; this only converts corner magnitude `sqrt(2)` to a binary
edge and avoids an exception in the author training code.
Training intentionally uses the official FP32 precision. AMP is rejected
because its first DCN/edge-loss update can overflow and be silently skipped.
For the unified benchmark, every complete image and mask is resized directly
to 512x512 for both training and validation. This intentionally replaces the
author's random-scale 480x480 crop. Training retains horizontal flip, Gaussian
blur, and ImageNet normalization. The repository's additional
Albumentations color/noise/distortion stack is intentionally omitted so ISNet
does not receive a model-specific augmentation advantage over other methods.
The loader reads `datasets/IRSTD_Combined_512`, verifies every sample is already
512x512, and performs no runtime resize.

```bash
conda env create -f environment.yml
conda activate irstd_isnet
python train.py --device cuda:0 --output-dir ../../../logs/isnet_irstd_combined
```

Evaluate a checkpoint with overall and source-wise metrics:

```bash
python train.py --eval --checkpoint ../../../logs/isnet_irstd_combined/best_iou.pt \
  --device cuda:0 --output-dir ../../../logs/isnet_irstd_combined_eval --save-predictions
```

The combined `val` split is used both for checkpoint selection and final
reporting, so reported results should disclose the resulting selection bias.
