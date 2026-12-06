# SCTransNet on IRSTD_Combined_512

This runtime imports the official SCTransNet network from the parent directory
at commit `e0276283794e9a54db334c2105f6e70107312202`. It retains the four-level
spatial-channel cross transformer, six-output BCE deep supervision, Adam at
0.001, ten-epoch warmup, cosine decay to 1e-5, and 1000 epochs.

Images and masks are read directly from `datasets/IRSTD_Combined_512` and must
be 512x512. The original 256 random crop is removed so every method sees the
same complete frame. The official axis flips and transpose remain. Input is
single-channel and normalized with the official per-image-statistic convention;
mean `99.8725847380127` and std `43.766553011391736` were calculated from the
3,271 unified training images only.

```bash
conda env create -f environment.yml
conda activate irstd_sctransnet
python train.py --device cuda:0 \
  --output-dir ../../../logs/sctransnet_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/sctransnet_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/sctransnet_irstd_combined_eval \
  --save-predictions
```

The default batch size is four for the larger 512 input; tune it only for GPU
capacity. Checkpoints include optimizer state and support `--resume`. Evaluation
reports overall and source-wise IoU, nIoU, positive-only nIoU, precision, recall,
F1, and background-image accuracy.

No pretrained weights are used. The authors' released weight was trained on
SIRST3, a mixture of NUAA-SIRST, NUDT-SIRST, and IRSTD-1K. NUDT-SIRST and
IRSTD-1K overlap this benchmark, so that weight is unsuitable for leakage-free
training or final evaluation here.
