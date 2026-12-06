# UIU-Net on IRSTD_Combined_512

This runtime uses the official full UIU-Net source in the parent directory at
commit `625023aae55fed804460fb275fcec222f2c9c442`. It retains the nested RSU
encoder/decoder, four interactive cross-attention fusion levels, seven-output
BCE supervision, Adam at 0.001, and 500 epochs.

All images and masks are read from `datasets/IRSTD_Combined_512` and checked as
512x512. The author's per-image maximum normalization followed by ImageNet
normalization is retained. The original 320-to-288 resize/crop is replaced by
the shared fixed-size dataset; only horizontal flip and Gaussian blur are used
as size-preserving training augmentation.

```bash
conda activate irstd_uiunet
cd models/uiunet/unified
python train.py --device cuda:0 --output-dir ../../../logs/uiunet_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/uiunet_irstd_combined/best_iou.pt \
  --device cuda:0 --output-dir ../../../logs/uiunet_irstd_combined_eval \
  --save-predictions
```

Training batch size must be at least two because the interactive attention
branch applies BatchNorm after global pooling. No pretrained weight is used;
the official download is not bundled in the repository and its training split
cannot be proven disjoint from the unified benchmark.

Evaluation uses the raw primary probability map at the shared threshold 0.5.
The legacy test script's per-image `normPRED` min-max normalization is omitted
because it would give UIU-Net a method-specific decision rule. On an A100,
512x512 batch 3 is validated in FP32. AMP is rejected because gradient scaling
skips the optimizer update. Use an otherwise lightly loaded GPU with roughly
60 GB available, or reduce the batch size to two.
