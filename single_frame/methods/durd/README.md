# DURD on IRSTD_Combined_512

This runtime uses the authors' official DURD source at commit
`72dc5eb6812bdbfb3b013e1cee856d5398111171` without modifying it. The model is
the official six-stage DURD with 2,466,035 parameters and is trained from
scratch because the repository does not publish pretrained weights.

The unified adapter reads the fixed 3,271/1,381 train/validation split directly
at 512x512. Images retain the official `ToTensor` intensity convention
(`[0,1]`); there is no runtime resizing, normalization, or augmentation. Masks
are binary. The official composite DURD loss, Adam learning rate `1e-3`, 300
epochs, and cosine schedule to `1e-5` are retained. The Table 5 run uses a
physical batch size of eight.

```bash
conda activate irstd_durd
cd models/durd/unified
python train.py \
  --device cuda:0 --batch-size 8 \
  --output-dir ../../../logs/durd_irstd_combined
```

Evaluation reports overall and per-source IoU, nIoU, positive-only nIoU,
precision, recall, F1, and negative-image accuracy:

```bash
python train.py --eval \
  --checkpoint ../../../logs/durd_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/durd_irstd_combined_eval \
  --save-predictions
```

The shared validation set is used both for checkpoint selection and final
reporting, so reported results may contain selection bias.
