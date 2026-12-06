# DNANet on IRSTD_Combined_512

This runtime uses the official DNANet implementation in the parent directory
at commit `21584be00d19bc3080c78deee0953af250bed99b`. The unified baseline is
the paper's DNANet-ResNet-18, channel-size-three configuration with four-output
deep supervision, global Soft-IoU loss, Adagrad at 0.05, cosine scheduling to
1e-5, and 1500 epochs.

The legacy script calls `scheduler.step()` only once during initialization.
This runtime applies the configured cosine scheduler once after every epoch and
stores its state in each checkpoint, matching the intended training schedule.

All train and val samples are read from the pre-resized
`datasets/IRSTD_Combined_512` dataset and strictly checked as 512x512. Only
horizontal flip and Gaussian blur are applied during training.

```bash
conda activate irstd_dnanet
cd models/dnanet/unified
python train.py --device cuda:0 --output-dir ../../../logs/dnanet_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/dnanet_irstd_combined/best_iou.pt \
  --device cuda:0 --output-dir ../../../logs/dnanet_irstd_combined_eval \
  --save-predictions
```

The repository's `pretrain_DNANet_model.tar` is a NUDT-SIRST-trained checkpoint
and is not used to initialize the unified experiment because NUDT-SIRST is part
of the combined train/val data. Using it would introduce leakage and make the
comparison with from-scratch methods invalid.
