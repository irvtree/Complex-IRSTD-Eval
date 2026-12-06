# DRPCA-Net on IRSTD_Combined_512

This runtime imports the complete official DRPCA-Net from the parent directory
at commit `fe8250cf483674653ab38db31cee214d2a82b081`. It retains six dynamic RPCA
unfolding stages, the dynamic sparse and residual-group modules, Soft-IoU target
loss, reconstruction MSE weighted by 0.1, Adam at 1e-4, per-iteration polynomial
learning-rate decay with power 0.9, and 400 epochs. These settings are taken
from the logs bundled with all four released checkpoints.

Images and masks are read directly from `datasets/IRSTD_Combined_512` and must
be 512x512. The official single-channel divide-by-255 input convention and its
independent axis flips/transpose are retained; the original runtime resize to
256 is removed. The physical batch is reduced from eight to two because a
512x512 frame has four times as many pixels.

```bash
conda env create -f environment.yml
conda activate irstd_drpca_net
python train.py --device cuda:0 \
  --output-dir ../../../logs/drpca_net_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/drpca_net_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/drpca_net_irstd_combined_eval \
  --save-predictions
```

Checkpoints include optimizer state and support `--resume`. Evaluation reports
overall and source-wise IoU, nIoU, positive-only nIoU, precision, recall, F1,
and background-image accuracy at probability threshold 0.5.

The four official checkpoints are retained and tested for strict architecture
compatibility, but none is used for unified training. They were separately
trained on IRSTD-1K, NUDT-SIRST, SIRST-Aug, and SIRSTV1, so several directly
overlap the unified benchmark and the remainder are not proven sample-disjoint.
