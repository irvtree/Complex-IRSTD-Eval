# BGM on IRSTD_Combined_512

This runtime imports the official `BasicUNet_plus` from the parent directory at
commit `1d4f1f46dd6bc8afa5c8b20733979b548a56e2a9`. It retains the paper's BGM
proxy task: 20% of randomly selected 16x16 background blocks are replaced with
the image mean, while a 7x7 dilation protects target pixels. Original and
background-masked images are concatenated and supervised with the same mask.
Only the original image is used at validation and inference time.

All inputs come directly from `datasets/IRSTD_Combined_512` and must be
512x512. The original 256 random crop is removed. Independent axis flips and
transpose remain, and normalization follows the official raw-value mean/std
convention using statistics from the 3,271 unified training images only.

The official optimization recipe is retained: global Soft-IoU over the doubled
batch, Adam at 5e-4, MultiStepLR milestones 200/300 with gamma 0.1, 400 epochs,
and seed 42. Physical batch four becomes forward batch eight after proxy
concatenation; reduce it if GPU capacity is limited.

```bash
conda env create -f environment.yml
conda activate irstd_bgm
python train.py --device cuda:0 \
  --output-dir ../../../logs/bgm_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/bgm_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/bgm_irstd_combined_eval \
  --save-predictions
```

Checkpoints include optimizer and scheduler state and support `--resume`.
Evaluation reports overall and source-wise IoU, nIoU, positive-only nIoU,
precision, recall, F1, and background-image accuracy at threshold 0.5.

No pretrained weight is used. The authors' downloadable checkpoints correspond
to NUAA-SIRST, NUDT-SIRST, and IRSTD-1K experiments, so their training data
overlaps or cannot be proven disjoint from this unified benchmark.
