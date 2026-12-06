# SAM-SPL on IRSTD_Combined_512

This runtime imports the official SAM-SPL implementation at commit
`1bde7b510ba00eb0ba92a8705f37bac298070e66`. It uses the official `spl_t`
configuration with the SAM2.1 Hiera-Tiny encoder, self-prompt generator,
bidirectional transformer interaction, mutual-calibration skip fusion, and
three supervised mask outputs.

The generic Meta SAM2.1 Hiera-Tiny checkpoint is required and its frozen trunk
provides the SAM guidance described by the method. Its expected SHA-256 is
`7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69`.
Download it when absent with:

```bash
wget -P ../sam_spl/sam2_ckpt \
  https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_tiny.pt
```

Images come directly from `datasets/IRSTD_Combined_512`. The grayscale channel
is repeated three times for the official RGB input and normalized with unified
train-only statistics. Complete 512x512 frames are used without runtime resize,
random scaling, cropping, or dataset-specific copy-paste. Axis flips and
transpose remain as label-preserving augmentation.

The official optimization recipe is retained: summed BCE over three outputs,
Adan at `1e-2` with weight decay `1e-4`, cosine decay to `1e-6`, 300 epochs,
and seed 2727. Physical batch two is the conservative 512x512 default.

```bash
conda activate irstd_sam_spl
python train.py --device cuda:0 \
  --output-dir ../../../logs/sam_spl_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/sam_spl_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/sam_spl_irstd_combined_eval \
  --save-predictions
```

Evaluation uses the first mask output, matching the official test script, and
reports overall and source-wise IoU, nIoU, positive-only nIoU, precision,
recall, F1, and background-image accuracy at probability threshold 0.5.

No infrared-task checkpoint is used. The released NUDT-SIRST and IRSTD-1k
weights overlap this benchmark, while the other task checkpoints cannot be
established as sample-disjoint from the unified sources.
