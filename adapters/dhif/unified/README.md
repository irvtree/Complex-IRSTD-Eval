# DHiF on IRSTD_Combined_512

This runtime imports the official TCSVT 2026 source at commit
`06862c844bc16a3b5ee0d0019e5ae24f0f1bb4e7`. DHiF is a drop-in convolution,
and the release evaluates it in several detectors. This adapter uses the
authors' default training configuration, MTU-Net+DHiF, containing four DHiF
layers in the first two encoder stages.

The release's aggregate `model/__init__.py` imports comparison classes that
were later deleted. The unified entry point registers the official model
directory as a package path and imports the intact MTU and DHiF files directly;
no official source file is modified.

Images come directly from `datasets/IRSTD_Combined_512`. Complete 512x512
single-channel frames use unified train-only normalization statistics. Runtime
crop and resize are disabled, while axis flips and transpose remain.

The official optimization recipe is retained: global Soft-IoU, Adam at
`5e-4`, 500 epochs, seed 1337, and MultiStepLR with gamma 0.5 at epochs
100/150/200/250/300/350/400/450/500. Because DHiF materializes dynamic local
filter banks, the physical 512x512 batch is selected by a forward/backward
memory probe. `--grad-accum-steps` keeps the optimizer-update batch close to
the official effective batch of 16; both values are recorded in
`run_config.json`.

```bash
conda activate irstd_dhif
python train.py --device cuda:0 \
  --output-dir ../../../logs/dhif_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/dhif_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/dhif_irstd_combined_eval \
  --save-predictions
```

Evaluation reports overall and source-wise IoU, nIoU, positive-only nIoU,
precision, recall, F1, and background-image accuracy at threshold 0.5.

The official repository does not bundle pretrained checkpoints. Unified
training starts from random initialization.
