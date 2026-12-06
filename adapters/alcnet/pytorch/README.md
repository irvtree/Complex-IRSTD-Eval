# ALCNet PyTorch runtime

This directory ports the official MXNet `MPCMResNetFPN` ALCNet implementation
to PyTorch and connects it to `datasets/IRSTD_Combined_512`. The untouched official
source and MXNet checkpoint remain in the parent directory at commit
`5f71be58e2b703505005a75edbdf780647540fee`.

The default model and optimization settings follow the official best model:

- three ResNet stages with four blocks each and channels 16/32/64;
- multi-scale cyclic-shift local contrast with distances 13 and 17;
- bottom-up local attentional modulation;
- batch-global Soft-IoU loss and Adagrad with learning rate 0.1;
- whole-image 512x512 resize for both training and validation, and 300 epochs.

Binary masks use area-preserving downsampling before thresholding so that a
2-3 pixel target cannot disappear solely because of nearest-neighbor sampling.
The fixed whole-image resize is the unified benchmark convention. It
intentionally replaces the author's random-scale 480x480 training crop; only
horizontal flip and Gaussian blur remain as size-preserving augmentation.
The loader requires pre-resized 512x512 files and does not resize at runtime.

## Train

```bash
conda activate irstd_alcnet
cd models/alcnet/pytorch
python train.py --device cuda:0 --output-dir ../../../logs/alcnet_irstd_combined
```

Use `--amp` to reduce memory use. Checkpoints are written as `last.pt`,
`best_iou.pt`, and `best_niou.pt`. Resume with `--resume PATH`.

## Evaluate

```bash
python train.py \
  --eval \
  --checkpoint ../../../logs/alcnet_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/alcnet_irstd_combined_eval \
  --save-predictions
```

The evaluator reports overall and source-wise IoU, the paper's sample-normalized
IoU, positive-only nIoU, precision, recall, F1, and negative-image accuracy.
Following the official implementation, an empty target/prediction pair
contributes zero to the paper-compatible `niou`; `niou_positive` and
`negative_image_accuracy` make the behavior on SIRST-v2 background images
explicit.
