# MSHNet on IRSTD_Combined_512

The formal Table 5 baseline uses the unmodified official MSHNet carrier with
scale-based dynamic mask loss (SDM) and `delta=0.5`. The related PConv source is
fixed at commit
`a801f043c83f73aa9af9ab2f689e59ebef928fc4`; the MSHNet carrier is fixed at
commit `7c5194b8caeb3329ba8a67c75a6928d4dbeb3582`.

The standalone PConv variant is retained only as an implementation dependency
and is not included as one of the 12 formal methods.

The adapter reads the fixed 3,271/1,381 train/validation split and always emits
512x512 tensors. It preserves MSHNet's grayscale-to-RGB ImageNet normalization,
random scale/crop, horizontal flip, and Gaussian blur. Training retains
Adagrad `0.05`, 400 epochs, a five-epoch warm-up phase, multi-scale supervision,
and SDM `delta=0.5`. The Table 5 run uses batch size four and AMP.

The released IRSTD-1K weights are not used because IRSTD-1K samples overlap the
unified benchmark.

```bash
conda activate irstd_pconv
cd models/pconv/unified
python train.py \
  --device cuda:0 --variant mshnet --loss sdm --batch-size 4 --amp \
  --output-dir ../../../logs/mshnet_irstd_combined
```

Evaluation reports overall and per-source IoU, nIoU, positive-only nIoU,
precision, recall, F1, and negative-image accuracy:

```bash
python train.py --eval \
  --variant mshnet --loss sdm \
  --checkpoint ../../../logs/mshnet_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/mshnet_irstd_combined_eval \
  --save-predictions
```

The shared validation set is used for checkpoint selection and final reporting,
so reported results may contain selection bias.
