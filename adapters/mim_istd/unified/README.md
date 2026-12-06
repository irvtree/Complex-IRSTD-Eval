# MiM-ISTD on IRSTD_Combined_512

This runtime imports the complete official network from the parent directory at
commit `b1cace9bf4c682456b351682f608d4f3e701e42d`. It retains the convolutional
stem, four-stage Inner/Outer Mamba encoder, ResNet-style decoder, Dice loss, and
paper-specified Adagrad settings (`lr=0.06`, `weight_decay=0.0004`). The unified
default is 1000 epochs, matching the longer of the paper's two schedules.

The author repository publishes only `mim_network.py`, without its data loader,
loss implementation, optimizer construction, or training entry point. This
adapter therefore records the otherwise ambiguous choices explicitly: Dice is
calculated per image with smooth 1, the learning rate is constant, and the only
training augmentation is horizontal flip. No crop or runtime resize is used.

Images and masks come directly from `datasets/IRSTD_Combined_512` and are
checked as 512x512. Grayscale input is normalized using statistics calculated
from the 3,271 training images only (mean `99.8725847380127`, std
`43.766553011391736`) and repeated to the official three-channel input.

The CUDA extensions must be built against the active PyTorch/CUDA runtime:

```bash
conda env create -f environment.yml
conda activate irstd_mim_istd
CUDA_HOME=/usr/local/cuda pip install \
  causal-conv1d==1.4.0 mamba-ssm==2.2.4 --no-build-isolation
python train.py --device cuda:0 \
  --output-dir ../../../logs/mim_istd_irstd_combined
```

```bash
python train.py --eval \
  --checkpoint ../../../logs/mim_istd_irstd_combined/best_iou.pt \
  --device cuda:0 \
  --output-dir ../../../logs/mim_istd_irstd_combined_eval \
  --save-predictions
```

The paper used global batch 32 on two A6000 GPUs at its original resolution.
The default physical batch is four for one GPU at 512x512. Checkpoints contain
optimizer state and support `--resume`; evaluation reports overall and
source-wise IoU, nIoU, positive-only nIoU, precision, recall, F1, and
background-image accuracy.

No pretrained weight is used. The released checkpoint is described only as
trained on "SIRST"; its sample-level disjointness from the unified SIRST-v2
split cannot be established, so it is excluded from fair training and final
evaluation.
