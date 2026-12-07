# MSHNet adapter

This adapter trains the official MSHNet architecture on the fixed
IRSTD_Combined_512 split using SDM loss (`delta=0.5`). The recorded recipe uses
Adagrad with learning rate 0.05, batch size 4, five warm-up epochs, 400 total
epochs, multi-scale supervision, and AMP.

The MSHNet source is pinned at commit
`7c5194b8caeb3329ba8a67c75a6928d4dbeb3582`. The SD-loss helper is obtained
from the pinned PConv/SD-loss repository during bootstrap.

```bash
conda activate irstd_mshnet
cd models/mshnet/unified

python train.py \
  --device cuda:0 \
  --variant mshnet \
  --loss sdm \
  --batch-size 4 \
  --epochs 400 \
  --lr 0.05 \
  --amp \
  --output-dir ../../../logs/mshnet_seed42
```

Evaluate a checkpoint and optionally save prediction masks:

```bash
python train.py \
  --eval \
  --variant mshnet \
  --loss sdm \
  --checkpoint ../../../logs/mshnet_seed42/last.pt \
  --device cuda:0 \
  --output-dir ../../../logs/mshnet_seed42/evaluation \
  --save-predictions
```

Evaluation reports overall and source-wise IoU, nIoU, positive-only nIoU,
precision, recall, F1, and negative-image accuracy.
