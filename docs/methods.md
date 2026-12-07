# Single-frame method configurations

All methods use 512 × 512 inputs and a prediction threshold of 0.5. Trainable
parameters start from random initialization. SAM-SPL is the only exception at
the backbone level: it loads the generic SAM2.1 Hiera-Tiny checkpoint into a
frozen SAM trunk while its task-specific modules remain randomly initialized.

| Method | Epochs | Batch | Optimizer | Initial LR | Loss | Precision |
|---|---:|---:|---|---:|---|---|
| ALCNet | 300 | 2 | Adagrad | 0.1 | Soft-IoU | AMP |
| ISNet | 3000 | 6 | Adagrad | 0.05 | Soft-IoU + weighted BCE | FP32 |
| DNANet | 1500 | 4 | Adagrad | 0.05 | Deep-supervised Soft-IoU | AMP |
| UIU-Net | 500 | 3 | Adam | 0.001 | Seven-output BCE | FP32 |
| SCTransNet | 1000 | 4 | Adam | 0.001 | Six-output BCE | FP32 |
| MiM-ISTD | 1000 | 16 | Adagrad | 0.01 | Dice | FP32 |
| DRPCA-Net | 400 | 2 | Adam | 0.0001 | Sparse-target + reconstruction + weighted BCE | FP32 |
| BGM | 400 | 4 | Adam | 0.0005 | Soft-IoU with BGM proxy augmentation | FP32 |
| SAM-SPL | 300 | 8 | Adan | 0.001 | Multi-scale BCE | FP32 |
| DHiF | 500 | 16 | Adam | 0.0005 | Soft-IoU | FP32 |
| DURD | 300 | 8 | Adam | 0.001 | Official composite loss | FP32 |
| MSHNet | 400 | 4 | Adagrad | 0.05 | SDM, delta 0.5 | AMP |

Schedulers, warm-up settings, weight decay, loss coefficients, upstream
revisions, and machine-readable values are stored in
[`../configs/single_frame_methods.json`](../configs/single_frame_methods.json).
