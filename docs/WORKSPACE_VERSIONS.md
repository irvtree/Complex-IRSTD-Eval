# Reproducibility lock

| Component | Source revision | Runtime |
|---|---|---|
| YOLOv8 | tag `v8.3.0`, commit `6e43d1e1e5db72afbf686dee6745669bcb124b0a` | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| DQ-DETR | commit `6c7b0290bbe43c56d9c289392d086d07b06bba65` | Python 3.9, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| RT-DETR | commit `1c8ac3f7ba84f14bd5651ab7b1b70d69a5f55f47` | Python 3.9, PyTorch 2.0.1+cu117, torchvision 0.15.2+cu117, NumPy 1.26.4, Transformers 4.30.2 |
| ALCNet | official commit `5f71be58e2b703505005a75edbdf780647540fee`; local structure-equivalent PyTorch port | Python 3.10, PyTorch 2.4.0+cu124, NumPy 1.26.4, Pillow 12.2.0 |
| ISNet | official commit `c5a7548a9abca04208fdf7bd5a5ee97e33cc056d`; local modern runtime with torchvision DCNv2 backend | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| DNANet | official commit `21584be00d19bc3080c78deee0953af250bed99b`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| UIU-Net | official commit `625023aae55fed804460fb275fcec222f2c9c442`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| SCTransNet | official commit `e0276283794e9a54db334c2105f6e70107312202`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4, einops 0.8.1, ml-collections 0.1.1 |
| MiM-ISTD | official commit `b1cace9bf4c682456b351682f608d4f3e701e42d`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, mamba-ssm 2.2.4, causal-conv1d 1.4.0, timm 0.4.12 |
| DRPCA-Net | official commit `fe8250cf483674653ab38db31cee214d2a82b081`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| BGM | official commit `1d4f1f46dd6bc8afa5c8b20733979b548a56e2a9`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |
| SAM-SPL | official commit `1bde7b510ba00eb0ba92a8705f37bac298070e66`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4, einops 0.8.1, iopath 0.1.10 |
| DHiF | official commit `06862c844bc16a3b5ee0d0019e5ae24f0f1bb4e7`; local MTU-Net+DHiF unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4, einops 0.8.1, scikit-image 0.25.2 |
| DURD | official commit `72dc5eb6812bdbfb3b013e1cee856d5398111171`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 2.2.5, scikit-image 0.25.2, scikit-learn 1.7.2 |
| MSHNet | official MSHNet commit `7c5194b8caeb3329ba8a67c75a6928d4dbeb3582`; SD-loss helper sourced from official PConv/SD-loss commit `a801f043c83f73aa9af9ab2f689e59ebef928fc4`; local unified-data runtime | Python 3.10, PyTorch 2.4.0+cu124, torchvision 0.19.0+cu124, NumPy 1.26.4 |

## Weights

| File | SHA-256 |
|---|---|
| `weights/yolov8s.pt` | `1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a` |
| `weights/rtdetr_r18vd_coco.pth` | `3ba8b5c909c9a1c4f21e96d0a7251ab1a485093955ca327d0061fef8d33c66f0` |
| `weights/pretrain_model.pth` | `e6c3723b0f82c7aa6a6954576ad4e572bab1f87b57281069dd1814afedc16abe` |
| `models/sam_spl/sam_spl/sam2_ckpt/sam2.1_hiera_tiny.pt` | `7402e0d864fa82708a20fbd15bc84245c2f26dff0eb43a4b5b93452deb34be69` |

The listed hashes identify external initialization files used by the recorded
experiments. No weight file is included in this repository. The single-frame
methods use random initialization except for the frozen generic SAM2.1 trunk
of SAM-SPL.
