# Third-party projects

Official implementations are downloaded by `single_frame/setup.py` and
`dynamic_range/setup.py` at the revisions in their respective `configs/`
directories. Their source trees and weights are not committed to this repository.

The single-frame comparison builds on the official projects for ALCNet, ISNet,
DNANet, UIU-Net, SCTransNet, MiM-ISTD, DRPCA-Net, BGM, SAM-SPL, DHiF, DURD,
and MSHNet. The MSHNet recipe also uses the SD-loss helper from the official
PConv/SD-loss project.

The high-dynamic-range experiments build on Ultralytics YOLOv8, DQ-DETR,
RT-DETR, and Fieldscale. Minimal local patches are kept under
`dynamic_range/patches/` so the
recorded data format and evaluation settings can be reproduced from pinned
upstream revisions.

All third-party projects remain subject to their own licenses and terms. Known
license files in the pinned sources include MIT (DNANet, MiM-ISTD, BGM, DURD,
PConv/SD-loss), Apache-2.0 (UIU-Net, RT-DETR), and AGPL-3.0 (Ultralytics
YOLOv8). Refer to each upstream repository for the authoritative license.
