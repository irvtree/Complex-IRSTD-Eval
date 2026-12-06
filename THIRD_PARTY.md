# Third-party sources

`scripts/bootstrap_upstreams.py` fetches third-party projects at the revisions
recorded in `configs/upstreams.json`. Those checkouts are ignored by Git and
remain governed by their upstream terms. This repository does not redistribute
their model weights.

License files present in the pinned local checkouts include:

- DNANet, MiM-ISTD, BGM, DURD, PConv/SD-loss: MIT;
- UIU-Net and RT-DETR: Apache-2.0;
- Ultralytics YOLOv8: AGPL-3.0.

No license file was found at the pinned checkout root for ALCNet, ISNet,
SCTransNet, DRPCA-Net, SAM-SPL, DHiF, or DQ-DETR. Their complete source trees
are therefore not vendored here; users obtain them directly from the
corresponding upstream repository. Local adapters contain the minimum dataset,
orchestration, metric, compatibility, and architecture glue needed by this
benchmark. Publication maintainers should confirm the applicable terms with
the upstream authors before assigning a permissive license to those portions.

MSHNet is the method reported in the formal 12-method comparison. Its official
source is fetched directly; the PConv/SD-loss repository is used only for the
SD-loss helper required by the recorded MSHNet recipe. Standalone PConv is not
reported as a formal single-frame method.
