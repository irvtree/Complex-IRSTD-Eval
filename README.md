# Complex-IRSTD-Eval

Complex-IRSTD-Eval provides the code and evaluation protocols used for
complex-scene infrared target detection experiments. The repository covers two
experimental tracks:

1. unified evaluation of single-frame infrared small-target segmentation
   methods on `IRSTD_Combined_512`;
2. evaluation of high-dynamic-range infrared preprocessing methods on FLIR
   ADAS.

## Single-frame infrared small-target detection

The benchmark compares 12 representative methods:

- ALCNet
- ISNet
- DNANet
- UIU-Net
- SCTransNet
- MiM-ISTD
- DRPCA-Net
- BGM
- SAM-SPL
- DHiF
- DURD
- MSHNet

All methods use the same fixed data split, 512 × 512 input resolution, binary
mask convention, probability threshold, and evaluation implementation.
Per-method optimizers, learning rates, batch sizes, losses, schedulers, and
training epochs are recorded in
[`configs/single_frame_methods.json`](configs/single_frame_methods.json).

The benchmark contains 4,652 images collected from IRDST, IRSTD-1K,
NUDT-SIRST, and SIRST-v2. The fixed split contains 3,271 training images and
1,381 evaluation images. Sample IDs, source mappings, annotations, and split
files are provided under [`dataset_metadata/irstd_combined_512`](dataset_metadata/irstd_combined_512).

## High-dynamic-range preprocessing

The FLIR ADAS experiments evaluate eight preprocessing methods:

- Min-max
- Gamma-0.5
- P1-P99
- CLAHE
- Guided-DDE
- Gradient-domain enhancement
- DRCE-LOC
- Fieldscale

The preprocessing parameters and detector settings are recorded in
[`configs/dynamic_range_methods.json`](configs/dynamic_range_methods.json).
Preparation, training, and evaluation scripts are available under `tools/`.

## Repository structure

```text
adapters/               model adapters for the 12 single-frame methods
configs/                experiment settings and upstream revisions
dataset_metadata/       fixed splits, annotations, and validation summaries
docs/                   data and evaluation protocols
overlays/               configuration files installed over upstream projects
patches/                detector compatibility patches
results/                paper-facing result tables
scripts/                dependency bootstrap and release checks
tests/                  protocol and preprocessing tests
tools/                  data preparation, training, and evaluation tools
```

## Installation

The official model repositories are downloaded at the revisions specified in
[`configs/upstreams.json`](configs/upstreams.json). Select the required track:

```bash
python scripts/bootstrap_upstreams.py --track single-frame
python scripts/bootstrap_upstreams.py --track dynamic-range
```

Environment specifications for the single-frame methods are included with
their adapters. Generic pretrained weights, when required, should be obtained
from the corresponding official project. See [`docs/weights.md`](docs/weights.md)
for the expected files and verification information.

## Data preparation

### Dataset availability

The datasets used in this project will be released through Baidu Netdisk. The
download links and extraction codes below are placeholders and will be replaced
after the archives are finalized.

| Dataset | Baidu Netdisk | Extraction code |
|---|---|---|
| IRSTD_Combined_512 | [Download (coming soon)](https://pan.baidu.com/s/PLACEHOLDER_IRSTD) | `XXXX` |
| Cleaned FLIR ADAS v2 | [Download (coming soon)](https://pan.baidu.com/s/PLACEHOLDER_FLIR) | `XXXX` |

Place the extracted datasets in the following directories:

```text
datasets/IRSTD_Combined_512/
datasets/FLIR_ADAS/
```

Dataset download information and reconstruction instructions are provided in
[`docs/data_distribution.md`](docs/data_distribution.md).

## Running the single-frame benchmark

The unified runner supports model selection, GPU assignment, multiple seeds,
resume, smoke testing, status inspection, and result aggregation.

```bash
export IRSTD_ENV_ROOT=$HOME/anaconda3/envs

python tools/irstd_unified.py run \
  --experiment seed42 \
  --models all \
  --seeds 42 \
  --gpus 0 \
  --jobs 1 \
  --dry-run
```

All trainable parameters use random initialization. SAM-SPL loads the official
generic SAM2.1 Hiera-Tiny checkpoint into its frozen SAM trunk, while its
infrared-target-specific modules are randomly initialized.

Detailed protocols are available in
[`docs/single_frame_protocol.md`](docs/single_frame_protocol.md) and
[`docs/dynamic_range_protocol.md`](docs/dynamic_range_protocol.md).

## Third-party projects

Official model implementations remain subject to their respective licenses and
terms. Upstream sources and revisions are listed in
[`THIRD_PARTY.md`](THIRD_PARTY.md).
