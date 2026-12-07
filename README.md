# Complex-IRSTD-Eval

Code, fixed data splits, and evaluation tools for two complex-scene infrared
target detection studies:

| Track | Task | Data | Methods |
|---|---|---|---:|
| Single-frame comparison | Pixel-level infrared small-target segmentation | IRSTD_Combined_512 | 12 |
| High-dynamic-range study | Infrared preprocessing followed by object detection | Cleaned FLIR ADAS v2 | 8 preprocessing methods |

The repository contains experiment code and metadata. Dataset archives and
generic pretrained weights are distributed separately.

## Quick start

The example below installs and smoke-tests one single-frame method. Replace
`alcnet` with any name shown by `python tools/irstd_unified.py list`.

```bash
git clone https://github.com/irvtree/Complex-IRSTD-Eval.git
cd Complex-IRSTD-Eval

# Fetch the pinned official implementation and install its adapter.
python scripts/bootstrap_upstreams.py --track single-frame --models alcnet

# Create the method-specific Conda environment.
python scripts/create_envs.py --models alcnet

# After placing the dataset under datasets/IRSTD_Combined_512:
python scripts/doctor.py --track single-frame --models alcnet

# One training batch and one evaluation batch.
python tools/irstd_unified.py run \
  --experiment smoke_alcnet \
  --models alcnet \
  --seeds 42 \
  --gpus 0 \
  --smoke
```

See [Getting started](docs/getting_started.md) for complete single-frame and
high-dynamic-range workflows.

## Methods

### Single-frame comparison

ALCNet, ISNet, DNANet, UIU-Net, SCTransNet, MiM-ISTD, DRPCA-Net, BGM,
SAM-SPL, DHiF, DURD, and MSHNet are evaluated with a shared data split,
512 × 512 inputs, a probability threshold of 0.5, and the same metric
implementation. Training recipes are listed in [Method configurations](docs/methods.md).

### High-dynamic-range preprocessing

The FLIR ADAS study includes:

1. Min-max
2. Gamma-0.5
3. P1-P99
4. CLAHE
5. Guided-DDE
6. Gradient-domain enhancement
7. DRCE-LOC
8. Fieldscale

Exact parameters are stored in
[`configs/dynamic_range_methods.json`](configs/dynamic_range_methods.json).

## Datasets

| Dataset | Use | Download | Extraction code |
|---|---|---|---|
| IRSTD_Combined_512 | Single-frame comparison | [Baidu Netdisk — coming soon](https://pan.baidu.com/s/PLACEHOLDER_IRSTD) | `XXXX` |
| Cleaned FLIR ADAS v2 | High-dynamic-range study | [Baidu Netdisk — coming soon](https://pan.baidu.com/s/PLACEHOLDER_FLIR) | `XXXX` |

Expected layout:

```text
datasets/
├── IRSTD_Combined_512/
│   ├── images/{train,val}/
│   ├── masks/{train,val}/
│   ├── splits/{train,val}.txt
│   ├── manifest.csv
│   ├── validation_report.json
│   └── checksums.sha256
└── FLIR_ADAS/
    ├── raw/
    │   ├── images_thermal_train/{analyticsData,data}/
    │   ├── images_thermal_val/{analyticsData,data}/
    │   └── annotations/
    ├── processed/
    │   ├── images/{train,val}/
    │   ├── annotations/
    │   └── yolo/
    ├── derived/
    └── matched/
```

Split IDs and annotations are already available under `dataset_metadata/`.
Further details are in [Dataset preparation](docs/data_distribution.md).

## Common commands

List the available single-frame methods:

```bash
python tools/irstd_unified.py list
```

Preview commands without requiring data, environments, or GPUs:

```bash
python tools/irstd_unified.py run \
  --experiment preview \
  --models alcnet,isnet \
  --seeds 42 \
  --gpus 0 \
  --dry-run
```

Check a complete installation:

```bash
python tools/irstd_unified.py preflight --models all
```

Run the three-seed single-frame comparison:

```bash
python tools/irstd_unified.py run \
  --experiment unified_3seed \
  --models all \
  --seeds 42,1337,2727 \
  --gpus 0,1,2,3 \
  --jobs 4
```

Inspect and aggregate an experiment:

```bash
python tools/irstd_unified.py status --experiment unified_3seed
python tools/irstd_unified.py audit --experiment unified_3seed
python tools/irstd_unified.py summarize --experiment unified_3seed
```

## Results and protocols

- Compact result records: [`results/`](results/)
- Single-frame protocol: [`docs/single_frame_protocol.md`](docs/single_frame_protocol.md)
- High-dynamic-range protocol: [`docs/dynamic_range_protocol.md`](docs/dynamic_range_protocol.md)
- Tested software versions: [`docs/environment.md`](docs/environment.md)
- External weights: [`docs/weights.md`](docs/weights.md)

The fixed IRSTD evaluation split is used consistently across methods. It is not
an independently hidden test set, so evaluation-selected checkpoints are
identified as such in the result records.

## Repository structure

```text
adapters/               benchmark adapters for the 12 segmentation methods
configs/                experiment recipes and pinned upstream revisions
dataset_metadata/       fixed split IDs, annotations, and data reports
docs/                   setup and protocol documentation
patches/                minimal patches applied to detector repositories
results/                compact paper-facing result records
scripts/                installation, setup checking, and release utilities
tests/                  lightweight tests
tools/                  data preparation, training, and evaluation entry points
```

The maintained command-line entry points are indexed in
[`tools/README.md`](tools/README.md).

## Third-party code

Model implementations are fetched from their official repositories at pinned
revisions and remain subject to their respective terms. See
[`THIRD_PARTY.md`](THIRD_PARTY.md) for sources and acknowledgements.
