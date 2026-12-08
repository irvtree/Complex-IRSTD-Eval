# High-dynamic-range preprocessing

This directory contains the preprocessing and detector code for eight infrared
image mapping methods:

1. Min-max
2. Gamma-0.5
3. P1-P99
4. CLAHE
5. Guided-DDE
6. Gradient-domain enhancement
7. DRCE-LOC
8. Fieldscale

Exact parameters are stored in [`configs/methods.json`](configs/methods.json).

## Setup

Fetch the pinned YOLOv8, DQ-DETR, RT-DETR, and Fieldscale sources and apply the
local experiment patches:

```bash
python dynamic_range/setup.py --dry-run
python dynamic_range/setup.py
```

Extract the cleaned FLIR ADAS v2 archive to `data/FLIR_ADAS` and validate the
installation:

```bash
python data/tools/prepare_flir.py --classes person bike car
python dynamic_range/check_setup.py
```

The detector scripts expect generic/source-task initialization under
`weights/`; obtain those files from the corresponding official projects.

The recorded environments were Python 3.10/PyTorch 2.4/CUDA 12.4 for YOLOv8,
Python 3.9/PyTorch 2.4/CUDA 12.4 for DQ-DETR, and Python 3.9/PyTorch 2.0.1/CUDA
11.7 for RT-DETR-R18.

## Generate a preprocessing domain

```bash
python dynamic_range/tools/prepare_flir_raw_variant.py \
  --method percentile_linear \
  --output-root data/FLIR_ADAS/derived/percentile_p01_p99

python dynamic_range/tools/prepare_flir_matched_variant.py \
  --method percentile_linear \
  --output-root data/FLIR_ADAS/matched/percentile_p01_p99
```

## Train the matched-domain matrix

Always preview the matrix first:

```bash
python dynamic_range/tools/run_flir_8method_training_matrix.py \
  --gpus 0,1,2,3 \
  --max-runs-per-gpu 1 \
  --run-tag reproduction \
  --dry-run
```

Remove `--dry-run` to launch it. Use `--detectors pconv` or
`--detectors rtdetr` to select one detector family.

The shared COCO and tiny-target evaluator is
[`tools/evaluate_coco_small.py`](tools/evaluate_coco_small.py). Full evaluation
rules are documented in [`protocol.md`](protocol.md).

Generated domains, checkpoints, logs, and exported result tables are local
runtime artifacts and are not stored in this repository.
