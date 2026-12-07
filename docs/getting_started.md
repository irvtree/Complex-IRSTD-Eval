# Getting started

This guide covers a minimal smoke test and the full reproduction workflow. Run
all commands from the repository root.

## 1. System requirements

- Linux
- Git
- Conda or Mamba
- NVIDIA GPU and a compatible driver
- sufficient local storage for the selected datasets, upstream repositories,
  generated preprocessing domains, and experiment outputs

The recorded experiments were run with the software versions in
[`environment.md`](environment.md). Each single-frame adapter includes its own
Conda environment file.

## 2. Choose a single-frame method

Display available method IDs, epochs, batch sizes, precision, and environment
names:

```bash
python tools/irstd_unified.py list
```

Fetch one official implementation and install its benchmark adapter:

```bash
python scripts/bootstrap_upstreams.py --track single-frame --models alcnet
```

Multiple methods can be selected with a comma-separated list. Use `all` to
prepare all 12 methods.

```bash
python scripts/bootstrap_upstreams.py \
  --track single-frame \
  --models alcnet,isnet,dnanet
```

The command below shows what would be fetched without modifying the checkout:

```bash
python scripts/bootstrap_upstreams.py \
  --track single-frame \
  --models alcnet,isnet,dnanet \
  --dry-run
```

## 3. Create environments

Create environments for the same method selection:

```bash
python scripts/create_envs.py --models alcnet,isnet,dnanet
```

Mamba is selected automatically when available; otherwise Conda is used. Add
`--dry-run` to inspect the environment creation commands.

If environments are stored outside the usual Conda locations, point the runner
to their parent directory:

```bash
export IRSTD_ENV_ROOT=/path/to/conda/envs
```

## 4. Prepare IRSTD_Combined_512

Extract the released archive as `datasets/IRSTD_Combined_512`. A complete
archive has the following core files:

```text
datasets/IRSTD_Combined_512/
├── images/train/          # 3,271 PNG images
├── images/val/            # 1,381 PNG images
├── masks/train/           # binary PNG masks
├── masks/val/
├── splits/train.txt
├── splits/val.txt
├── manifest.csv
├── validation_report.json
└── checksums.sha256
```

To place the dataset elsewhere, set:

```bash
export IRSTD_DATA_ROOT=/path/to/IRSTD_Combined_512
```

SAM-SPL additionally requires the official SAM2.1 Hiera-Tiny checkpoint. Its
filename, path, and SHA-256 are documented in [`weights.md`](weights.md).

## 5. Check the setup

The lightweight setup doctor reports missing source trees, environments,
datasets, weights, and GPU access:

```bash
python scripts/doctor.py --track single-frame --models alcnet
```

The runner's strict preflight also validates the benchmark metadata and free
disk space:

```bash
python tools/irstd_unified.py preflight --models alcnet
```

Add `--verify-data` when a full SHA-256 scan of every dataset file is required.

## 6. Smoke test and training

Run one training batch, save a checkpoint, restore it, and evaluate one batch:

```bash
python tools/irstd_unified.py run \
  --experiment smoke_alcnet \
  --models alcnet \
  --seeds 42 \
  --gpus 0 \
  --smoke
```

Run the recorded epoch schedule for one seed:

```bash
python tools/irstd_unified.py run \
  --experiment alcnet_seed42 \
  --models alcnet \
  --seeds 42 \
  --gpus 0
```

Outputs are written to
`logs/irstd_unified/<experiment>/<method>/seed_<seed>/`. An interrupted run can
only resume from its own directory:

```bash
python tools/irstd_unified.py run \
  --experiment alcnet_seed42 \
  --models alcnet \
  --seeds 42 \
  --gpus 0 \
  --resume
```

## 7. High-dynamic-range preprocessing

Fetch the detector and Fieldscale sources:

```bash
python scripts/bootstrap_upstreams.py --track dynamic-range
```

Extract the cleaned FLIR ADAS v2 archive under `datasets/FLIR_ADAS`, then check
the installation:

```text
datasets/FLIR_ADAS/
├── raw/
│   ├── images_thermal_train/{analyticsData,data}/
│   ├── images_thermal_val/{analyticsData,data}/
│   └── annotations/
├── processed/
├── derived/
└── matched/
```

```bash
python scripts/doctor.py --track dynamic-range
```

Generate one matched preprocessing domain for both training and evaluation:

```bash
python tools/prepare_flir_matched_variant.py \
  --method percentile_linear \
  --output-root datasets/FLIR_ADAS/matched/percentile_p01_p99
```

Train the recorded YOLOv8-PConv detector on that domain:

```bash
python tools/train_flir_yolov8_pconv.py \
  --run-id p01p99_seed42 \
  --gpu 0 \
  --data-config datasets/FLIR_ADAS/matched/percentile_p01_p99/flir_yolo.yaml
```

RT-DETR and frozen-detector evaluation commands are documented in
[`dynamic_range_protocol.md`](dynamic_range_protocol.md). Preprocessing
parameters are read from `configs/dynamic_range_methods.json`.

Preview the complete 8 × 2 matched-domain matrix without creating files:

```bash
python tools/run_flir_8method_training_matrix.py \
  --gpus 0,1,2,3 \
  --max-runs-per-gpu 1 \
  --run-tag reproduction \
  --dry-run
```

## 8. Troubleshooting

- Use `--dry-run` before a long experiment to inspect commands and output
  directories.
- Do not reuse a non-empty experiment directory for a fresh run.
- Use `scripts/doctor.py` after moving datasets or Conda environments.
- The repository does not download generic pretrained weights automatically.
- Check `run_manifest.json`, `console.log`, and the `FAILED` marker in a failed
  run directory before resuming.
