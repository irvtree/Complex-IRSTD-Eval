# Complex-IRSTD-Eval

Code and fixed data splits for the experiments in our complex-scene infrared
target detection study. The repository is organized by experiment type:

```text
Complex-IRSTD-Eval/
├── data/            dataset layouts, fixed splits, metadata, and preparation tools
├── single_frame/    12 single-frame IRSTD methods and the unified runner
└── dynamic_range/   8 high-dynamic-range preprocessing methods and detector tools
```

## 1. Data

[`data/`](data/) describes IRSTD_Combined_512 and the cleaned FLIR ADAS v2
dataset. It contains the fixed IRSTD split IDs and annotations, but not the
image archives. Download locations are listed in [`data/README.md`](data/README.md).

## 2. Single-frame comparison

[`single_frame/`](single_frame/) contains ALCNet, ISNet, DNANet, UIU-Net,
SCTransNet, MiM-ISTD, DRPCA-Net, BGM, SAM-SPL, DHiF, DURD, and MSHNet.

```bash
python single_frame/setup.py --models alcnet
python single_frame/create_envs.py --models alcnet
python single_frame/check_setup.py --models alcnet
python single_frame/run.py run \
  --experiment smoke_alcnet --models alcnet --seeds 42 --gpus 0 --smoke
```

See [`single_frame/README.md`](single_frame/README.md) for the full training and
evaluation workflow.

## 3. High-dynamic-range preprocessing

[`dynamic_range/`](dynamic_range/) contains Min-max, Gamma-0.5, P1-P99, CLAHE,
Guided-DDE, gradient-domain enhancement, DRCE-LOC, and Fieldscale.

```bash
python dynamic_range/setup.py --dry-run
python dynamic_range/tools/run_flir_8method_training_matrix.py \
  --gpus 0,1 --run-tag preview --dry-run
```

See [`dynamic_range/README.md`](dynamic_range/README.md) for data preparation,
training, and evaluation commands.

## Notes

- Dataset archives, pretrained weights, checkpoints, and runtime outputs are
  distributed or generated separately.
- Official model repositories are fetched at pinned revisions and remain
  subject to their own licenses.
- Run `python data/audit.py` before preparing a public release.
