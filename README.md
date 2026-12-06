# Complex-IRSTD-Eval

Reproducibility code for two experimental tracks in complex-scene infrared
target detection:

1. a fixed-split 512 x 512 single-frame segmentation benchmark; and
2. a high-dynamic-range infrared preprocessing study on FLIR ADAS.

Model checkpoints, logs, prediction masks, and dataset images are excluded from
Git. Dataset archives will be released separately through Baidu Netdisk. This
repository retains exact split IDs, manifests, annotations, validation reports,
preparation code, and checksums.

## Formal single-frame methods

Table 5 contains exactly 12 methods:

ALCNet, ISNet, DNANet, UIU-Net, SCTransNet, MiM-ISTD, DRPCA-Net, BGM,
SAM-SPL, DHiF, DURD, and MSHNet.

NS-FPN and standalone PConv are not part of the formal comparison. MSHNet is
installed from its official repository through the PConv/SD-loss runtime
adapter and is exposed as `mshnet` by the runner.

## Layout

```text
adapters/               unified runtimes for the 12 methods
configs/                experiment settings and pinned upstream revisions
dataset_metadata/       splits, manifests, annotations, and audits
docs/                   protocol and dataset documentation
overlays/               detector files installed over upstream checkouts
patches/                local changes to official detector implementations
results/                small paper-facing CSV/JSON records
scripts/                dependency bootstrap and repository audits
tests/                  protocol and preprocessing tests
tools/                  preparation, orchestration, and evaluation
```

Official implementations are fetched at the commits in
`configs/upstreams.json`. The bootstrap script then installs the local adapters
without vendoring upstream Git histories.

```bash
python scripts/bootstrap_upstreams.py --track single-frame
python scripts/bootstrap_upstreams.py --track dynamic-range
```

No weights are downloaded by the bootstrap script.

Before publishing or tagging a release, run:

```bash
python scripts/audit_release.py
pytest -q tests tools/test_resize_irstd_combined.py tools/test_irstd_unified.py
```

## Dataset placement

After downloading and extracting the separately distributed archives:

```text
datasets/IRSTD_Combined_512/
datasets/FLIR_ADAS/
```

The IRSTD benchmark contains 3,271 training images and 1,381 fixed evaluation
images at 512 x 512. This evaluation split is not an independent hidden test
set; results must not be described as validation-selected unbiased test
estimates.

## Single-frame runner

```bash
export IRSTD_ENV_ROOT=$HOME/anaconda3/envs
python tools/irstd_unified.py run \
  --experiment paper_seed42 --models all --seeds 42 \
  --gpus 0 --jobs 1 --dry-run
```

All trainable parameters start from random initialization. SAM-SPL alone loads
the official generic SAM2.1 Hiera-Tiny checkpoint into its frozen SAM trunk;
its IRSTD-specific modules remain randomly initialized. IRSTD-trained weights
are forbidden as initialization.

## Dynamic-range preprocessing

The FLIR track includes min-max, P1-P99, gamma (`gamma=0.5`), CLAHE,
guided-filter detail enhancement, gradient-domain enhancement, DRCE-LOC, and
Fieldscale. See `docs/dynamic_range_protocol.md` for the matched-domain training
and unified evaluation workflow.

## Data and weights

- Dataset images will be linked through Baidu Netdisk after archive checksums
  and redistribution permissions are finalized.
- Generic pretrained weights must be downloaded from official sources; expected
  filenames and hashes are documented, but binaries are not included.
- IRSTD-trained checkpoints are not distributed in this code repository.

## Licensing

Every fetched upstream project remains governed by its own license. The license
for this repository's original orchestration and adapter code will be selected
before the first public release. See `THIRD_PARTY.md` for the current upstream
license audit.
