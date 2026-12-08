# Single-frame IRSTD comparison

This directory contains the unified training and evaluation code for 12
single-frame infrared small-target detection methods.

## Methods

| Method | Local code | Epochs | Batch size |
|---|---|---:|---:|
| ALCNet | [`methods/alcnet`](methods/alcnet) | 300 | 2 |
| ISNet | [`methods/isnet`](methods/isnet) | 3000 | 6 |
| DNANet | [`methods/dnanet`](methods/dnanet) | 1500 | 4 |
| UIU-Net | [`methods/uiunet`](methods/uiunet) | 500 | 3 |
| SCTransNet | [`methods/sctransnet`](methods/sctransnet) | 1000 | 4 |
| MiM-ISTD | [`methods/mim_istd`](methods/mim_istd) | 1000 | 16 |
| DRPCA-Net | [`methods/drpca_net`](methods/drpca_net) | 400 | 2 |
| BGM | [`methods/bgm`](methods/bgm) | 400 | 4 |
| SAM-SPL | [`methods/sam_spl`](methods/sam_spl) | 300 | 8 |
| DHiF | [`methods/dhif`](methods/dhif) | 500 | 16 |
| DURD | [`methods/durd`](methods/durd) | 300 | 8 |
| MSHNet | [`methods/mshnet`](methods/mshnet) | 400 | 4 |

The folders under `methods/` contain only the adapter, environment file, and
method-specific tests needed by this benchmark. `setup.py` downloads the pinned
official repository and installs the corresponding adapter into it.

## Setup

Prepare one method:

```bash
python single_frame/setup.py --models alcnet
python single_frame/create_envs.py --models alcnet
```

Use a comma-separated list or `all` to select more methods. Both commands
support `--dry-run`.

Extract IRSTD_Combined_512 to `data/IRSTD_Combined_512`, then check the setup:

```bash
python single_frame/check_setup.py --models alcnet
python single_frame/run.py preflight --models alcnet
```

SAM-SPL also requires the official SAM2.1 Hiera-Tiny checkpoint described in
[`weights.md`](weights.md).

## Training and evaluation

Smoke test:

```bash
python single_frame/run.py run \
  --experiment smoke_alcnet \
  --models alcnet \
  --seeds 42 \
  --gpus 0 \
  --smoke
```

Full three-seed comparison:

```bash
python single_frame/run.py run \
  --experiment unified_3seed \
  --models all \
  --seeds 42,1337,2727 \
  --gpus 0,1,2,3 \
  --jobs 4
```

Inspect or aggregate a run:

```bash
python single_frame/run.py status --experiment unified_3seed
python single_frame/run.py audit --experiment unified_3seed
python single_frame/run.py summarize --experiment unified_3seed
```

Runtime outputs are written under `logs/irstd_unified/` and are not part of the
repository.

## Configuration

- Human-readable method table: [`methods.md`](methods.md)
- Machine-readable settings: [`configs/methods.json`](configs/methods.json)
- Pinned official sources: [`configs/upstreams.json`](configs/upstreams.json)
- Evaluation protocol: [`protocol.md`](protocol.md)
- Tested environments: [`environment.md`](environment.md)

All trainable parameters are randomly initialized. SAM-SPL is the only
backbone-level exception: it loads a frozen generic SAM2.1 Hiera-Tiny trunk,
while all IRSTD-specific modules are newly initialized.
