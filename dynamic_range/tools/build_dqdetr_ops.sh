#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_ROOT="${IRSTD_ENV_ROOT:-$HOME/anaconda3/envs}/irstd_dqdetr"
OPS="$ROOT/models/dq_detr/models/dqdetr/ops"
PY_SITE="$ENV_ROOT/lib/python3.9/site-packages"

export FORCE_CUDA=1
export TORCH_CUDA_ARCH_LIST=8.0
export CUDA_HOME="$ENV_ROOT"
export PATH="$ENV_ROOT/bin:$PATH"
export CPATH="$ENV_ROOT/targets/x86_64-linux/include:$ENV_ROOT/targets/x86_64-linux/include/cccl:$PY_SITE/nvidia/cusparse/include:$PY_SITE/nvidia/cublas/include:$PY_SITE/nvidia/cudnn/include"

cd "$OPS"
conda run --no-capture-output -n irstd_dqdetr python setup.py build install
