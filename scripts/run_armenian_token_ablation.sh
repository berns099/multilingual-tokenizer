#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME="$PWD/data/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/work/matplotlib"
mkdir -p checkpoints/armenian_token_ablation results/armenian_token_ablation
exec > >(tee -a checkpoints/armenian_token_ablation/pipeline.log) 2>&1
python -c 'import torch; assert torch.backends.mps.is_available(), "Run from Mac Terminal to use Apple GPU"'
caffeinate -i -w $$ &
python -m tokpremium.train.token_ablation run
