#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export HF_HOME="$PWD/data/hf_cache" HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export MPLCONFIGDIR="$PWD/work/matplotlib"
mkdir -p checkpoints/armenian_v3 results/armenian_v3
exec > >(tee -a checkpoints/armenian_v3/pipeline.log) 2>&1
caffeinate -i -w $$ &
python -m tokpremium.train.local_pipeline
