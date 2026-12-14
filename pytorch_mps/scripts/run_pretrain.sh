#!/bin/bash
# Usage: scripts/run_pretrain.sh [extra args]   (run from pytorch_mps/; add --resume to continue)
cd "$(dirname "$0")/.."
source ../.venv/bin/activate
mkdir -p runs
caffeinate -i python -u -m simclr_torch.pretrain --config configs/cifar10_r18_bs512.yaml "$@" 2>&1 | tee -a runs/pretrain_e400.log
