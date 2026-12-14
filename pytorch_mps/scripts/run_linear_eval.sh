#!/bin/bash
# Usage: scripts/run_linear_eval.sh runs/<run>/encoder.pt
cd "$(dirname "$0")/.."
source ../.venv/bin/activate
caffeinate -i python -u -m simclr_torch.linear_eval --ckpt "$1" --seeds 0 1 2 --epochs 100 2>&1 | tee -a runs/linear_eval.log
