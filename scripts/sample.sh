#!/usr/bin/env bash
# CKPT=outputs/00000-cifar10-nfe5/rd_solver.pt SEEDS=0-49999 GPU_NUM=1 bash scripts/sample.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

torchrun --standalone --nproc_per_node="${GPU_NUM:-1}" -m rd_solver.sample \
    --ckpt "$CKPT" \
    --outdir "${OUTDIR:-samples/$(basename "$(dirname "$CKPT")")}" \
    --seeds "${SEEDS:-0-63}" \
    --batch "${BATCH:-64}" "$@"
