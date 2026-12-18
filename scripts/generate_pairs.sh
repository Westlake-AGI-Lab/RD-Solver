#!/usr/bin/env bash
# CONFIG=configs/cifar10.yaml NFE=5 GPU_NUM=1 bash scripts/generate_pairs.sh
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

torchrun --standalone --nproc_per_node="${GPU_NUM:-1}" -m rd_solver.generate_pairs \
    --config "${CONFIG:-configs/cifar10.yaml}" \
    --nfe "${NFE:-5}" \
    --pairs "${PAIRS:-data/pairs}" \
    --batch "${BATCH:-64}" "$@"
