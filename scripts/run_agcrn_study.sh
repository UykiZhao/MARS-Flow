#!/usr/bin/env bash
# AGCRN study driver: matched backbone + MARS-Flow head runs.
#   Shanghai seeds 1-5, Hangzhou seeds 1-3, queued across 4 GPUs.
# Usage: bash scripts/run_agcrn_study.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs checkpoints

# Each trainer is mostly GPU-bound with small CPU steps; default OMP would
# spin one thread per core per process and thrash this shared machine.
export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6

PY="conda run -n dl --no-capture-output python"

run_backbone() { # gpu config tag seed
  CUDA_VISIBLE_DEVICES=$1 $PY -m scripts.train_agcrn_backbone \
    --config "$2" --seed "$4" \
    --checkpoint "checkpoints/agcrn_${3}_seed${4}.pt" \
    --metrics "outputs/agcrn_${3}_seed${4}.metrics.json" \
    > "outputs/log_agcrn_${3}_seed${4}.txt" 2>&1
}
run_head() { # gpu config tag seed
  CUDA_VISIBLE_DEVICES=$1 $PY train.py \
    --config "$2" --seed "$4" \
    --backbone-checkpoint "checkpoints/agcrn_${3}_seed${4}.pt" \
    --checkpoint "checkpoints/mars_flow_agcrn_${3}_seed${4}.pt" \
    --metrics "outputs/metrics_agcrn_${3}_seed${4}.json" \
    > "outputs/log_head_${3}_seed${4}.txt" 2>&1
}

( run_backbone 0 configs/agcrn_shanghai.yaml shanghai 1 && run_head 0 configs/agcrn_shanghai.yaml shanghai 1
  run_backbone 0 configs/agcrn_shanghai.yaml shanghai 5 && run_head 0 configs/agcrn_shanghai.yaml shanghai 5 ) &
( run_backbone 1 configs/agcrn_shanghai.yaml shanghai 2 && run_head 1 configs/agcrn_shanghai.yaml shanghai 2
  run_backbone 1 configs/agcrn_hangzhou.yaml hangzhou 1 && run_head 1 configs/agcrn_hangzhou.yaml hangzhou 1 ) &
( run_backbone 2 configs/agcrn_shanghai.yaml shanghai 3 && run_head 2 configs/agcrn_shanghai.yaml shanghai 3
  run_backbone 2 configs/agcrn_hangzhou.yaml hangzhou 2 && run_head 2 configs/agcrn_hangzhou.yaml hangzhou 2 ) &
( run_backbone 3 configs/agcrn_shanghai.yaml shanghai 4 && run_head 3 configs/agcrn_shanghai.yaml shanghai 4
  run_backbone 3 configs/agcrn_hangzhou.yaml hangzhou 3 && run_head 3 configs/agcrn_hangzhou.yaml hangzhou 3 ) &
wait
echo "AGCRN study complete"
