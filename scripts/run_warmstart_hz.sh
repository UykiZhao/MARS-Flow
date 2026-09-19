#!/usr/bin/env bash
# Hangzhou warm-start addendum: time the three base head runs (instrumented),
# then fine-tune the Hangzhou AGCRN backbones at those budgets.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"
GPU=1
mkdir -p outputs/timing

for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
    --config configs/agcrn_hangzhou.yaml --seed "$seed" --variant base \
    --backbone-checkpoint "checkpoints/agcrn_hangzhou_seed${seed}.pt" \
    --checkpoint "/tmp/hz_timing_head_seed${seed}.pt" \
    --metrics "outputs/timing/metrics_hangzhou_seed${seed}.json" \
    > "outputs/timing/log_hz_head_seed${seed}.txt" 2>&1
  echo "timed hz head seed ${seed}"
done

CUDA_VISIBLE_DEVICES=$GPU $PY scripts/warm_start_study.py \
  --config configs/agcrn_hangzhou.yaml --system hangzhou --seeds 1 2 3 \
  --budget-pattern "outputs/timing/metrics_hangzhou_seed{seed}.json" \
  --output outputs/warmstart_study_hangzhou.json \
  > outputs/log_warmstart_hz.txt 2>&1
echo "HANGZHOU WARMSTART COMPLETE"
