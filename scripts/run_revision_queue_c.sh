#!/usr/bin/env bash
# Revision experiment queue C (GPU 2): Graph WaveNet Shanghai backbones
# (3 seeds) + matched MARS-Flow heads.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"
GPU=2

echo "== Graph WaveNet Shanghai backbones =="
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.train_gwnet_backbone \
    --config configs/gwnet_shanghai.yaml --seed "$seed" \
    --checkpoint "checkpoints/gwnet_shanghai_seed${seed}.pt" \
    --metrics "outputs/gwnet_shanghai_seed${seed}.metrics.json" \
    > "outputs/log_gwnet_shanghai_seed${seed}.txt" 2>&1
  if [ ! -s "outputs/gwnet_shanghai_seed${seed}.metrics.json" ]; then
    echo "FAILED: gwnet backbone seed ${seed}"; exit 1
  fi
  echo "done gwnet backbone seed ${seed}"
done
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
    --config configs/gwnet_shanghai.yaml --seed "$seed" --variant base \
    --backbone-checkpoint "checkpoints/gwnet_shanghai_seed${seed}.pt" \
    --checkpoint "checkpoints/mars_flow_gwnet_shanghai_seed${seed}.pt" \
    --metrics "outputs/metrics_gwnet_shanghai_seed${seed}.json" \
    > "outputs/log_head_gwnet_shanghai_seed${seed}.txt" 2>&1
  echo "done gwnet head seed ${seed}"
done
echo "QUEUE C COMPLETE"
