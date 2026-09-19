#!/usr/bin/env bash
# Revision experiment queue A (GPU 0): HPO grid (21 runs), warm-start
# control arm (3 seeds), a timed AGCRN Shanghai backbone re-run, then the
# MTGNN Shanghai backbones + heads.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"
DLPYTHON=/home/uyki/miniforge3/envs/dl/bin/python
GPU=0

echo "== HPO grid (21 validation runs) =="
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/hpo_study.py --python "$DLPYTHON" \
  > outputs/log_hpo_study.txt 2>&1
if [ ! -s outputs/hpo_study.json ]; then echo "FAILED: hpo"; exit 1; fi

echo "== Warm-start control arm =="
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/warm_start_study.py \
  --config configs/agcrn_shanghai.yaml --system shanghai --seeds 1 2 3 \
  > outputs/log_warmstart.txt 2>&1

echo "== Timed AGCRN Shanghai backbone re-run (efficiency profile) =="
CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.train_agcrn_backbone \
  --config configs/agcrn_shanghai.yaml --seed 1 \
  --checkpoint /tmp/agcrn_timing_seed1.pt \
  --metrics outputs/timing_agcrn_shanghai_seed1.json \
  > outputs/log_agcrn_timing.txt 2>&1

echo "== MTGNN Shanghai backbones =="
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.train_mtgnn_backbone \
    --config configs/mtgnn_shanghai.yaml --seed "$seed" \
    --checkpoint "checkpoints/mtgnn_shanghai_seed${seed}.pt" \
    --metrics "outputs/mtgnn_shanghai_seed${seed}.metrics.json" \
    > "outputs/log_mtgnn_shanghai_seed${seed}.txt" 2>&1
  if [ ! -s "outputs/mtgnn_shanghai_seed${seed}.metrics.json" ]; then
    echo "FAILED: mtgnn backbone seed ${seed}"; exit 1
  fi
  echo "done mtgnn backbone seed ${seed}"
done
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
    --config configs/mtgnn_shanghai.yaml --seed "$seed" --variant base \
    --backbone-checkpoint "checkpoints/mtgnn_shanghai_seed${seed}.pt" \
    --checkpoint "checkpoints/mars_flow_mtgnn_shanghai_seed${seed}.pt" \
    --metrics "outputs/metrics_mtgnn_shanghai_seed${seed}.json" \
    > "outputs/log_head_mtgnn_shanghai_seed${seed}.txt" 2>&1
  echo "done mtgnn head seed ${seed}"
done
echo "QUEUE A COMPLETE"
