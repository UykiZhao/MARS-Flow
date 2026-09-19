#!/usr/bin/env bash
# Revision experiment queue B (GPU 1): Hangzhou dumps, then the Shanghai
# component-ablation variants (5 variants x 5 seeds), then the STAEformer
# panel-global Shanghai backbones + heads.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"
GPU=1

echo "== Hangzhou test dumps =="
CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.dump_test_predictions \
  --config configs/agcrn_hangzhou.yaml \
  --seeds 1 2 3 \
  --checkpoint-pattern "checkpoints/mars_flow_agcrn_hangzhou_seed{seed}.pt" \
  --output-prefix agcrn_hangzhou --report-name dump_report_hangzhou.json \
  > outputs/log_dump_hangzhou.txt 2>&1
CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.dump_test_predictions \
  --config configs/agcrn_hangzhou.yaml \
  --seeds 4 5 \
  --checkpoint-pattern "checkpoints/mars_flow_base_hangzhou_seed{seed}.pt" \
  --output-prefix agcrn_hangzhou --report-name dump_report_hangzhou_s45.json \
  >> outputs/log_dump_hangzhou.txt 2>&1

echo "== Component ablation (Shanghai, 5 seeds x 5 variants) =="
for variant in no_context temporal_only static_only temporal_static loose_bound; do
  for seed in 1 2 3 4 5; do
    CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
      --config configs/agcrn_shanghai.yaml --seed "$seed" --variant "$variant" \
      --backbone-checkpoint "checkpoints/agcrn_shanghai_seed${seed}.pt" \
      --checkpoint "checkpoints/mars_flow_${variant}_shanghai_seed${seed}.pt" \
      --metrics "outputs/metrics_${variant}_shanghai_seed${seed}.json" \
      > "outputs/log_head_${variant}_shanghai_seed${seed}.txt" 2>&1
    if [ ! -s "outputs/metrics_${variant}_shanghai_seed${seed}.json" ]; then
      echo "FAILED: ${variant} seed ${seed}"; exit 1
    fi
    echo "done ${variant} seed ${seed}"
  done
done

echo "== STAEformer panel-global Shanghai backbones =="
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.train_staeformer_backbone \
    --config configs/staeformer_shanghai_panelglobal.yaml --seed "$seed" \
    --checkpoint "checkpoints/staeformer_pg_shanghai_seed${seed}.pt" \
    --metrics "outputs/staeformer_pg_shanghai_seed${seed}.metrics.json" \
    > "outputs/log_staeformer_pg_shanghai_seed${seed}.txt" 2>&1
  echo "done stae-pg backbone seed ${seed}"
done
for seed in 1 2 3; do
  CUDA_VISIBLE_DEVICES=$GPU $PY train.py \
    --config configs/staeformer_shanghai_panelglobal.yaml --seed "$seed" --variant base \
    --backbone-checkpoint "checkpoints/staeformer_pg_shanghai_seed${seed}.pt" \
    --checkpoint "checkpoints/mars_flow_staeformer_pg_shanghai_seed${seed}.pt" \
    --metrics "outputs/metrics_staeformer_pg_shanghai_seed${seed}.json" \
    > "outputs/log_head_staeformer_pg_shanghai_seed${seed}.txt" 2>&1
  echo "done stae-pg head seed ${seed}"
done
echo "QUEUE B COMPLETE"
