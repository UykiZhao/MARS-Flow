#!/usr/bin/env bash
# STAEformer panel-global Shanghai, parallel: heads for seed 1 once its
# backbone exists, backbones for seeds 2 and 3 on two other GPUs, then their
# heads, then the family dump + interval analysis.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"

# wait for seed 1 backbone (from queue B)
while [ ! -s outputs/staeformer_pg_shanghai_seed1.metrics.json ]; do sleep 30; done

# seed 1 head on GPU 1
( CUDA_VISIBLE_DEVICES=1 $PY train.py --config configs/staeformer_shanghai_panelglobal.yaml \
    --seed 1 --variant base \
    --backbone-checkpoint checkpoints/staeformer_pg_shanghai_seed1.pt \
    --checkpoint checkpoints/mars_flow_staeformer_pg_shanghai_seed1.pt \
    --metrics outputs/metrics_staeformer_pg_shanghai_seed1.json \
    > outputs/log_head_staeformer_pg_shanghai_seed1.txt 2>&1 && echo "done stae-pg head 1" ) &

# seed 2 backbone+head on GPU 0; seed 3 on GPU 2
for pair in "2 0" "3 2"; do
  set -- $pair
  ( CUDA_VISIBLE_DEVICES=$2 $PY -m scripts.train_staeformer_backbone \
      --config configs/staeformer_shanghai_panelglobal.yaml --seed "$1" \
      --checkpoint "checkpoints/staeformer_pg_shanghai_seed${1}.pt" \
      --metrics "outputs/staeformer_pg_shanghai_seed${1}.metrics.json" \
      > "outputs/log_staeformer_pg_shanghai_seed${1}.txt" 2>&1 && \
    CUDA_VISIBLE_DEVICES=$2 $PY train.py --config configs/staeformer_shanghai_panelglobal.yaml \
      --seed "$1" --variant base \
      --backbone-checkpoint "checkpoints/staeformer_pg_shanghai_seed${1}.pt" \
      --checkpoint "checkpoints/mars_flow_staeformer_pg_shanghai_seed${1}.pt" \
      --metrics "outputs/metrics_staeformer_pg_shanghai_seed${1}.json" \
      > "outputs/log_head_staeformer_pg_shanghai_seed${1}.txt" 2>&1 && \
    echo "done stae-pg seed $1 (bb+head)" ) &
done
wait

CUDA_VISIBLE_DEVICES=0 $PY -m scripts.dump_test_predictions \
  --config configs/staeformer_shanghai_panelglobal.yaml --seeds 1 2 3 \
  --checkpoint-pattern "checkpoints/mars_flow_staeformer_pg_shanghai_seed{seed}.pt" \
  --output-prefix staeformer_pg_shanghai --report-name dump_report_staeformer_pg_shanghai.json \
  > outputs/log_dump_staeformer_pg.txt 2>&1
$PY scripts/primary_analysis.py --system staeformer_pg_shanghai \
  --dump-prefix staeformer_pg_shanghai --seeds 1 2 3 \
  --output outputs/transfer_analysis_staeformer_pg_shanghai.json \
  > outputs/log_ta_stae_pg.txt 2>&1
echo "STAE-PG COMPLETE"
