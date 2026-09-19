#!/usr/bin/env bash
# Post-ablation analyses (waits for the 5 loose_bound metrics files):
# paired intervals for the ablation variants, the OD-stress robustness
# study, and the loose-bound blackout study.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"

while [ "$(ls outputs/metrics_loose_bound_shanghai_seed*.json 2>/dev/null | wc -l)" -lt 5 ]; do
  sleep 60
done

echo "== paired analysis: ablation variants =="
CUDA_VISIBLE_DEVICES=1 $PY scripts/paired_analysis.py \
  --config configs/agcrn_shanghai.yaml --system shanghai --seeds 1 2 3 4 5 \
  --variants no_context temporal_only static_only temporal_static loose_bound \
  --base-prefix mars_flow_agcrn \
  --output outputs/paired_analysis_ablation_shanghai.json \
  > outputs/log_paired_ablation.txt 2>&1

echo "== robustness study =="
CUDA_VISIBLE_DEVICES=1 $PY scripts/robustness_study.py \
  --config configs/agcrn_shanghai.yaml --system shanghai --seeds 1 2 3 4 5 \
  > outputs/log_robustness.txt 2>&1

echo "== loose-bound outage study =="
CUDA_VISIBLE_DEVICES=1 $PY scripts/outage_study.py \
  --config configs/agcrn_shanghai.yaml \
  --checkpoints checkpoints/mars_flow_loose_bound_shanghai_seed1.pt \
               checkpoints/mars_flow_loose_bound_shanghai_seed2.pt \
               checkpoints/mars_flow_loose_bound_shanghai_seed3.pt \
               checkpoints/mars_flow_loose_bound_shanghai_seed4.pt \
               checkpoints/mars_flow_loose_bound_shanghai_seed5.pt \
  --output outputs/outage_study_loose.json \
  > outputs/log_outage_loose.txt 2>&1

echo "POST-ABLATION ANALYSES COMPLETE"
