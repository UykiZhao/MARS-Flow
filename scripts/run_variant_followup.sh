#!/usr/bin/env bash
# Follow-up variant runs: station_horizon_bound on AGCRN tiers, and the
# station-bound variant on the weak GRU tier (bound saturation probe).
# Usage: bash scripts/run_variant_followup.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs checkpoints

export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"

run_head() { # gpu config tag variant seed backbone_ckpt
  CUDA_VISIBLE_DEVICES=$1 $PY train.py \
    --config "$2" --seed "$5" --variant "$4" \
    --backbone-checkpoint "$6" \
    --checkpoint "checkpoints/mars_flow_${4}_${3}_seed${5}.pt" \
    --metrics "outputs/metrics_${4}_${3}_seed${5}.json" \
    > "outputs/log_head_${4}_${3}_seed${5}.txt" 2>&1
}

i=0
launch() { # tag variant seed backbone_cfg backbone_ckpt
  local gpu=$(( i % 4 ))
  run_head "$gpu" "$4" "$1" "$2" "$3" "$5" &
  i=$(( i + 1 ))
  if (( i % 4 == 0 )); then wait; fi
}

# station_horizon_bound on AGCRN (matched with base AGCRN runs)
for s in 1 2 3 4 5; do
  launch shanghai station_horizon_bound "$s" configs/agcrn_shanghai.yaml "checkpoints/agcrn_shanghai_seed${s}.pt"
done
for s in 1 2 3; do
  launch hangzhou station_horizon_bound "$s" configs/agcrn_hangzhou.yaml "checkpoints/agcrn_hangzhou_seed${s}.pt"
done

# station_bound on the weak GRU tier (matched with existing GRU-tier runs)
launch grush station_bound 2 configs/agcrn_shanghai.yaml "checkpoints/gru_shanghai_seed2.pt"
launch grush station_bound 3 configs/agcrn_shanghai.yaml "checkpoints/gru_shanghai_seed3.pt"
launch grush station_bound 4 configs/agcrn_shanghai.yaml "checkpoints/gru_shanghai_seed4.pt"
launch grush station_bound 5 configs/agcrn_shanghai.yaml "checkpoints/gru_shanghai_seed5.pt"
launch gruhz station_bound 2 configs/agcrn_hangzhou.yaml "checkpoints/gru_hangzhou_seed2.pt"
launch gruhz station_bound 3 configs/agcrn_hangzhou.yaml "checkpoints/gru_hangzhou_seed3.pt"
wait
echo "follow-up variant runs complete"
