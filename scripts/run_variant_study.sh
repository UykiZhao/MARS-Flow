#!/usr/bin/env bash
# Head-variant study driver: matched frozen-AGCRN backbones, variant heads.
#   Shanghai seeds 1-5, Hangzhou seeds 1-3 per variant, queued across 4 GPUs.
#   Also trains Hangzhou AGCRN backbones seeds 4-5 + base heads (seed-count fix).
# Usage: bash scripts/run_variant_study.sh [variant ...]
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs checkpoints

export OMP_NUM_THREADS=6
export MKL_NUM_THREADS=6

PY="conda run -n dl --no-capture-output python"

run_head() { # gpu config tag variant seed
  CUDA_VISIBLE_DEVICES=$1 $PY train.py \
    --config "$2" --seed "$5" --variant "$4" \
    --backbone-checkpoint "checkpoints/agcrn_${3}_seed${5}.pt" \
    --checkpoint "checkpoints/mars_flow_${4}_${3}_seed${5}.pt" \
    --metrics "outputs/metrics_${4}_${3}_seed${5}.json" \
    > "outputs/log_head_${4}_${3}_seed${5}.txt" 2>&1
}
run_backbone() { # gpu config tag seed
  CUDA_VISIBLE_DEVICES=$1 $PY -m scripts.train_agcrn_backbone \
    --config "$2" --seed "$4" \
    --checkpoint "checkpoints/agcrn_${3}_seed${4}.pt" \
    --metrics "outputs/agcrn_${3}_seed${4}.metrics.json" \
    > "outputs/log_agcrn_${3}_seed${4}.txt" 2>&1
}

VARIANTS=("$@")
if [ ${#VARIANTS[@]} -eq 0 ]; then
  VARIANTS=(spatial station_bound horizon_bound gru_encoder spatial_station_bound)
fi

# Hangzhou backbone seeds 4-5 first (base-head seed-count fix), on GPUs 0-1.
( run_backbone 0 configs/agcrn_hangzhou.yaml hangzhou 4 && run_head 0 configs/agcrn_hangzhou.yaml hangzhou base 4 ) &
( run_backbone 1 configs/agcrn_hangzhou.yaml hangzhou 5 && run_head 1 configs/agcrn_hangzhou.yaml hangzhou base 5 ) &
wait

# Build the job list: variant x (system, seed).
JOBS=()
for v in "${VARIANTS[@]}"; do
  for s in 1 2 3 4 5; do JOBS+=("$v shanghai $s"); done
  for s in 1 2 3; do JOBS+=("$v hangzhou $s"); done
done

i=0
for job in "${JOBS[@]}"; do
  read -r v tag s <<< "$job"
  gpu=$(( i % 4 ))
  if [ "$tag" = "shanghai" ]; then cfg=configs/agcrn_shanghai.yaml; else cfg=configs/agcrn_hangzhou.yaml; fi
  run_head "$gpu" "$cfg" "$tag" "$v" "$s" &
  i=$(( i + 1 ))
  if (( i % 4 == 0 )); then wait; fi
done
wait
echo "variant study complete"
