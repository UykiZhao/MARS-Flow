#!/usr/bin/env bash
# GRU reference-backbone seed sweep (weak-backbone evidence tier).
#   Shanghai seeds 2-5, Hangzhou seeds 2-3 (seed 1 runs already exist).
# Usage: bash scripts/run_gru_seeds.sh
set -u
cd "$(dirname "$0")/.."
mkdir -p outputs checkpoints

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

PY="conda run -n dl --no-capture-output python"

# train_backbone.py reads seed/checkpoint from config only, so run with
# per-seed temporary configs derived from the system configs.
run_seed() { # gpu sys seed
  local gpu=$1 sys=$2 seed=$3 tmpcfg
  tmpcfg="outputs/tmp_gru_${sys}_seed${seed}.yaml"
  if [ "$sys" = shanghai ]; then base=configs/mars_flow.yaml; else base=configs/hangzhou.yaml; fi
  sed -e "s/^seed: .*/seed: ${seed}/" \
      -e "s#checkpoint: checkpoints/.*station_gru.pt#checkpoint: checkpoints/gru_${sys}_seed${seed}.pt#" \
      -e "s#checkpoint: checkpoints/.*mars_flow.pt#checkpoint: checkpoints/mars_flow_gru_${sys}_seed${seed}.pt#" \
      -e "s#metrics: outputs/.*\.json#metrics: outputs/metrics_gru_${sys}_seed${seed}.json#" \
      "$base" > "$tmpcfg"
  CUDA_VISIBLE_DEVICES=$gpu $PY -m scripts.train_backbone --config "$tmpcfg" \
    > "outputs/log_gru_${sys}_seed${seed}.txt" 2>&1 \
  && CUDA_VISIBLE_DEVICES=$gpu $PY train.py --config "$tmpcfg" \
    > "outputs/log_head_gru_${sys}_seed${seed}.txt" 2>&1
  rm -f "$tmpcfg"
}

( run_seed 0 shanghai 2; run_seed 0 shanghai 5 ) &
( run_seed 1 shanghai 3 ) &
( run_seed 2 shanghai 4; run_seed 2 hangzhou 2 ) &
( run_seed 3 hangzhou 3 ) &
wait
echo "GRU seed sweep complete"
