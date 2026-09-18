#!/bin/bash
# Profile-robustness study: base head retrained with the static residual
# profile estimated on the first/second chronological half of training windows.
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6

run_one() { # gpu half seed
  CUDA_VISIBLE_DEVICES=$1 conda run -n dl python scripts/profile_robustness.py \
    --half "$2" --seed "$3" \
    --backbone-checkpoint "checkpoints/agcrn_shanghai_seed$3.pt" \
    --checkpoint "checkpoints/mars_flow_profile_$2_shanghai_seed$3.pt" \
    --metrics "outputs/metrics_profile_$2_shanghai_seed$3.json" \
    > "outputs/log_profile_$2_shanghai_seed$3.txt" 2>&1
  echo "done half=$2 seed=$3 rc=$?"
}

(for s in 1 2 3; do run_one 0 first "$s"; done) &
(for s in 4 5;   do run_one 1 first "$s"; done) &
(for s in 1 2 3; do run_one 2 second "$s"; done) &
(for s in 4 5;   do run_one 3 second "$s"; done) &
wait
echo "PROFILE_STUDY_DONE"
