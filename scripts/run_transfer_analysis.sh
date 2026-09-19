#!/usr/bin/env bash
# Dump transfer-family test predictions and compute paired intervals.
# Requires the transfer heads to be trained (queues A/B/C).
set -u
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
PY="conda run -n dl --no-capture-output python"
GPU=${1:-0}

run_family() { # family system config seeds
  fam=$1; sys=$2; cfg=$3; seeds=$4
  CUDA_VISIBLE_DEVICES=$GPU $PY -m scripts.dump_test_predictions \
    --config "$cfg" --seeds $seeds \
    --checkpoint-pattern "checkpoints/mars_flow_${fam}_${sys}_seed{seed}.pt" \
    --output-prefix "${fam}_${sys}" --report-name "dump_report_${fam}_${sys}.json" \
    > "outputs/log_dump_${fam}_${sys}.txt" 2>&1 || { echo "dump FAILED ${fam}_${sys}"; return 1; }
  $PY scripts/primary_analysis.py --system "${fam}_${sys}" \
    --dump-prefix "${fam}_${sys}" --seeds $seeds \
    --output "outputs/transfer_analysis_${fam}_${sys}.json" \
    > "outputs/log_transfer_analysis_${fam}_${sys}.txt" 2>&1
  echo "done ${fam}_${sys}"
}

run_family gwnet shanghai configs/gwnet_shanghai.yaml "1 2 3"
run_family mtgnn shanghai configs/mtgnn_shanghai.yaml "1 2 3"
run_family staeformer_pg shanghai configs/staeformer_shanghai_panelglobal.yaml "1 2 3"
run_family staeformer shanghai configs/staeformer_shanghai.yaml "1 2 3"
run_family staeformer hangzhou configs/staeformer_hangzhou.yaml "1 2 3"
echo "TRANSFER ANALYSIS COMPLETE"
