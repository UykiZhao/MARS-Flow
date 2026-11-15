# MARS-Flow

The [CMC Round 1 reproducibility materials](results/cmc-round1/README.md)
identify the matching source tag, configurations, data sources, and per-run metrics.

MARS-Flow is a lightweight post-deployment correction model for station-level
traffic-flow forecasting. It keeps a pretrained forecasting backbone frozen and
learns a bounded residual from recent flow history, temporal context,
training-period backbone reliability, and optional origin-destination context.

The repository contains source code, configuration, and the derived CMC Round 1
run records. Use the provider links for source data and the recorded configurations
and seeds to reproduce checkpoints.

## Repository structure

```text
.
├── configs/
│   └── mars_flow.yaml
├── mars_flow/
│   ├── backbone.py
│   ├── data.py
│   ├── features.py
│   ├── metrics.py
│   ├── model.py
│   ├── trainer.py
│   └── utils.py
├── scripts/
│   ├── evaluate.py
│   ├── prepare_data.py
│   ├── train_backbone.py
│   └── train_mars_flow.py
├── train.py
└── evaluate.py
```

## Requirements

- Python 3.10+
- PyTorch 2.1+

Install the dependencies:

```bash
python -m pip install -r requirements.txt
```

## Data preparation

Download the Shanghai MetroFlow data from the
[official repository](https://github.com/Ariza-Sun/MetroFlow) or its linked data
archive. The entry/exit flow CSV must contain:

```text
date,timeslot,station,inFlow,outFlow
```

Convert it to the array format used by the training code:

```bash
python -m scripts.prepare_data \
  --input /path/to/metroData_InOutFlow.csv \
  --output data/metroflow.npz
```

For origin-destination context, place `metroData_ODFlow.csv` at the path
specified by `data.od_path` in `configs/mars_flow.yaml`. Training remains valid
without that optional file; the corresponding features are then zero.

## Training

The repository includes a small GRU backbone so that the complete code path can
be run without copying third-party model repositories:

```bash
python -m scripts.train_backbone --config configs/mars_flow.yaml
python train.py --config configs/mars_flow.yaml
```

The public configuration uses the final MARS-Flow settings:

- 12 history steps and 3 forecast steps
- hidden dimension 128
- residual bound 7.5
- 3 residual-pretraining epochs and 20 main-training epochs
- learning rate 0.001 and weight decay 0.0001

The core model accepts any frozen PyTorch backbone whose output is either a
tensor or a mapping containing a `prediction` tensor with shape
`[batch, horizon, station, feature]`. The reference GRU can therefore be
replaced by AGCRN or another deployed forecaster without changing MARS-Flow.

## Evaluation

```bash
python evaluate.py --config configs/mars_flow.yaml
```

Evaluation reconstructs the frozen backbone and MARS-Flow from the saved
checkpoint, then reports station-flow metrics on the chronological test split.
The split logic purges overlapping forecast targets at train/validation/test
boundaries.

## AGCRN backbone study

The paper's primary backbone is AGCRN. To reproduce the strong-backbone
experiments, clone the official source (MIT license) into `third_party/` and
use the AGCRN configs:

```bash
mkdir -p third_party
git clone https://github.com/LeiBAI/AGCRN third_party/AGCRN

# one backbone + matched MARS-Flow head run per seed
python -m scripts.train_agcrn_backbone --config configs/agcrn_shanghai.yaml \
  --seed 1 --checkpoint checkpoints/agcrn_shanghai_seed1.pt
python train.py --config configs/agcrn_shanghai.yaml --seed 1 \
  --backbone-checkpoint checkpoints/agcrn_shanghai_seed1.pt \
  --checkpoint checkpoints/mars_flow_agcrn_shanghai_seed1.pt \
  --metrics outputs/metrics_agcrn_shanghai_seed1.json
```

`mars_flow/agcrn_backbone.py` wraps the official model behind the same
backbone contract as the reference GRU (native passenger counts in and out,
with training-set standardization inside the wrapper) and applies the official
`Run.py` parameter initialization, which the upstream source requires for
stable training. `configs/agcrn_hangzhou.yaml` provides the Hangzhou variant
with OD inputs disabled, and `scripts/run_agcrn_study.sh` /
`scripts/run_gru_seeds.sh` are the multi-seed drivers used for the paper's
backbone-strength analysis. `scripts/summarize_study.py` collects the
resulting metrics files into a comparison table.

## Head variants, STAEformer, and outage studies

Second-round experiments build on the same frozen-backbone contract:

- **Head variants** (`--variant`): `base` (default), `spatial` (top-8
  residual-correlation neighbour histories), `station_bound`,
  `horizon_bound`, `station_horizon_bound` (learned per-unit bounds inside a
  certified `2*tau` envelope), `gru_encoder`. Drivers:
  `scripts/run_variant_study.sh` (AGCRN tier) and
  `scripts/run_variant_followup.sh` (per-station-horizon tier plus the
  weak-GRU bound-saturation probe). `scripts/paired_analysis.py` reports
  paired gains with hierarchical moving-block bootstrap intervals.
- **STAEformer adapter**: clone the official source into `third_party/`
  (`git clone https://github.com/XDZhelheim/STAEformer third_party/STAEformer`;
  upstream ships no license file, so keep it out of version control), then
  `python -m scripts.train_staeformer_backbone --config configs/staeformer_shanghai.yaml --seed 1 ...`.
  The wrapper uses within-day time-of-day and day-of-week embeddings from the
  panel `time_keys` and requires window origins at forward time.
- **Outage repair**: `python -m scripts.outage_study --config configs/agcrn_shanghai.yaml --checkpoints checkpoints/mars_flow_agcrn_shanghai_seed{1..5}.pt --output outputs/outage_study.json`
  stages the top-30 station-history blackout with training-only input
  repairs (slot mean, day-of-week grouped mean, correlation kriging).

## Revision-study pipeline (numbers in the manuscript)

Every number in the manuscript is regenerated from these drivers; each writes
JSON artifacts under `outputs/` that `scripts/generate_paper_artifacts.py`
turns into the paper's macro and table sources.

- **Prediction dumps**: `python -m scripts.dump_test_predictions --config configs/agcrn_shanghai.yaml --seeds 1 2 3 4 5`
  (plus `--output-prefix`/`--backbone-only` options for other systems and the
  backbone-only runtime profile).
- **Primary statistics**: `scripts/primary_analysis.py` computes the paired
  reductions, hierarchical moving-block bootstrap intervals, synchronized
  block-index variants, Diebold-Mariano and Wilcoxon statistics, paired-seed
  t intervals, and block-length sensitivity from the dumps.
- **Controls**: `scripts/controls_study.py` (residual mean/median, causal
  EWMA, Ridge/LASSO, bounded and same-context Ridge).
- **Deterministic baselines**: `scripts/baselines_study.py` (historical
  average, seasonal naive, VAR, linear SVR).
- **Validation selection**: `scripts/hpo_study.py` replays the 21-run
  width/rate/bound grid.
- **Component ablation**: the `no_context`, `temporal_only`, `static_only`,
  `temporal_static`, and `loose_bound` variant presets of `train.py`
  (drivers: `scripts/run_revision_queue_b.sh`), analysed by
  `scripts/paired_analysis.py` (`--variants no_context ...`).
- **Warm-start control**: `scripts/warm_start_study.py` fine-tunes the
  deployed AGCRN at the head's wall-clock budget.
- **Transfer backbones**: `scripts/train_gwnet_backbone.py`,
  `train_mtgnn_backbone.py` (also on Shanghai), `train_staeformer_backbone.py`
  (`time_encoding: panel_global` reproduces the original adapter), and the
  the STGCN port below; `scripts/run_transfer_analysis.sh` dumps
  predictions and intervals per family.
- **Stress tests**: `scripts/robustness_study.py` (OD missingness,
  unavailability, noise at tau=7.5/50) and `scripts/od_invariance_check.py`
  (Hangzhou OD-invariance audit).
- **Bound statistics**: `scripts/bound_stats.py` reads the learned
  per-station bound vectors from the released checkpoints.
- **Figures**: `scripts/plot_revision_figures.py` regenerates the
  number-driven figures as PDF + EPS from the same JSON artifacts.

## Third-party sources (pinned commits)

| Directory | Upstream | Commit |
|---|---|---|
| `third_party/AGCRN` | LeiBAI/AGCRN | 7fbbf2a |
| `third_party/Graph-WaveNet` | nnzhan/Graph-WaveNet | 6b162e8 |
| `third_party/MTGNN` | nnzhan/MTGNN | f811746 |
| `third_party/STAEformer` | XDZhelheim/STAEformer | fc49d39 |
| `third_party/STGCN-PyTorch` | FelixOpolka/STGCN-PyTorch (PyTorch port of the IJCAI 2018 STGCN) | 846d511 |

