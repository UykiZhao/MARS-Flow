# MARS-Flow CMC Round 1

Use the `cmc-round1` source tag with the run records in this directory.
Scores are in station-level passenger counts. A paired correction gain is
the error of the non-negative-clipped backbone minus the corrected error.
The decomposition reports raw backbone scores separately to show the
contribution of clipping.

## Inputs and configuration

- **Shanghai MetroFlow.** The [data descriptor](https://doi.org/10.1038/s41597-025-05416-8)
  describes the [original Figshare deposit](https://doi.org/10.6084/m9.figshare.28844942).
  The [MetroFlow repository](https://github.com/Ariza-Sun/MetroFlow) supplies
  supporting code and documentation. The station-flow inputs are
  staged as `data/raw/MetroFlow/metroData_InOutFlow.csv` and the study
  panel has 302 stations. The OD sensitivity runs use the original
  OD file. The [corrected deposit](https://doi.org/10.6084/m9.figshare.33436675)
  updates station identifiers in the OD records and is a distinct version.
- **Hangzhou station-count panel.** The station-level input aggregates
  `record_2019-01-01.csv` through `record_2019-01-25.csv` from
  `Hangzhou-mobility-data-set.zip` by station and ten-minute timestamp.
  `Metro_roadMap.csv` defines the 80-station network. Event status 1
  contributes an entry and status 0 contributes an exit. The prepared
  input uses 144 slots per calendar day and fields `date`, `timeslot`,
  `station`, `inFlow` and `outFlow`. Its local aggregate path is
  `data/raw/HZMetro/metroData_InOutFlow.csv`. The [published HZMetro
  benchmark](https://doi.org/10.1109/TITS.2020.3036057) documents a
  separate 15-minute preparation. Both correction pathways use
  zero OD-derived features in the reported Hangzhou experiments.
- `configs/agcrn_shanghai.yaml` and `configs/agcrn_hangzhou.yaml` identify
  the primary AGCRN setup. The source slot representation and expected data
  locations are given by the respective configuration and dataset. The
  chronological split is 70/10/20 by forecast origin with boundary purges.
  Shanghai uses 102 ten-minute operating slots per day with an overnight
  gap. Hangzhou uses 144 slots per day. Day-of-week for the corrected
  STAEformer adapter comes from the local calendar date and time-of-day
  from the slot within that operating day.
- The respective `configs/staeformer_shanghai.yaml` and
  `configs/staeformer_hangzhou.yaml` identify the corrected transfer
  runs. Evaluation and export restore the correction head's trained
  context variant from the checkpoint.

## Run records

| Analysis | Record | Implementation |
|---|---|---|
| AGCRN cross-fitted and in-sample head | `crossfit_vs_in_sample.json`, `crossfit_horizons.json` | `scripts/crossfit_profile.py` |
| Raw, clipped and corrected scoring | `existing_runs_metrics.json`, `decomposition.json`, `parity_report.json` | `scripts/round1_report.py`, `scripts/round1_parity.py` |
| Elapsed lead time and service-day strata | `leadtime_gap.json` | `scripts/round1_report.py` |
| Validation-only cap selection | `hpo_validation_only.json`, `hpo_validation_only_final_test.json` | `scripts/hpo_study.py`, `scripts/round1_batch2.py` |
| Corrected five-seed STAEformer transfer | `staeformer_primary_5seed.json` | `scripts/staeformer_primary.py` |
| Shared-graph MTGNN scoring | `mtgnn_shared_graph_mc.json` | `scripts/mtgnn_shared_graph_mc.py` |
| Learned and matched fixed caps | `fixed_tau15_vs_learned_bounds_*.json`, `stgcn_bound_control_shanghai.json` | `scripts/round1_batch2.py`, `scripts/stgcn_bound_control.py` |
| Independent Ridge, linear head and offline adapter | `controls_independent_tuning_*.json`, `matched_linear_head.json`, `delta_adapter_offline.json` | `scripts/controls_study.py`, `scripts/fair_correction_controls.py` |
| Dual-path OD and input-imputation studies | `no_od_vs_base_no_context.json`, `robustness_study_fixed.json`, `outage_study.json` | `scripts/robustness_study.py`, `scripts/outage_study.py` |
| Registered multiple-comparison results | `holm_round1.json` | `scripts/round1_holm.py` |

The AGCRN cross-fitted panel uses seeds 1--5 in Shanghai and 1--3 in
Hangzhou. The in-sample rows are paired on these same seeds. The corrected
STAEformer comparison uses five seeds in each city. The registered
transfer Holm family uses a separate three-seed panel identified as
`tab:transfer` in the manuscript. MTGNN's reported unit is a training
seed with metrics averaged over its 512 shared graph draws.

Run identifiers and checkpoint paths are relative to the repository.
The records contain derived metrics and configurations. Obtain source
data from the providers listed above and generate checkpoints with the
training scripts and recorded seeds.
