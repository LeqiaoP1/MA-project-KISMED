# EXP-20261204-01: Two-Stream TIR-ROI + RESP Stage-2 Full ADR-008 Arm (`signal_weight = 1.0`, `align_weight = 0.5`, `scattered`, `bf16`, ADR-019)

- **Experiment ID**: `EXP-20261204-01`
- **Author**: LeqiaoP1
- **Status**: Draft
- **Associated ADR**: [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (composite respiration objective `MSE + 2·Pearson + 1·Spectral` with Mode-2 symmetric InfoNCE `align_weight = 0.5`), [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware masking, `scattered`), [`ADR-016`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (`bf16` mixed precision with FP32-guarded InfoNCE), [`ADR-019`](../../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md) (single-fold 5-repeat validation protocol)
- **Target Thesis Section**: Chapter 4 (Experiments — controlled Stage-2 ablation isolating the Mode-2 `InfoNCE` cross-modal alignment term `align_weight = 0.5` at matched `signal_weight = 1.0`, `bf16`, `ADR-019`)

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Training the two-stream (`tir,resp`) anatomy-aware Stage-2 model with the full canonical `ADR-008` composite loss (`alpha = 1.0`, `beta = 2.0`, `gamma = 1.0`, `align_weight = 0.5`, `align_temperature = 0.07`, `align_proj_dim = 128`, `103,906,080` Stage-2 parameters) at `signal_weight = 1.0`, `physio_placement = scattered`, and `amp_dtype = bf16` isolates the pure contribution of cross-modal InfoNCE (`adr008_sw1_align05 − adr008_sw1_noalign`) on the identical `ADR-019` Fold-0 validation splits (`V_0..V_4`) and tests whether InfoNCE restores `Var(ŷ)` and raises zero-shot `r_masked` above `pure_mse_sw1`.
- **Comparison Baselines** *(already completed on the identical `ADR-019` Fold-0 manifest)*:
  - [`EXP-20261203-02`](exp_20261203_adr008_composite_sw1_noalign.md) (`adr008_sw1_noalign`, direct 1-factor comparator with `align_weight = 0.0`): `TIR-200` `r_masked = +0.3183 ± 0.0422`, `Var(ŷ) = 0.4800 ± 0.0239`; `TIR-900` `r_masked = +0.4205 ± 0.0687`, `Var(ŷ) = 0.4675 ± 0.0732`; `stage2_val` `mse_tir = 0.7311 ± 0.0133`.
  - [`EXP-20261203-01`](exp_20261203_adr007_tir_resp_pure_mse.md) (`pure_mse_sw1`, pure-MSE anchor `1/0/0`, `align_weight = 0.0`): `TIR-200` `r_masked = +0.3366 ± 0.0905`, `Var(ŷ) = 0.6197 ± 0.0196`; `TIR-900` `r_masked = +0.4723 ± 0.1131`, `Var(ŷ) = 0.6660 ± 0.0641`; `stage2_val` `mse_tir = 0.7217 ± 0.0209`.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reading the offline TIR-ROI cache (`--roi_cache`, `ADR-011`) and 1000 Hz respiration session cache (`--resp_cache`, `ADR-003`).
- **Expected Delta**: Pre-registered validation metrics evaluated strictly on `V_0..V_4` (`ADR-019` I1/I5/I7) and paired against both `adr008_sw1_noalign` and `pure_mse_sw1` via `run_aggregate_repeats.py`:
  - **Primary (`stage2_probe`)**: `r_masked` (higher is better) on `TIR-200` and `TIR-900`, alongside `peak_err_bpm`, `var_yhat`, and `mse` vs. `mse_const`.
  - **Secondary (`stage2_val`)**: `components.mse_tir` (lower is better; never `criterion_value`).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required.*

- **Stage**: Stage 2 pre-training (Fold 0, `R = 5` repeats under `ADR-019`)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config**: [`code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`](../../../configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml)
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261204_adr008_sw1_align05_smoke/`
  - HPC `ADR-019` root *(shared with `EXP-20261203-01` & `EXP-20261203-02`)*: `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/` (per-repeat checkpoints auto-routed to `fold0/arms/adr008_sw1_align05/repeat<r>/stage2/`; aggregate comparison under `fold0/report/`)
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`)
- **Explicit Parameter Overrides (vs. `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`)**:

```yaml
amp_dtype: bf16                 # was: none (ADR-016 CUDA autocast bfloat16; symmetric_infonce FP32-guarded)
signal_weight: 1.0              # was: 5.0 (matches pure_mse_sw1 and adr008_sw1_noalign)
```

- **Key Held-Fixed Parameters**:
  - Cross-modal alignment (`ADR-008` §2.3, inherited verbatim from `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`): `align_weight: 0.5`, `align_proj_dim: 128`, `align_temperature: 0.07`, `align_core_weight: 1.0`, `align_gather_ddp: true`.
  - Composite respiration loss (`ADR-008` §2.2): `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 2.0`, `resp_loss_spectral_weight: 1.0`, `spectral_f_min: 0.10`, `spectral_f_max: 0.60`, `spectral_n_fft: 0`, `grad_balance_freq: 50`.
  - Masking & curriculum (`ADR-007`, byte-identical to `pure_mse_sw1` & `adr008_sw1_noalign`): `physio_placement: scattered`, `n_budget: 200`, `video_cap_ratio: 0.25`, `physio_cap_ratio: 0.40`, `video_min_tubes: 4`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10`, `virtual_sensing_warmup_epochs: 20`, `spatial_sampling: anatomy_aware`, `physio_span_tokens: 0`.
  - Optimization & schedule: `epochs: 150`, `batch_size: 16`, `blr: 1.5e-4`, `warmup_epochs: 10`, `eval_freq: 5`, `val_select: fixed_epoch`, `split_seed: 42`, `split_stratify: sex`.

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance (`ADR-019`)

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, paired with `--roi_cache` and `--resp_cache`).
- **Partition & Repeats**: Reuses the existing `ADR-019` Fold-0 manifest materialized under `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/fold0/repeats_manifest.json` (`R = 5` independent sex-stratified `70 / 10` `train`/`val` draws, `val_seed` `42, 1042, 2042, 3042, 4042`, `test_digest f1587bf2978c...`). Load-only; never re-splits.
- **Outer Test Lock (`ADR-019` I1)**: The `20%` held-out test block $B_0$ (`--split test` and `--split corpus`) is strictly blocked throughout this study.
- **Report & Downstream Isolation (`ADR-019` I8)**: `repeats_manifest.json` carries `report_poolable: false`; `ADR-019` roots and checkpoints are refused by `run_evaluate_kfold.py` and all Stage-3 `--finetune` runners. Stage-3 transfer (if promoted to a separate non-ADR-019 run) ignores auxiliary `align_proj` weights cleanly.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` (`ADR-011`) and `$WORK_SCRATCH/resp_cache` (`ADR-003`), with `min_signal_spread: 0.0` and `rail_touch_v: 0.0`.
- **Selection Rule**: `val_select: fixed_epoch` (`checkpoint-0149.pth`, `eval_freq: 5`).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]` (`fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `36` spatial tubes × `25` = `900` tokens).
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`clip_duration = 8.0 s`, `fs = 1000.0 Hz`, `sig_kernel = 32` → `250` tokens).
- **ROI Contract**: `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''` (12-point `nose_mouth`), `max_sway_px: 40`.
- **Time Alignment**: $\text{sig\_kernel}/fs = 32/1000 = 0.032\ \text{s}$; $\text{tubelet}_t \cdot \text{temporal\_stride}/fps = 2 \cdot 4/25 = 0.320\ \text{s}$ ($R = 10$).
- **Normalisation**: Dataset-side `physio_norm: zscore`; model-side `target_norm: none`.
- **Masking & Model**: Constant `[B, 200, 768]` encoder input; `103,906,080` Stage-2 parameters (`align_proj` active: `+1,378,048` params vs. `adr008_sw1_noalign` / `pure_mse_sw1`).

---

## 5. Evaluation Contract & Numerical Gates

- **Per-Repeat Zero-Shot Probes (`submit_repeat_probes.sbatch` / `run_eval_recon.py`, `ADR-019` I4/I5)**:
  - Run in FP32 on `V_r` (`--split val --repeat <r> --arm_name adr008_sw1_align05 --repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics --interp_baseline`) using each repeat's `checkpoint-0149.pth`.
  - Conditions: `mode1` (`TIR-200`, written as `recon_val.json`), `remote_sensing` (`TIR-900`), `remote_sensing_tir_rolled` (content control), and Mode-2 `scattered` `respmax` / `mid`.
- **Repeat Aggregation (`run_aggregate_repeats.py`, `ADR-019` I6)**:
  - Paired directly against both `adr008_sw1_noalign` (isolating InfoNCE) and `pure_mse_sw1` across all 5 repeats (`--mode stage2_probe --metric r_masked` and `--mode stage2_val --metric components.mse_tir`), reporting mean paired gain $\bar{\Delta}$, win count $W/5$, Nadeau–Bengio $t_{\text{corr}}$, and unique-subject bootstrap 95% CI.

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| `G1` (Contract & Manifest) | Startup invariants, `bf16`, manifest digest | `0` NaN/Inf, `[B, 200, 768]`, `amp_dtype=bf16`, `[objective] alpha=1 beta=2 gamma=1 lambda_resp=1 ... lambda_align=0.5` (NO `OFF-ADR-008` banner), finite Mode-2 `loss_align > 0` & Mode-1 `loss_align == 0.0`, `physio_placement=scattered`, `partition_digest == repeats_manifest.repeats[r].digest` | Local smoke + all 5 HPC repeats |
| `G2` (Training Health) | `mse_tir`, `resp_pearson`, `resp_spectral`, `loss_align`, `grad_ratio_resp_to_tir` | Finite convergence across 150 epochs (`loss_align` decreases cleanly from chance without `bf16` Inf/NaN or visual starvation) | All 5 repeats (`epochs 0..149`) |
| `G3` (`ADR-019` Paired Contrast) | `r_masked`, `peak_err_bpm`, `var_yhat`, `mse` (`stage2_probe`), `components.mse_tir` (`stage2_val`) | `subset_applied == False`, identical `scored_val_subjects` vs. `pure_mse_sw1` & `adr008_sw1_noalign`, finite comparison JSONs | Fold-0 `V_0..V_4` (`R = 5`) |

---

## 6. Resource Envelope

- **Hardware**: Slurm `acc_short`, `nodes=1`, `gpu:a100:4`, `ntasks=4`, `ntasks-per-node=4`, `cpus-per-task=16` (`submit_repeats.sbatch` array `0-4`); probes on 1× A100 via `submit_repeat_probes.sbatch` (never on a login node).
- **Peak VRAM Cap**: `~5.1 GB` allocated / `~6.0 GB` reserved per A100 under `bf16` (`ADR-016`, negligible overhead from `1.38M` `align_proj` parameters).
- **Batch Size / Workers**: `batch_size = 16` per GPU (`64` global across DDP ranks for `align_gather_ddp`); `num_workers = 8` on HPC (`0` in local smoke).
- **Abort Rule**: Any `NaN`/`Inf`, CUDA OOM, manifest/digest mismatch, zero `loss_align` on Mode 2, `OFF-ADR-008` banner, or encoder input shape `!= [B, 200, 768]`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (zero-GPU tests on any host; `--dev_smoke` GPU run only on a compute/workstation GPU, never a `log*` host):

```bash
# 7.1 Zero-data contract tests
pytest tests/test_two_stream_anatomy_masking.py tests/test_adr008_alignment.py \
  tests/test_amp.py tests/test_adr019_repeats.py tests/test_notes_adr_governance.py -q

# 7.2 ADR-019 --dev_smoke plumbing (manifest -> train -> val probe)
EXP_SMOKE=/tmp/exp_20261204_adr008_sw1_align05_smoke
python -u runners/run_partition.py --exp_root "$EXP_SMOKE" --fold 0 --emit_repeats \
  --data_set tir_roi --raw_root "$RAW_DATA_PATH" --dev_smoke

python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml \
  --exp_root "$EXP_SMOKE" --fold 0 --repeat 0 --arm_name adr008_sw1_align05 --dev_smoke \
  --amp_dtype bf16 --signal_weight 1.0 --align_weight 0.5 --grad_balance_freq 2 \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 --eval_freq 3 \
  --num_workers 0 --max_entries 16 --batch_size 4

python -u runners/run_eval_recon.py \
  --checkpoint "$EXP_SMOKE/fold0/arms/adr008_sw1_align05/repeat0/stage2/checkpoints/checkpoint-0000.pth" \
  --exp_root "$EXP_SMOKE" --fold 0 --repeat 0 --arm_name adr008_sw1_align05 --dev_smoke \
  --split val --resp_probe hidden --kept_tir 1.0 --kept_resp 0.0 \
  --repeats 2 --batch_size 4 --max_clips 8 --seed 0 --pretext_metrics --interp_baseline \
  --out "$EXP_SMOKE/fold0/arms/adr008_sw1_align05/repeat0/stage2/recon_val.json"
```

- **Success Condition**: Exit code `0`, `0` NaN/Inf, `[amp] amp_dtype=bf16`, `[objective] alpha=1 beta=2 gamma=1 lambda_resp=1 ... lambda_align=0.5`, `physio_placement=scattered`, `103,906,080` params, and `partition_digest` verified against `repeats_manifest.dev.json`.

---

## 8. HPC and Full Run

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`:

```bash
export EXP_ROOT="$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse"

# 8.1 Verify existing ADR-019 manifest is present (materialized in EXP-20261203-01)
test -f "$EXP_ROOT/fold0/repeats_manifest.json" || \
  python runners/run_partition.py --exp_root "$EXP_ROOT" --fold 0 --emit_repeats \
    --data_set tir_roi --raw_root "$RAW_DATA_PATH"

# 8.2 Launch all 5 repeats (array 0-4, 1 node x 4x A100 each on acc_short 30-min queue)
ARM="adr008_sw1_align05" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CFG="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
sbatch --partition=acc_short --time=00:30:00 --mem-per-cpu=2G --export=ALL \
  scripts/hpc/submit_repeats.sbatch --amp_dtype bf16 --signal_weight 1.0 --align_weight 0.5
```

*(If any repeat hits the 30-minute walltime before epoch 149, re-submit that array index with `--array=<r>` — `auto_resume_model()` resumes seamlessly from the latest checkpoint.)*

```bash
# 8.3 Run ADR-019 val probes across repeats 0-4 (1x A100 per repeat on acc_short)
ARM="adr008_sw1_align05" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="mode1 remote_sensing remote_sensing_tir_rolled" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

ARM="adr008_sw1_align05" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="respmax mid" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

# 8.4 Paired ADR-019 aggregation vs. adr008_sw1_noalign (InfoNCE isolation) and pure_mse_sw1 (CPU-only)
python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --baseline adr008_sw1_noalign --arms adr008_sw1_noalign,adr008_sw1_align05 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_infonce_align05.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --baseline pure_mse_sw1 --arms pure_mse_sw1,adr008_sw1_noalign,adr008_sw1_align05 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_3arms_align05.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_val --metric components.mse_tir \
  --baseline pure_mse_sw1 --arms pure_mse_sw1,adr008_sw1_noalign,adr008_sw1_align05 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_mse_tir_3arms_align05.json"
```

---

## 9. Decision, Rollback, and Reporting

- **Decision**: Compare `adr008_sw1_align05` against `adr008_sw1_noalign` (pure InfoNCE delta) and `pure_mse_sw1` (overall gain/variance recovery) across `r_masked`, `peak_err_bpm`, `var_yhat`, `mse`, and `components.mse_tir`. Based on the measured result, decide whether to test `align_weight = 1.0` (`adr008_sw1_align1`) next.
- **Rollback**: None required — only `--amp_dtype bf16 --signal_weight 1.0 --align_weight 0.5` on top of `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`.
- **Outcome Record**: Land measured results under `code/notes/eval/baselines/tir_resp/` rather than in this plan.
