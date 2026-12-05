# EXP-20261205-03: Two-Stream TIR-ROI + RESP Stage-2 Pure-MSE + InfoNCE FP32 Arm (`signal_weight = 1.0`, `align_weight = 0.5`, `amp_dtype = none`, `scattered`, ADR-019)

- **Experiment ID**: `EXP-20261205-03`
- **Author**: LeqiaoP1
- **Status**: Draft
- **Associated ADR**: [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware masking, `scattered`), [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (§2.3 Mode-2 symmetric InfoNCE `align_weight = 0.5` isolated from `Pearson + Spectral` composite terms), [`ADR-016`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (pure FP32 execution `--amp_dtype none`), [`ADR-019`](../../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md) (single-fold 5-repeat validation protocol)
- **Target Thesis Section**: Chapter 4 (Experiments — completes the symmetric **all-FP32 `2 × 2` Stage-2 objective factorial** `(Pure MSE vs. Composite 1/2/1) × (align = 0.0 vs. 0.5)` at `signal_weight = 1.0`, `ADR-019`)

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Training the two-stream (`tir,resp`) anatomy-aware Stage-2 model in **pure FP32 (`amp_dtype = none`)** with **pure masked MSE** (`alpha = 1.0`, `beta = 0.0`, `gamma = 0.0`, `signal_weight = 1.0`) plus **Mode-2 symmetric InfoNCE** (`align_weight = 0.5`, `align_temperature = 0.07`, `align_proj_dim = 128`, `103,906,080` Stage-2 parameters) under `physio_placement = scattered` completes the **all-FP32 `2 × 2` factorial** at `signal_weight = 1.0` and tests two questions:
  1. **Does Phase-I flatline collapse recur in FP32?** In `bf16` ([`EXP-20261204-03`](exp_20261204_pure_mse_sw1_align05.md)), adding `align_weight = 0.5` directly to Pure MSE re-triggered the `ADR-008 §1.2.1` Phase-I flatline trap (`TIR-200 r = +0.2033`, `TIR-900 r = +0.2280`, `Var(ŷ) = 0.341`). Running in pure FP32 checks whether this `2 × 2` failure mode is strictly objective-driven rather than `bf16`-related.
  2. **Complete all-FP32 `2 × 2` interaction**: Isolates the pure FP32 InfoNCE effect on Pure MSE (`pure_mse_sw1_align05_fp32 − pure_mse_sw1_fp32`) and the pure FP32 `Pearson + Spectral` rescue with InfoNCE active (`adr008_sw1_align05_fp32 − pure_mse_sw1_align05_fp32`).
- **Comparison Baselines** *(on the identical `ADR-019` Fold-0 manifest & `sat9.95-0.5s` cache)*:
  - [`EXP-20261204-05`](exp_20261204_pure_mse_sw1_fp32_parity.md) (`pure_mse_sw1_fp32`, completed FP32 Pure-MSE anchor): `TIR-200` `r_masked = +0.2729 ± 0.1009`, `Var(ŷ) = 0.6226 ± 0.0258`, `MSE = 1.1761`, `peak_err_bpm = 6.26`; `TIR-900` `r_masked = +0.3757 ± 0.1505`, `Var(ŷ) = 0.6398 ± 0.1122`, `MSE = 1.0946`, `peak_err_bpm = 6.20`; `stage2_val` `mse_tir = 0.7243 ± 0.0162`.
  - [`EXP-20261204-03`](exp_20261204_pure_mse_sw1_align05.md) (`pure_mse_sw1_align05`, exact `bf16` twin): `TIR-200` `r_masked = +0.2033 ± 0.0654`, `Var(ŷ) = 0.513`, `MSE = 1.194`; `TIR-900` `r_masked = +0.2280 ± 0.102`, `Var(ŷ) = 0.341`, `MSE = 1.043`; `stage2_val` `mse_tir = 0.735`.
  - [`EXP-20261205-01`](exp_20261205_adr008_composite_sw1_noalign_fp32.md) (`adr008_sw1_noalign_fp32`) and [`EXP-20261205-02`](exp_20261205_adr008_composite_sw1_align05_fp32.md) (`adr008_sw1_align05_fp32`): the remaining two FP32 `2 × 2` cells.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reading the offline TIR-ROI cache (`--roi_cache`, `ADR-011`) and 1000 Hz `sat9.95-0.5s` respiration session cache (`--resp_cache`, `ADR-003`).
- **Expected Delta**: Pre-registered validation metrics evaluated strictly on `V_0..V_4` (`ADR-019` I1/I5/I7) and paired across all four FP32 `2 × 2` arms via `run_aggregate_repeats.py`:
  - **Primary (`stage2_probe`)**: `r_masked` (higher is better) on `TIR-200` and `TIR-900`, alongside `peak_err_bpm`, `var_hat`, and `mse` vs. `mse_const`.
  - **Secondary (`stage2_val`)**: `components.mse_tir` (lower is better; never `criterion_value`).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required.*

- **Stage**: Stage 2 pre-training (Fold 0, `R = 5` repeats under `ADR-019`)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config**: [`code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`](../../../configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml)
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261205_pure_mse_sw1_align05_fp32_smoke/`
  - HPC `ADR-019` root *(shared across all FP32 & `bf16` `2 × 2` arms)*: `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/` (per-repeat checkpoints auto-routed to `fold0/arms/pure_mse_sw1_align05_fp32/repeat<r>/stage2/`; aggregate comparisons under `fold0/report/`)
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`)
- **Explicit Parameter Overrides (vs. `stage2_budget_tir_resp_2stream_anatomy.yaml`)**:

```yaml
amp_dtype: none                 # explicit FP32 (autocast OFF, GradScaler OFF; ONLY precision change vs. EXP-20261204-03)
signal_weight: 1.0              # was: 0.5 (matches pure_mse_sw1_fp32 & the other three FP32 2x2 arms)
align_weight: 0.5               # was: 0.0 (enables Mode-2 symmetric InfoNCE & 768->768->128 projection MLPs)
grad_balance_freq: 50           # diagnostic logging only; zero effect on weights/gradients
```

- **Key Held-Fixed Parameters**:
  - Respiration waveform loss (pure MSE): `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 0.0`, `resp_loss_spectral_weight: 0.0`.
  - Cross-modal alignment (`ADR-008` §2.3 defaults in `run_pretrain.py`): `align_proj_dim: 128`, `align_temperature: 0.07`, `align_core_weight: 1.0`, `align_gather_ddp: true`.
  - Masking & curriculum (`ADR-007`, byte-identical to all comparator arms): `physio_placement: scattered`, `n_budget: 200`, `video_cap_ratio: 0.25`, `physio_cap_ratio: 0.40`, `video_min_tubes: 4`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10`, `virtual_sensing_warmup_epochs: 20`, `spatial_sampling: anatomy_aware`, `physio_span_tokens: 0`.
  - Optimization & schedule: `epochs: 150`, `batch_size: 16`, `blr: 1.5e-4`, `warmup_epochs: 10`, `eval_freq: 5`, `val_select: fixed_epoch`, `split_seed: 42`, `split_stratify: sex`.

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance (`ADR-019`)

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, paired with `--roi_cache` and `--resp_cache`).
- **Partition & Repeats**: Reuses the existing `ADR-019` Fold-0 manifest materialized under `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/fold0/repeats_manifest.json` (`R = 5` independent sex-stratified `70 / 10` `train`/`val` draws, `val_seed` `42, 1042, 2042, 3042, 4042`, `manifest_digest 85dc1ccd...`, `test_digest f1587bf2...`). Load-only; never re-splits.
- **Outer Test Lock (`ADR-019` I1)**: The `20%` held-out test block $B_0$ (`--split test` and `--split corpus`) is strictly blocked throughout this study.
- **Report & Downstream Isolation (`ADR-019` I8)**: `repeats_manifest.json` carries `report_poolable: false`; `ADR-019` roots and checkpoints are refused by `run_evaluate_kfold.py` and all Stage-3 `--finetune` runners.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` (`tirroi_..._v3_fa9f91bdd5`) and `$WORK_SCRATCH/resp_cache` (`respgrid_..._sat9.95-0.5s_..._3f1f08e91f`), with `min_signal_spread: 0.0` and `rail_touch_v: 0.0`.
- **Selection Rule**: `val_select: fixed_epoch` (`checkpoint-0149.pth`, `eval_freq: 5`).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]` (`fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `36` spatial tubes × `25` = `900` tokens).
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`clip_duration = 8.0 s`, `fs = 1000.0 Hz`, `sig_kernel = 32` → `250` tokens).
- **ROI Contract**: `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''` (12-point `nose_mouth`), `max_sway_px: 40`.
- **Time Alignment**: $\text{sig\_kernel}/fs = 32/1000 = 0.032\ \text{s}$; $\text{tubelet}_t \cdot \text{temporal\_stride}/fps = 2 \cdot 4/25 = 0.320\ \text{s}$ ($R = 10$).
- **Normalisation**: Dataset-side `physio_norm: zscore`; model-side `target_norm: none`.
- **Masking & Model**: Constant `[B, 200, 768]` encoder input; `103,906,080` Stage-2 parameters (`align_proj` active, `resp_loss = None`).

---

## 5. Evaluation Contract & Numerical Gates

- **Per-Repeat Zero-Shot Probes (`submit_repeat_probes.sbatch` / `run_eval_recon.py`, `ADR-019` I4/I5)**:
  - Run in FP32 on `V_r` (`--split val --repeat <r> --arm_name pure_mse_sw1_align05_fp32 --repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics --interp_baseline`) using each repeat's `checkpoint-0149.pth`.
  - Conditions: `mode1` (`TIR-200`, written as `recon_val.json`), `remote_sensing` (`TIR-900`), `remote_sensing_tir_rolled` (content control), and Mode-2 `scattered` `respmax` / `mid`.
- **Repeat Aggregation (`run_aggregate_repeats.py`, `ADR-019` I6)**:
  - Paired across the **4-arm all-FP32 `2 × 2` factorial** (`pure_mse_sw1_fp32`, `pure_mse_sw1_align05_fp32`, `adr008_sw1_noalign_fp32`, `adr008_sw1_align05_fp32`) and against the `bf16` twin `pure_mse_sw1_align05`.

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| `G1` (Contract & Precision) | Startup invariants, FP32, manifest digest | `0` NaN/Inf, `[B, 200, 768]`, `[amp] amp_dtype=none (FP32; autocast OFF, scaler OFF)`, `[objective] alpha=1 beta=0 gamma=0 lambda_resp=1 ... lambda_align=0.5` + `OFF-ADR-008` banner, `103,906,080` params, finite Mode-2 `loss_align > 0` & Mode-1 `loss_align == 0.0`, `partition_digest == repeats_manifest.repeats[r].digest` | All 5 HPC repeats |
| `G2` (Training Health) | `mse_tir`, `mse_resp`, `loss_align`, `grad_ratio_resp_to_tir`, VRAM | Finite convergence across 150 epochs; peak VRAM `~6.8 GB` alloc / `~9.5 GB` res | All 5 repeats (`epochs 0..149`) |
| `G3` (`ADR-019` All-FP32 `2 × 2`) | `r_masked`, `peak_err_bpm`, `var_hat`, `mse` (`stage2_probe`), `components.mse_tir` (`stage2_val`) | `subset_applied == False`, identical `scored_val_subjects` across all 4 FP32 arms, finite 4-arm comparison JSONs | Fold-0 `V_0..V_4` (`R = 5`, 55 unique subjects) |

---

## 6. Resource Envelope

- **Hardware**: Slurm `acc_short` in 4-link `--dependency=afterany` chains per repeat (`--array=<r>`, `--time=00:30:00`, `--save_ckpt_freq 5`, `nodes=1`, `gpu:a100:4`, `ntasks=4`, `ntasks-per-node=4`, `cpus-per-task=16`, `--mem-per-cpu=2G`), or `acc` (`--time=02:30:00`, array `0-4`); probes on 1× A100 via `submit_repeat_probes.sbatch` (`acc_short`, `30 min`). Never run on a login node (`AGENTS.md` §2).
- **Peak VRAM Cap**: `~6.8 GB` allocated / `~9.5 GB` reserved per A100 in FP32.
- **Batch Size / Workers**: `batch_size = 16` per GPU (`64` global across DDP ranks for `align_gather_ddp`); `num_workers = 8` per rank on HPC (`0` in local smoke).
- **Expected Runtime**: `~36–38 s/ep` in FP32 (~`1 h 25–35 min` per repeat, ~`3`–`4` `acc_short` 30-min links per repeat).
- **Abort Rule**: Any `NaN`/`Inf`, CUDA OOM, manifest/digest mismatch, non-FP32 `[amp]` banner, zero `loss_align` on Mode 2, or encoder input shape `!= [B, 200, 768]`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (zero-GPU tests safe on any host):

```bash
# 7.1 Zero-data contract & governance tests
pytest tests/test_two_stream_anatomy_masking.py tests/test_adr008_alignment.py \
  tests/test_amp.py tests/test_adr019_repeats.py tests/test_notes_adr_governance.py -q
```

- **Success Condition**: Exit code `0`, all contract and governance tests passing.

---

## 8. HPC and Full Run

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`:

```bash
export EXP_ROOT="$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse"

# 8.1 Verify existing ADR-019 manifest is present
test -f "$EXP_ROOT/fold0/repeats_manifest.json"

# 8.2 Launch all 5 repeats in FP32 via 4-link acc_short chains
for r in 0 1 2 3 4; do
  prev=""
  for link in 1 2 3 4; do
    dep_args=()
    [ -n "$prev" ] && dep_args=(--dependency="afterany:${prev}")
    prev=$(ARM="pure_mse_sw1_align05_fp32" \
      EXP_ROOT="$EXP_ROOT" \
      FOLD=0 \
      CFG="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
      ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
      RESP_CACHE="$WORK_SCRATCH/resp_cache" \
      sbatch --parsable --partition=acc_short --time=00:30:00 --mem-per-cpu=2G \
        --array="$r" "${dep_args[@]}" --export=ALL \
        scripts/hpc/submit_repeats.sbatch \
        --amp_dtype none --signal_weight 1.0 --align_weight 0.5 --grad_balance_freq 50 --save_ckpt_freq 5 \
      | tail -1 | cut -d';' -f1)
    echo "repeat=$r link=$link/4 -> job=$prev"
  done
done
```

*(Note: Once epoch 149 completes in link 3, link 4 exits immediately on `start_epoch >= args.epochs`. Alternatively, submit directly on `--partition=acc --time=02:30:00` with `--array=0-4`.)*

```bash
# 8.3 Run ADR-019 val probes across repeats 0-4 (1x A100 per repeat on acc_short)
ARM="pure_mse_sw1_align05_fp32" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="mode1 remote_sensing remote_sensing_tir_rolled" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

ARM="pure_mse_sw1_align05_fp32" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="respmax mid" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

# 8.4 Paired ADR-019 aggregation (complete all-FP32 2x2 factorial at sw=1.0, CPU-only)
python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --baseline pure_mse_sw1_fp32 --arms pure_mse_sw1_fp32,pure_mse_sw1_align05_fp32,adr008_sw1_noalign_fp32,adr008_sw1_align05_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_4arms_2x2_fp32_mode1.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --probe_name recon_val_remote_sensing.json \
  --baseline pure_mse_sw1_fp32 --arms pure_mse_sw1_fp32,pure_mse_sw1_align05_fp32,adr008_sw1_noalign_fp32,adr008_sw1_align05_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_4arms_2x2_fp32_remote.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_val --metric components.mse_tir \
  --baseline pure_mse_sw1_fp32 --arms pure_mse_sw1_fp32,pure_mse_sw1_align05_fp32,adr008_sw1_noalign_fp32,adr008_sw1_align05_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_mse_tir_4arms_2x2_fp32.json"
```

---

## 9. Decision, Rollback, and Reporting

- **Decision**: Evaluate the complete **all-FP32 `2 × 2` factorial** `(Pure MSE vs. Composite 1/2/1) × (align = 0.0 vs. 0.5)` at `signal_weight = 1.0` across `r_masked`, `var_hat`, `peak_err_bpm`, `mse`, rolled-TIR control, repeat-to-repeat SD, and `components.mse_tir` without mixed-precision variance.
- **Rollback**: None required — all overrides are CLI flags (`--amp_dtype none --signal_weight 1.0 --align_weight 0.5 --grad_balance_freq 50`) on top of `stage2_budget_tir_resp_2stream_anatomy.yaml`.
- **Outcome Record**: Land measured results under `code/notes/eval/baselines/tir_resp/` rather than in this plan.
