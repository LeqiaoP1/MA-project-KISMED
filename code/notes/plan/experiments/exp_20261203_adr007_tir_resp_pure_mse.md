# EXP-20261203-01: Two-Stream TIR-ROI + RESP Stage-2 Pure-MSE Arm (`signal_weight = 1.0`, `scattered`, `bf16`, ADR-019)

- **Experiment ID**: `EXP-20261203-01`
- **Author**: LeqiaoP1
- **Status**: Draft
- **Associated ADR**: [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware masking, `scattered`), [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (composite objective comparator), [`ADR-016`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (`bf16` mixed precision), [`ADR-019`](../../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md) (single-fold 5-repeat validation protocol)
- **Target Thesis Section**: Chapter 4 (Experiments — Stage-2 two-stream `tir,resp` pure-MSE ablation under `ADR-019` repeated validation)

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Training the two-stream (`tir,resp`) anatomy-aware Stage-2 model with pure masked MSE (`alpha = 1.0`, `beta = 0.0`, `gamma = 0.0`, `align_weight = 0.0`), `signal_weight = 1.0`, `physio_placement = scattered`, and `amp_dtype = bf16` tests whether a 1.0× pure-MSE physiological weight avoids conditional-mean collapse (`Var(ŷ) ≥ 0.25`, `mse < mse_const`, `r_masked > 0`) across `R = 5` independent Fold-0 `train`/`val` splits (`ADR-019`), and quantifies the gap against a matched `ADR-008` composite-objective + InfoNCE baseline run under the identical `ADR-019` manifest and `bf16` precision.
- **Comparison Baseline**: Matched `ADR-008` two-stream arm (`stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` with `--amp_dtype bf16`) executed on the identical `ADR-019` Fold-0 `repeats_manifest.json`.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reading the offline TIR-ROI cache (`--roi_cache`, `ADR-011`) and 1000 Hz respiration session cache (`--resp_cache`, `ADR-003`).
- **Expected Delta**: Pre-registered validation metrics evaluated strictly on `V_0..V_4` (`ADR-019` I1/I5/I7) and aggregated with overlap-aware statistics (`run_aggregate_repeats.py`):
  - **Primary (`stage2_probe`)**: `r_masked` (higher is better) on `TIR-200` and `TIR-900`, alongside `var_hat`, `peak_err_bpm`, and `mse` vs. `mse_const`.
  - **Secondary (`stage2_val`)**: `components.mse_tir` (lower is better; never `criterion_value`).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required.*

- **Stage**: Stage 2 pre-training (Fold 0, `R = 5` repeats under `ADR-019`)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config**: [`code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`](../../../configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml)
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261203_adr007_pure_mse_smoke/`
  - HPC `ADR-019` root: `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/` (per-repeat checkpoints auto-routed to `fold0/arms/<arm_name>/repeat<r>/stage2/`; aggregate comparison under `fold0/report/repeats_comparison.json`)
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`)
- **Explicit Parameter Overrides (vs. `stage2_budget_tir_resp_2stream_anatomy.yaml`)**:

```yaml
amp_dtype: bf16                 # was: none (ADR-016 CUDA autocast bfloat16, GradScaler OFF)
signal_weight: 1.0              # was: 0.5
physio_placement: scattered     # pinned (matches base YAML)
grad_balance_freq: 50           # diagnostic logging only; zero effect on weights/gradients
```

- **Key Held-Fixed Parameters**:
  - Objective (pure MSE): `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 0.0`, `resp_loss_spectral_weight: 0.0`, `align_weight: 0.0`.
  - Masking & curriculum (`ADR-007`): `n_budget: 200`, `video_cap_ratio: 0.25`, `physio_cap_ratio: 0.40`, `video_min_tubes: 4`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10`, `virtual_sensing_warmup_epochs: 20`, `spatial_sampling: anatomy_aware`, `physio_span_tokens: 0`.
  - Optimization & schedule: `epochs: 150`, `batch_size: 16`, `blr: 1.5e-4`, `warmup_epochs: 10`, `eval_freq: 5`, `val_select: fixed_epoch`, `split_seed: 42`, `split_stratify: sex`.

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance (`ADR-019`)

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, paired with `--roi_cache` and `--resp_cache`).
- **Partition & Repeats**: Fold `0` only, `R = 5` independent sex-stratified `70 / 10` `train`/`val` draws ($s_{\text{val}}^{(r)} = 42 + 1000r$) from the non-test pool $P_0 = U \setminus B_0$, materialized once via `run_partition.py --emit_repeats` into `fold0/repeat<0..4>/partition.json` and `fold0/repeats_manifest.json`.
- **Outer Test Lock (`ADR-019` I1)**: The `20%` held-out test block $B_0$ (`--split test` and `--split corpus`) is strictly blocked throughout this study.
- **Report & Downstream Isolation (`ADR-019` I8)**: `repeats_manifest.json` carries `report_poolable: false`; `ADR-019` roots and checkpoints are refused by `run_evaluate_kfold.py` and all Stage-3 `--finetune` runners.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` (`ADR-011`) and `$WORK_SCRATCH/resp_cache` (`ADR-003`), with `min_signal_spread: 0.0` and `rail_touch_v: 0.0`.
- **Selection Rule**: `val_select: fixed_epoch` (`checkpoint-0149.pth`, `eval_freq: 5`).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]` (`fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `36` spatial tubes × `25` = `900` tokens).
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`clip_duration = 8.0 s`, `fs = 1000.0 Hz`, `sig_kernel = 32` → `250` tokens).
- **ROI Contract**: `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''` (12-point `nose_mouth`), `max_sway_px: 40`.
- **Time Alignment**: $\text{sig\_kernel}/fs = 32/1000 = 0.032\ \text{s}$; $\text{tubelet}_t \cdot \text{temporal\_stride}/fps = 2 \cdot 4/25 = 0.320\ \text{s}$ ($R = 10$).
- **Normalisation**: Dataset-side `physio_norm: zscore`; model-side `target_norm: none`.
- **Masking & Model**: Constant `[B, 200, 768]` encoder input; `102,528,032` parameters (`align_proj = None`).

---

## 5. Evaluation Contract & Numerical Gates

- **Per-Repeat Zero-Shot Probes (`run_eval_recon.py`, `ADR-019` I4/I5)**:
  - Run in FP32 on `V_r` (`--split val --repeat <r> --arm_name <arm> --repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics --interp_baseline`) using only the repeat-`r` checkpoint (`checkpoint-0149.pth`).
  - Conditions: `TIR-200` (`--kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden`, written as `recon_val.json` for `run_aggregate_repeats.py`), plus `TIR-900` (`--kept_tir 1.0 --resp_probe hidden --exempt_budget`), `TIR-900-rolled` (`--ablate_stream tir --ablate_mode roll`), and Mode-2 `scattered` `respmax` / `mid`.
- **Repeat Aggregation (`run_aggregate_repeats.py`, `ADR-019` I6)**:
  - Reports repeat-level mean $\bar{M}$, SD $s_M$, per-repeat vector $[M_0,\dots,M_4]$, paired gain $\bar{\Delta}$, win count $W/5$, Nadeau–Bengio $t_{\text{corr}}$, and unique-subject paired bootstrap 95% CI (2,000 resamples, `seed = 0`).

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| `G1` (Contract & Manifest) | Startup invariants, `bf16`, manifest digest | `0` NaN/Inf, `[B, 200, 768]`, `amp_dtype=bf16`, `[objective] OFF-ADR-008` with `lambda_resp=1.0`, `physio_placement=scattered`, `partition_digest == repeats_manifest.repeats[r].digest` | Local smoke + all 5 HPC repeats |
| `G2` (Training Health) | `mse_tir`, `grad_ratio_resp_to_tir` | Finite convergence across 150 epochs without divergence | All 5 repeats (`epochs 0..149`) |
| `G3` (`ADR-019` Aggregation) | `r_masked` (`stage2_probe`), `components.mse_tir` (`stage2_val`) | `subset_applied == False`, identical `scored_val_subjects` across arms, finite `repeats_comparison.json` | Fold-0 `V_0..V_4` (`R = 5`) |

---

## 6. Resource Envelope

- **Hardware**: Slurm `acc` / `acc_short`, `gpu:a100:4`, `ntasks=4`, `cpus-per-task=16` (`submit_repeats.sbatch` array `0-4`); probes on 1× A100 via Slurm (never on a login node).
- **Peak VRAM Cap**: `~5.1 GB` allocated / `~6.0 GB` reserved per A100 under `bf16` (`ADR-016`).
- **Batch Size / Workers**: `batch_size = 16` per GPU (`64` global); `num_workers = 8` on HPC (`0` in local smoke).
- **Abort Rule**: Any `NaN`/`Inf`, CUDA OOM, manifest/digest mismatch, `objective` block present in `masking.json`, or encoder input shape `!= [B, 200, 768]`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment:

```bash
# 7.1 Zero-data contract tests
pytest tests/test_two_stream_anatomy_masking.py tests/test_amp.py \
  tests/test_adr019_repeats.py tests/test_notes_adr_governance.py -q

# 7.2 ADR-019 --dev_smoke end-to-end plumbing (manifest -> train -> val probe -> aggregate)
EXP_SMOKE=/tmp/exp_20261203_adr007_pure_mse_smoke
python -u runners/run_partition.py --exp_root "$EXP_SMOKE" --fold 0 --emit_repeats \
  --data_set tir_roi --raw_root "$RAW_DATA_PATH" --dev_smoke

python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml \
  --exp_root "$EXP_SMOKE" --fold 0 --repeat 0 --arm_name pure_mse_sw1 --dev_smoke \
  --amp_dtype bf16 --signal_weight 1.0 --grad_balance_freq 2 \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 --eval_freq 3 \
  --num_workers 0 --max_entries 16 --batch_size 4

python -u runners/run_eval_recon.py \
  --checkpoint "$EXP_SMOKE/fold0/arms/pure_mse_sw1/repeat0/stage2/checkpoints/checkpoint-0000.pth" \
  --exp_root "$EXP_SMOKE" --fold 0 --repeat 0 --arm_name pure_mse_sw1 --dev_smoke \
  --split val --resp_probe hidden --kept_tir 1.0 --kept_resp 0.0 \
  --repeats 2 --batch_size 4 --max_clips 8 --seed 0 --pretext_metrics --interp_baseline \
  --out "$EXP_SMOKE/fold0/arms/pure_mse_sw1/repeat0/stage2/recon_val.json"
```

- **Success Condition**: Exit code `0`, `0` NaN/Inf, `[amp] amp_dtype=bf16`, `[objective] OFF-ADR-008` with `lambda_resp=1.0`, `physio_placement=scattered`, and `partition_digest` verified against `repeats_manifest.dev.json`.

---

## 8. HPC and Full Run

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`:

```bash
export EXP_ROOT="$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse"

# 8.1 Materialize ADR-019 5-repeat manifest once (CPU-only)
python runners/run_partition.py \
  --exp_root "$EXP_ROOT" --fold 0 --emit_repeats \
  --data_set tir_roi --raw_root "$RAW_DATA_PATH"

# 8.2 Launch all 5 repeats (array 0-4, 4x A100 each on acc_short 30-min queue)
ARM="pure_mse_sw1" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CFG="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
sbatch --partition=acc_short --time=00:30:00 --mem-per-cpu=2G --export=ALL \
  scripts/hpc/submit_repeats.sbatch --amp_dtype bf16 --signal_weight 1.0 --grad_balance_freq 50
```

*(If any repeat hits the 30-minute walltime before epoch 149, re-submit that array index with `--array=<r>` — `auto_resume_model()` resumes seamlessly from the latest checkpoint.)*

```bash
# 8.3 Run ADR-019 val probes across repeats 0-4 (1x A100 per repeat on acc_short)
ARM="pure_mse_sw1" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="mode1 remote_sensing remote_sensing_tir_rolled" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

ARM="pure_mse_sw1" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="respmax mid" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

# 8.4 Aggregate across repeats (CPU-only)
python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --baseline <baseline_arm> --arms <baseline_arm>,pure_mse_sw1
```

---

## 9. Decision, Rollback, and Reporting

- **Decision**: Compare `pure_mse_sw1` against the matched `ADR-008` `bf16` arm on `repeats_comparison.json` (`TIR-200` / `TIR-900` `r_masked`, `var_hat`, `peak_err_bpm`, and `components.mse_tir`).
- **Rollback**: None required — all overrides are CLI flags (`--amp_dtype bf16 --signal_weight 1.0`) on top of the shipped `stage2_budget_tir_resp_2stream_anatomy.yaml`.
- **Outcome Record**: Land measured results under `code/notes/eval/baselines/tir_resp/` rather than in this plan.
