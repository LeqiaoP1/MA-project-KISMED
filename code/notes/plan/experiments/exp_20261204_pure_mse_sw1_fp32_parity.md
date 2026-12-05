# EXP-20261204-05: Two-Stream TIR-ROI + RESP Stage-2 Pure-MSE FP32 Parity Check (`signal_weight = 1.0`, `amp_dtype = none`, `scattered`, ADR-019)

- **Experiment ID**: `EXP-20261204-05`
- **Author**: LeqiaoP1
- **Status**: Draft
- **Associated ADR**: [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware masking, `scattered`), [`ADR-016`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (FP32 vs. `bf16` numerical parity check specifically on the Pure-MSE objective), [`ADR-019`](../../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md) (single-fold 5-repeat validation protocol)
- **Target Thesis Section**: Chapter 4 (Experiments — exact 1-factor `FP32 vs. bf16` precision parity control on `pure_mse_sw1` across all 5 `ADR-019` repeats, ruling out mixed precision as the cause of `pure_mse_sw1`'s strong non-collapsed sensing or its `R0–R2` vs. `R3–R4` repeat bimodality)

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Training the two-stream (`tir,resp`) anatomy-aware Stage-2 Pure-MSE arm (`alpha = 1.0`, `beta = 0.0`, `gamma = 0.0`, `signal_weight = 1.0`, `align_weight = 0.0`, `physio_placement = scattered`) in **pure FP32 (`amp_dtype = none`)** across the exact same `R = 5` `ADR-019` Fold-0 repeats (`V_0..V_4`) and `sat9.95-0.5s` cache as [`EXP-20261203-01`](exp_20261203_adr007_tir_resp_pure_mse.md) (`pure_mse_sw1`, `bf16`) isolates **`amp_dtype` (`none` vs. `bf16`) as the sole changed factor** and tests two falsifiable questions:
  1. **Precision neutrality on Pure MSE**: Does FP32 reproduce `pure_mse_sw1` (`bf16`)'s non-collapsed zero-shot correlation (`TIR-200 r ≈ +0.34`, `TIR-900 r ≈ +0.47`), high variance retention (`Var(ŷ) ≈ 0.62–0.67`), and healthy thermal reconstruction (`stage2_val mse_tir ≈ 0.722`) within Monte-Carlo / repeat noise (`|Δ r_masked| <= 0.025` or 55-subject 95% CI spanning `0`)?
  2. **Origin of `R0–R2` vs. `R3–R4` bimodality**: Does the `R0–R2` high-coupling basin vs. `R3–R4` weak-coupling basin seen in `pure_mse_sw1` (`SD ±0.090 / ±0.113`) persist in FP32 (confirming it is an intrinsic property of Pure MSE + split composition) or disappear in FP32 (indicating `bf16` rounding sensitivity)?
- **Comparison Baseline** *(exact 1-factor `bf16` twin already completed on the identical `ADR-019` Fold-0 manifest)*:
  - [`EXP-20261203-01`](exp_20261203_adr007_tir_resp_pure_mse.md) (`pure_mse_sw1`, `amp_dtype = bf16`):
    - `TIR-200`: `r_masked = +0.3366 ± 0.0905` (`R0..R4 = [+0.417, +0.373, +0.414, +0.244, +0.234]`), `Var(ŷ) = 0.6197 ± 0.0196`, `peak_err_bpm = 5.05 ± 0.53`, `MSE = 1.0572 ± 0.1190`.
    - `TIR-900`: `r_masked = +0.4723 ± 0.1131` (`R0..R4 = [+0.575, +0.512, +0.570, +0.368, +0.336]`), `Var(ŷ) = 0.6660 ± 0.0641`, `peak_err_bpm = 3.39 ± 1.43`, `MSE = 0.8966 ± 0.1599`.
    - `TIR-900-rolled`: `r_masked = +0.0738 ± 0.0473`.
    - `stage2_val`: `components.mse_tir = 0.7217 ± 0.0209`, `components.mse_resp = 0.4471 ± 0.0556`.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reading the offline TIR-ROI cache (`--roi_cache`, `ADR-011`) and 1000 Hz `sat9.95-0.5s` respiration session cache (`--resp_cache`, `ADR-003`).
- **Expected Delta**: Pre-registered validation parity check evaluated strictly on `V_0..V_4` (`ADR-019` I1/I5/I7) and paired against `pure_mse_sw1` via `run_aggregate_repeats.py`:
  - **Primary (`stage2_probe`)**: `r_masked`, `var_hat`, `peak_err_bpm`, and `mse` on `TIR-200`, `TIR-900`, and `TIR-900-rolled`.
  - **Secondary (`stage2_val`)**: `components.mse_tir` and `components.mse_resp`.

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required.*

- **Stage**: Stage 2 pre-training (Fold 0, `R = 5` repeats under `ADR-019`)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config**: [`code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`](../../../configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml)
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261204_pure_mse_sw1_fp32_smoke/`
  - HPC `ADR-019` root *(shared with `EXP-20261203-01..02` and `EXP-20261204-01..03`)*: `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/` (per-repeat checkpoints auto-routed to `fold0/arms/pure_mse_sw1_fp32/repeat<r>/stage2/`; paired comparison under `fold0/report/`)
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`)
- **Explicit Parameter Overrides (vs. `stage2_budget_tir_resp_2stream_anatomy.yaml`)**:

```yaml
amp_dtype: none                 # explicit FP32 (ONLY change vs. EXP-20261203-01 pure_mse_sw1's bf16)
signal_weight: 1.0              # was: 0.5 (matches pure_mse_sw1)
physio_placement: scattered     # pinned (matches base YAML & pure_mse_sw1)
grad_balance_freq: 50           # diagnostic logging only; zero effect on weights/gradients
```

- **Key Held-Fixed Parameters (byte-identical to `pure_mse_sw1`)**:
  - Objective (pure MSE): `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 0.0`, `resp_loss_spectral_weight: 0.0`, `align_weight: 0.0`.
  - Masking & curriculum (`ADR-007`): `n_budget: 200`, `video_cap_ratio: 0.25`, `physio_cap_ratio: 0.40`, `video_min_tubes: 4`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10`, `virtual_sensing_warmup_epochs: 20`, `spatial_sampling: anatomy_aware`, `physio_span_tokens: 0`.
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
- **Masking & Model**: Constant `[B, 200, 768]` encoder input; `102,528,032` parameters (`align_proj = None`, `resp_loss = None`, identical to `pure_mse_sw1`).

---

## 5. Evaluation Contract & Numerical Gates

- **Per-Repeat Zero-Shot Probes (`submit_repeat_probes.sbatch` / `run_eval_recon.py`, `ADR-019` I4/I5)**:
  - Run in FP32 on `V_r` (`--split val --repeat <r> --arm_name pure_mse_sw1_fp32 --repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics --interp_baseline`) using each repeat's `checkpoint-0149.pth`.
  - Conditions: `mode1` (`TIR-200`, written as `recon_val.json`), `remote_sensing` (`TIR-900`), `remote_sensing_tir_rolled` (content control), and Mode-2 `scattered` `respmax` / `mid`.
- **Repeat Aggregation (`run_aggregate_repeats.py`, `ADR-019` I6)**:
  - Paired directly against `pure_mse_sw1` (`bf16`) across all 5 repeats on `r_masked`, `var_hat`, `peak_err_bpm`, `mse`, `components.mse_tir`, and `components.mse_resp`.

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| `G1` (Contract & Precision) | Startup invariants, FP32, manifest digest | `0` NaN/Inf, `[B, 200, 768]`, `[amp] amp_dtype=none (FP32; autocast OFF, scaler OFF)`, `[objective] alpha=1 beta=0 gamma=0 lambda_resp=1 ... lambda_align=0`, `102,528,032` params, `partition_digest == repeats_manifest.repeats[r].digest` | All 5 HPC repeats |
| `G2` (Training Health & Speed) | `mse_tir`, `mse_resp`, `grad_ratio_resp_to_tir`, VRAM | Finite convergence across 150 epochs; peak VRAM `~6.8 GB` alloc / `~9.2 GB` res; steady-state `~32 s/ep` (Fix A FP32) | All 5 repeats (`epochs 0..149`) |
| `G3` (`bf16 vs. FP32` Parity) | Paired `Δ(pure_mse_sw1_fp32 − pure_mse_sw1)` on `TIR-200` / `TIR-900` `r_masked`, `var_hat`, `mse`, `components.mse_tir` | **Precision-neutral (`bf16` exonerated)** if 55-subject 95% bootstrap CI on `r_masked` straddles `0` (or `|Δ r_masked| <= 0.025`) and FP32 avoids collapse (`Var(ŷ) >= 0.45`); **precision artifact detected** if FP32 collapses (`Var(ŷ) < 0.25`) or diverges from `bf16` with CI strictly excluding `0` by `> 0.03` | Fold-0 `V_0..V_4` (`R = 5`, 55 unique subjects) |

---

## 6. Resource Envelope

- **Hardware**: Slurm `acc` partition (single job per repeat without chaining), `nodes=1`, `gpu:a100:4`, `ntasks=4`, `ntasks-per-node=4`, `cpus-per-task=16`, `--mem-per-cpu=2G`, `--time=02:30:00` (`submit_repeats.sbatch` array `0-4`); probes on 1× A100 via `submit_repeat_probes.sbatch` (`acc_short`, `30 min`). Never run on a login node (`AGENTS.md` §2).
- **Peak VRAM Cap**: `~6.8 GB` allocated / `~9.2 GB` reserved per A100 in FP32 (`ADR-016` measured FP32 + Fix A bench: `6.79 / 9.15 GB`).
- **Batch Size / Workers**: `batch_size = 16` per GPU (`64` global); `num_workers = 8` per rank on HPC (`0` in local smoke).
- **Expected Runtime**: Measured FP32 + Fix A steady-state speed is `~32.5 s/ep` → **~1 h 25 min per repeat** (~`5.7 GPU-h`/repeat, **~`28.5 GPU-h`** total across 5 repeats; comfortably inside `--time=02:30:00`). *(Fallback if `acc` queue is slow: submit on `acc_short` with `--time=00:30:00` in 3 auto-resumed links per repeat.)*
- **Abort Rule**: Any `NaN`/`Inf`, CUDA OOM, manifest/digest mismatch, non-FP32 `[amp]` banner, or encoder input shape `!= [B, 200, 768]`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (zero-GPU tests safe on any host):

```bash
# 7.1 Zero-data contract & governance tests
pytest tests/test_two_stream_anatomy_masking.py tests/test_amp.py \
  tests/test_adr019_repeats.py tests/test_notes_adr_governance.py -q
```

- **Success Condition**: Exit code `0`, all contract and governance tests passing.

---

## 8. HPC and Full Run

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`:

```bash
export EXP_ROOT="$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse"

# 8.1 Verify existing ADR-019 manifest is present
test -f "$EXP_ROOT/fold0/repeats_manifest.json"

# 8.2 Launch all 5 repeats in FP32 (array 0-4, 1 node x 4x A100 each on acc 2h30 queue)
ARM="pure_mse_sw1_fp32" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CFG="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
sbatch --partition=acc --time=02:30:00 --mem-per-cpu=2G --export=ALL \
  scripts/hpc/submit_repeats.sbatch --amp_dtype none --signal_weight 1.0 --grad_balance_freq 50
```

*(If any repeat stops early, re-submit that array index with `--array=<r>` — `auto_resume_model()` resumes seamlessly from the latest checkpoint.)*

```bash
# 8.3 Run ADR-019 val probes across repeats 0-4 (1x A100 per repeat on acc_short)
ARM="pure_mse_sw1_fp32" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="mode1 remote_sensing remote_sensing_tir_rolled" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

ARM="pure_mse_sw1_fp32" \
EXP_ROOT="$EXP_ROOT" \
FOLD=0 \
CONDS="respmax mid" \
sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch

# 8.4 Paired ADR-019 FP32 vs. bf16 comparison (CPU-only)
python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --baseline pure_mse_sw1 --arms pure_mse_sw1,pure_mse_sw1_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_pure_mse_fp32_vs_bf16_mode1.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_probe --metric r_masked \
  --probe_name recon_val_remote_sensing.json \
  --baseline pure_mse_sw1 --arms pure_mse_sw1,pure_mse_sw1_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_pure_mse_fp32_vs_bf16_remote.json"

python runners/run_aggregate_repeats.py \
  --exp_root "$EXP_ROOT" --fold 0 \
  --mode stage2_val --metric components.mse_tir \
  --baseline pure_mse_sw1 --arms pure_mse_sw1,pure_mse_sw1_fp32 \
  --out "$EXP_ROOT/fold0/report/repeats_comparison_pure_mse_fp32_vs_bf16_mse_tir.json"
```

---

## 9. Decision, Rollback, and Reporting

- **Decision**:
  - If `G3` passes (FP32 and `bf16` match within parity bounds and FP32 reproduces non-collapsed sensing), `bf16` is formally verified neutral on Pure MSE as well as `ADR-008/017`, and the 5-arm `bf16` findings stand verbatim.
  - If FP32 diverges materially from `bf16` (e.g., collapses or eliminates `R3–R4` bimodality), document the precision sensitivity in `ADR-016` and re-evaluate whether Pure MSE requires FP32 for Stage-2 promotion.
- **Rollback**: None required — only `--amp_dtype none --signal_weight 1.0 --grad_balance_freq 50` on top of `stage2_budget_tir_resp_2stream_anatomy.yaml`.
- **Outcome Record**: Land measured results under `code/notes/eval/baselines/tir_resp/` rather than in this plan.
