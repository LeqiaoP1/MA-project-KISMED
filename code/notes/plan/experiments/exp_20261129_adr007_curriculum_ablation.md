# EXP-20261129-02: Fold-0 Two-Phase Virtual-Sensing Curriculum Ablation (`E_warm = 0` & Flat `p = 0.10` vs. `E_warm = 20`)

- **Experiment ID**: `EXP-20261129-02`
- **Author**: LeqiaoP1
- **Status**: Arm `C1` (`E_warm = 0`, flat `p = 0.50`) Stage-2 **complete** (`checkpoint-0149.pth`, chain `57714472`–`57714482`); Fold-0 zero-shot probe suite **running** (Slurm `57742300`, 1× A100 on `gaoc0002`); Arm `C2` deferred.
- **Associated ADR**: [`code/notes/design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (§2.7 two-phase virtual-sensing curriculum, §2.11 rejected hard-pinned `p = 0.50` alternative, §5 deferred `E_warm` audit) and [`code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (active two-stream anchor with Mode-2-gated InfoNCE)
- **Target Thesis Section**: Chapter 4 (Experiments — controlled Stage-2 ablation isolating whether ADR-007's two-phase masking curriculum `p: 0.10 -> 0.50` at `E_warm = 20` actually improves contactless sensing or training stability over a flat single-phase schedule).

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`, `code/core/budget_masking.py`, `code/core/multimae.py`, `code/runners/{run_pretrain.py,run_eval_recon.py,run_partition.py}`, `code/scripts/hpc/{submit_pretrain_chain.sh,submit_pretrain_sweep.sbatch,submit_adr007_probes.sbatch}`, `code/scripts/project/{compare_recon_arms.py,figure_token_allocation.py}`, `code/notes/eval/baselines/tir_resp/{README.md,mode1_pretext_fold0.md,multimae_style_panel.md,adr007_pure_mse_fold0.md}` + `artifacts/adr007_fold0_policy_replay.json`.
> - **Active stage and runner**: Stage 2 pre-training via `code/runners/run_pretrain.py` using the shipped ADR-008 two-stream config `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` verbatim plus explicit CLI overrides (`--virtual_sensing_warmup_epochs 0`, and optionally `--p_virtual_sensing 0.10`) — **zero new YAML files and zero code changes needed**. Verified locally against `build_pretraining_model()` (`E_warm = 0` yields `49.67%` Mode-1 share for `C1` and `10.04%` for `C2` over 16,800 steps).
> - **Exact deterministic pairing (`C0` vs. `C1`)**: Because `counts_generator(42, epoch, global_step)` is keyed on `(seed, epoch, global_step)`, `C1` (`E_warm = 0`, flat `p = 0.50`) and the completed baseline `C0` (`E_warm = 20`, `p: 0.10 -> 0.50`) execute the **bit-identical** step-level `(K_tir, K_resp, S_core, S_periph)` sequence on **every step of epochs 20–149** (14,560 steps) and differ **exclusively on epochs 0–19** (2,240 steps).
> - **Falsifiable hypothesis**: Every completed 2-stream and 3-stream Stage-2 run has used the two-phase curriculum (`p_warm = 0.10 -> p_target = 0.50`), so there is currently no controlled evidence that Phase-I warm-up helps. Testing `C1` (`E_warm = 0`, flat `p = 0.50`, highest priority) and optionally `C2` (`E_warm = 0, p = 0.10`, flat Phase-I control) against the already-completed Fold-0 anchor `C0` (`E_warm = 20`, `p: 0.10 -> 0.50`) isolates two distinct claims:
>   1. **Does Phase-I grounding (`C0` vs. `C1`) help?** On ADR-008, Phase I provides 90% Mode-2 steps (both waveform anchoring and Mode-2-gated InfoNCE cross-modal alignment) for epochs 0–19 before switching to 50% blackout. If Phase I matters, `C0` will outperform `C1` on held-out `TIR-200` / `TIR-900` (`Δ r_masked >= +0.03` with 95% subject CI > 0) or avoid early gradient/variance instability. If `C1` ties or beats `C0`, the two-phase complexity is unnecessary and can be simplified to a single-phase `p = 0.50` policy.
>   2. **Does Phase-II virtual sensing (`C0` vs. `C2`, optional)** matter? Holding `p = 0.10` throughout tests whether ramping Mode 1 to 50% is required to build a strong sensor-free (`K_resp = 0`) representation.
> - **Decision rule**: Run **`C1` first** (1 run, ~21.7 GPU-hours on 4× A100). Launch **`C2` only if** stakeholders also want the low-Mode-1 end of the curve for the thesis ablation table. Final adoption for downstream use still requires paired Stage-3 `band_limited_pearson` (ADR-009) if `C0` and `C1` diverge meaningfully.

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: ADR-007 §2.7 / §2.11 specifies a two-phase virtual-sensing curriculum (`p_warm = 0.10` for epochs `0..19`, then `p_target = 0.50` for epochs `20..149`) to provide 20 epochs of multimodal phase-anchoring — and, under ADR-008, 90%-cadence Mode-2 InfoNCE alignment — before exposing the encoder to 50% complete-blackout steps (`K_resp = 0`). However, no controlled ablation (`E_warm = 0` or flat `p = 0.10`) has ever been run on the same architecture, stream set, and seed (explicitly noted in `code/notes/eval/baselines/tir_rgb2d_resp/resp_recon_arms_ab.md` §6.3 and `ADR-007` §5). Running `C1` (`E_warm = 0`, flat `p = 0.50`) on the exact Fold-0 ADR-008 anchor isolates Phase-I warm-up cleanly while holding epochs `20..149` mask counts bit-identical; optional `C2` (`E_warm = 0`, flat `p = 0.10`) isolates the value of ramping to 50% Mode-1 exposure.
- **Why anchor on ADR-008 (rather than pure MSE)**:
  1. ADR-008 is the active two-stream Stage-2 leader (`EXP-20261128-01` established a decisive `+0.082 / +0.090` paired `r_masked` win over pure MSE on Fold 0, `t > 12`).
  2. ADR-008's InfoNCE regularizer (`align_weight = 0.5`) is **Mode-2-gated** (`K_resp > 0`), giving Phase I (`90%` Mode 2 vs. `50%`) its strongest theoretical mechanism to help. If Phase I does not beat `E_warm = 0` even with Mode-2-gated InfoNCE active, it is unlikely to help pure MSE either. *(If a pure-MSE curriculum check is later requested, the identical `--virtual_sensing_warmup_epochs 0` override applies to `stage2_budget_tir_resp_2stream_anatomy.yaml`.)*
- **Comparison Baseline (`C0`, already measured — 0 extra GPU-hours)**: [`code/notes/eval/baselines/tir_resp/`](../../eval/baselines/tir_resp/README.md) — Fold-0 ADR-008 two-stream arm (`checkpoint-0149.pth`, `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `E_warm = 20`, `p_warm = 0.10 -> p_target = 0.50`, `partition.json` `digest = dc80d46c…`, 27 scored held-out test subjects / 213 sessions / 1,742 clips, 5 repeats, `--batch_size 16`, `--seed 0`):
  - **Realized token allocation (16,800 steps)**: Mode 1 = `44.60%` (`10.27%` in ep 0–19, `49.88%` in ep 20–149); Mode 2 = `55.40%` (`artifacts/adr007_fold0_policy_replay.json`).
  - **Epoch-149 training stats**: `loss = 3.529`, `mse_tir = 0.769`, `mse_resp = 0.220`, `resp_pearson = 0.127`, `resp_spectral = 0.213`, Phase-II median `grad_ratio = 66.5`.
  - **Mode-1 `TIR-200` (`200/0`, `test`)**: subject-median `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716 [0.4571, 0.5299]`, `peak_err_bpm = 4.92 bpm [4.01, 5.61]`, MSE mean `0.9794 z²`.
  - **Remote sensing `TIR-900` (`900/0`, `test`)**: subject-median `r_masked = +0.3819 [+0.2731, +0.5349]`, `Var(ŷ) = 0.6518 [0.6237, 0.7102]`, `peak_err_bpm = 3.66 bpm [1.83, 3.66]`, MSE mean `1.0036 z²`.
  - **Content control `TIR-900-rolled` (`900/0`, `test`)**: subject-median `r_masked = +0.0823 [+0.0379, +0.1527]`, `Var(ŷ) = 0.6277 [0.6034, 0.6873]`, `peak_err_bpm = 5.49 bpm [3.66, 5.49]`.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reusing the existing offline TIR-ROI pixel cache (`--roi_cache`, ADR-011) and 1000 Hz respiration session cache (`--resp_cache`, ADR-003).
- **Expected Delta**:
  - **Curriculum helps (`C0` beats `C1`)**: Paired `Δ r_masked (C0 − C1) >= +0.03` on `TIR-200` and/or `TIR-900` with 27-subject 95% bootstrap CI strictly `> 0` (or `C1` suffers early variance collapse `Var(ŷ) < 0.25` / higher `peak_err_bpm` by `>= 0.5 bpm` / unstable early `grad_ratio` or `mse_tir`).
  - **Curriculum is neutral (`C0 ≈ C1`)**: `|Δ r_masked (C0 − C1)| < 0.03` (or 95% subject bootstrap CI spans `0`) on both `TIR-200` and `TIR-900`, `Var(ŷ)` comparable (`>= 0.40`), and `mse_tir` within `±5%` of `0.769` — supporting simplification to single-phase `E_warm = 0`.
  - **Optional `C2` (`p = 0.10` flat)**: Expected to match `C0` on Mode-2 inpainting (`100/100`, `125/75`, near `r ≈ +0.998`) but degrade substantially on Mode-1 `TIR-200` / `TIR-900` (`Δ r_masked (C0 − C2) > +0.05`) due to `4.5×` fewer sensor-free training steps (`10.0%` vs. `44.6%`).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` is used verbatim with CLI overrides only.*

- **Stage**: Stage 2 pre-training (Fold 0 only)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config (shipped, used verbatim)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261129_curriculum_smoke/`
  - HPC `C1` (`E_warm = 0`, flat `p = 0.50`): `$WORK_SCRATCH/exp_20261129_adr007_curric_c1_ewarm0/fold0/stage2/`
  - HPC `C2` (optional, flat `p = 0.10`): `$WORK_SCRATCH/exp_20261129_adr007_curric_c2_flat010/fold0/stage2/`
  - HPC probe reports: `$PROJ_DIR/output/eval/exp_20261129_curric_{c1,c2}_fold0/`
- **Initial Checkpoint**:
  - Stage 2: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; already cached).
- **Arm Matrix & Exact CLI Overrides** (all other keys byte-identical to `C0`):

| Arm | Priority | Exact CLI overrides on `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` | Realized Mode-1 share (16,800 steps) | Question tested |
| :--- | :--- | :--- | ---: | :--- |
| **`C0` (baseline)** | Completed | *(none — `E_warm = 20`, `p_warm = 0.10`, `p_target = 0.50`)* | `44.60%` (`10.27%` / `49.88%`) | Shipped two-phase curriculum |
| **`C1` (primary)** | **Run first** | `--virtual_sensing_warmup_epochs 0` | `49.67%` (flat `0.50`) | Does Phase-I warm-up (ep 0–19) improve stability or sensing? |
| **`C2` (optional)** | Deferred | `--virtual_sensing_warmup_epochs 0 --p_virtual_sensing 0.10` | `10.04%` (flat `0.10`) | Does ramping to 50% virtual sensing help Mode-1 transfer? |

```yaml
# ONLY active parameter changes vs. C0 (passed via CLI flags):
# Arm C1:
virtual_sensing_warmup_epochs: 0    # was: 20  (disables Phase I; p(e) = 0.50 for e = 0..149)

# Arm C2 (optional):
virtual_sensing_warmup_epochs: 0    # was: 20
p_virtual_sensing: 0.10             # was: 0.50 (p(e) = 0.10 for e = 0..149)
```

*(Note: `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` already sets `grad_balance_freq: 50`, `signal_weight: 5.0`, `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 2.0`, `resp_loss_spectral_weight: 1.0`, `align_weight: 0.5`, `n_budget: 200`, `spatial_sampling: anatomy_aware`, `physio_placement: scattered`, `epochs: 150`, `batch_size: 16`, `blr: 1.5e-4`, `warmup_epochs: 10`.)*

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, paired with `--roi_cache` and `--resp_cache`).
- **Subjects/Sessions/Windows**: Fold-0 partition (`split_seed = 42`, `split_stratify = sex`): 97 `train` (7,205 clips, 112 steps/epoch at batch 64) / 14 `val` / 28 assigned `test` → **27 scored test subjects / 213 sessions / 1,742 clips** (verify `partition.json` `digest` and `masking.json` `run.role_digest` match `dc80d46cf8e7…` after Link 1).
- **Partition**: `<exp_root>/fold0/partition.json` (write-once via `runners/run_partition.py`). Test subjects are never loaded during Stage-2 training.
- **Fold Scope**: Fold `0` only. Do not expand to 5 folds unless a large, Stage-3-verified curriculum effect justifies revising ADR-007 §2.7.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` and `$WORK_SCRATCH/resp_cache` (already built; reused verbatim).
- **Selection Rule**: `val_select: fixed_epoch` (`val_criterion: joint_loss`, `eval_freq: 5`), delivering `checkpoint-0149.pth` (epoch 149 = all 150). Because `C1` has no phase boundary at epoch 20, its validation loss curve is stationary across epochs 0–149, whereas `C0` has an intentional step at epoch 20; compare epochs `20..149` validation loss directly (`p = 0.50` on both `C0` and `C1`), plus frozen Stage-2 test probes.

---

## 4. Geometry and Modality Contract

Byte-identical to `C0` (`EXP-20261128-01` §4 & ADR-007 §2.2):
- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]`, `fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `(G_t, G_h, G_w) = (25, 6, 6)` = `36` spatial tubes × `25` tokens/tube = `900` visual tokens.
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`8.0 s × 1000 Hz`), `sig_kernel = 32` → `250` signal tokens (`32 ms` each).
- **ROI Contract**: `roi_padding = 0.10`, `crop_rule = square`, `roi_landmarks = ''` (12-point TIR `nose_mouth`), `max_sway_px = 40`.
- **Time Alignment**: $\text{sig\_kernel} / fs = 32 / 1000 = 0.032\text{ s}$; $\text{tubelet}_t \cdot \text{temporal\_stride} / fps = 2 \cdot 4 / 25 = 0.320\text{ s}$; exact integer ratio $R = 250 / 25 = 10$.
- **Masking Geometry**: Constant `[B, 200, 768]` encoder input; anatomy-aware core `r ∈ {2,3}, c ∈ {2,3}`, `S_core ∈ {1, 2}`, `physio_placement = scattered`.
- **Normalisation**: Dataset per-clip z-score (`physio_norm: zscore`); model `target_norm: none`.
- **Checkpoint Compatibility**: `103,906,080` params (identical to `C0`), directly transferable into 1000 Hz / 96 px Stage-3 fine-tuning.

---

## 5. Evaluation Contract

- **Layer A — Early-Training Stability Diagnostics (epochs 0–149, CPU-only from Slurm logs)**:
  - Compare epoch `0..19` and `20..149` trajectories of `mse_tir`, `mse_resp`, `resp_pearson`, `resp_spectral`, `loss_align`, and `grad_ratio_resp_to_tir` between `C0` and `C1`.
  - Verify exact token-allocation replay via `scripts/project/figure_token_allocation.py` (`max |Δ epoch mean| = 0.000e+00`, `0` budget violations, `0` Mode-2→Mode-1 leakage).
- **Layer B — Fold-0 Stage-2 Zero-Shot Probes (`test` role, non-gating, `scripts/hpc/submit_adr007_probes.sbatch`)**:
  - Score `respmax`, `mid`, `mode1` (`TIR-200`), `remote_sensing` (`TIR-900`), and `remote_sensing_tir_rolled` (`TIR-900-rolled`) with `--split test --repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics --interp_baseline` and `DCKPT=/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth` to pin bit-identical clip order and masks.
  - Run paired clip-aligned contrasts `C0` vs. `C1` across all 1,742 matched clips via `scripts/project/compare_recon_arms.py` on `r_masked`, `var_hat`, `peak_err_bpm`, and `mse`, plus post-hoc 27-subject 95% bootstrap CIs (2,000 resamples, seed 0).
- **Layer C — Downstream Stage-3 Tie-Breaker (conditional, gating, ADR-009)**:
  - Only if Layer B shows a meaningful difference (`|Δ r_masked| >= 0.03` with CI excluding 0, or large `peak_err_bpm` / `mse_tir` divergence), run paired Fold-0 Stage-3 fine-tuning and compare session-wide `band_limited_pearson` (`0.10–0.60 Hz`).

- **Numerical Gates**:

| Gate | Metric | Required Threshold / Purpose | Measurement Scope |
|---|---|---|---|
| G1 (Contract & Replay) | Startup invariants & replay fidelity | `0` NaN/Inf, `[B, 200, 768]`, `[mask]` prints `E_warm=0`, `partition.json` `digest == dc80d46c…`, log replay diff `0.000e+00`, realized Mode-1 share `49.67%` (`C1`) / `10.04%` (`C2`) | Local smoke + HPC Link 1 + full 150-ep replay |
| G2 (Early Stability) | Epochs `0..25` `mse_tir`, `grad_ratio`, `Var(ŷ)` | Check whether `E_warm = 0` causes gradient spikes, visual starvation (`mse_tir > 1.15` at ep 149), or zero-shot collapse (`Var(ŷ) < 0.25`) | Fold-0 Stage-2 logs & probes |
| G3 (Paired Pretext Effect) | Paired `Δ(C0 − C1)` on `TIR-200` and `TIR-900` (`r_masked`, `var_hat`, `peak_err_bpm`, `mse`) | **Curriculum justified** if `Δ r_masked >= +0.03` (27-subject 95% CI > 0) or `Δ peak_err_bpm <= -0.5 bpm`; **neutral / simplifiable** if `|Δ r_masked| < 0.03` (or CI spans 0) on both probes | Fold-0 `test` (27 subjects, 1,742 matched clips, 5 draws) |

---

## 6. Resource Envelope

- **Hardware**:
  - Stage-2 pre-training (`C1`): Lichtenberg HPC `acc_short` via `scripts/hpc/submit_pretrain_chain.sh`, 1 node, `gpu:a100:4`, `ntasks=4`, `cpus-per-task=16`, `--mem-per-cpu=1G`, `TIME=00:25:00`, `LINKS=13` (identical to `C0` and `EXP-20261128-01`).
  - Stage-2 zero-shot probes: 1× A100 via `scripts/hpc/submit_adr007_probes.sbatch` (`acc_short`, `time=02:00:00`). **Never run on a login node** (`AGENTS.md` §2).
- **Peak VRAM Cap**: Matches measured Fold-0 ADR-008/007 batch-16 FP32 A100 footprint (**~6.8–7.0 GB allocated / ~9.5 GB reserved**, well below 40 GB).
- **Batch Size**: `16` per GPU (`64` global across 4 GPUs; peak `lr = 3.75e-5`).
- **Workers**: `8` per rank on HPC (`0` in local smoke).
- **Expected Runtime**:
  - `C1` Stage-2 (150 epochs, 4× A100): **~5.0–5.4 wall-clock hours (~21–22 GPU-hours)**.
  - `C1` Stage-2 5-condition probe suite (1× A100): **~18 min**.
  - Optional `C2`: identical envelope (~21–22 GPU-hours + 18 min probe).
- **Abort Rule**: Any `NaN`/`Inf` loss, CUDA OOM, `partition.json` `digest != dc80d46c…`, or `E_warm != 0` in Link-1 `[mask]` banner / `masking.json`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (CPU-only tests + minimal 1-epoch smoke):

```bash
# 7.1 Zero-data contract tests
pytest tests/test_two_stream_anatomy_masking.py tests/test_adr008_alignment.py \
  tests/test_notes_adr_governance.py -q

# 7.2 Minimal C1 smoke (verifies E_warm=0 banner and masking.json)
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml \
  --virtual_sensing_warmup_epochs 0 \
  --exp_root /tmp/exp_20261129_curriculum_smoke --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --num_workers 0 \
  --max_entries 16 --batch_size 4 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261129_curriculum_smoke/c1_out
```

- **Success Condition**: Exit code `0`, zero `NaN`/`Inf`, `[mask]` banner prints `E_warm=0`, `p_virtual_sensing=0.5`, `spatial_sampling=anatomy_aware`, `[objective]` prints `alpha=1 beta=2 gamma=1 lambda_resp=5 … lambda_align=0.5`, and `masking.json` records `virtual_sensing_warmup_epochs: 0`.
- **Recorded Artifacts**: Smoke log, `<out>/masking.json`, `<out>/selection.json`, `<exp_root>/fold0/partition.dev.json`.

---

## 8. HPC and Full Run *(Draft — Do NOT Submit Until Approved)*

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`.

### Step 8.1 — Dry-run check for Arm `C1` (`E_warm = 0`, login node, zero GPU)

```bash
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr007_curric_c1_ewarm0" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --virtual_sensing_warmup_epochs 0
```

### Step 8.2 — Launch Arm `C1` (`E_warm = 0`, flat `p = 0.50`)

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr007_curric_c1_ewarm0" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --virtual_sensing_warmup_epochs 0
```

*(Optional Arm `C2`: repeat with `EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr007_curric_c2_flat010"` and trailing flags `--virtual_sensing_warmup_epochs 0 --p_virtual_sensing 0.10`.)*

### Step 8.3 — Fold-0 Stage-2 Zero-Shot Probes (1× A100 via Slurm, after `checkpoint-0149.pth`)

> **Compute placement**: Submit from `code/` via `sbatch`. **Never run on a login node.**

```bash
CKPT="$WORK_SCRATCH/exp_20261129_adr007_curric_c1_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth" \
DCKPT="/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth" \
OUT_DIR="$PROJ_DIR/output/eval/exp_20261129_curric_c1_fold0" \
sbatch --export=ALL scripts/hpc/submit_adr007_probes.sbatch
```

### Step 8.4 — Paired Clip-Aligned Contrasts (`C0` vs. `C1`, CPU-only on login node)

```bash
C0_PRETEXT="../output/eval/adr008_pretext"
C0_RECON="../output/eval/adr008_recon"
C1_OUT="../output/eval/exp_20261129_curric_c1_fold0"

for metric in r_masked var_hat peak_err_bpm mse; do
  python -m scripts.project.compare_recon_arms \
    --a "$C1_OUT/mode1_fold0.json" \
    --b "$C0_PRETEXT/mode1_fold0.json" \
    --metric "$metric" --out "$C1_OUT/c0_vs_c1_mode1_${metric}.json"

  python -m scripts.project.compare_recon_arms \
    --a "$C1_OUT/remote_sensing_fold0.json" \
    --b "$C0_RECON/remote_sensing_fold0.json" \
    --metric "$metric" --out "$C1_OUT/c0_vs_c1_remote_${metric}.json"
done
```

---

## 9. Decision, Rollback, and Reporting

- **Outcome Matrix**:
  1. **Two-phase curriculum validated (`C0 > C1`)**: `C0` beats `C1` by paired `Δ r_masked >= +0.03` (27-subject 95% CI > 0) on `TIR-200` and/or `TIR-900`, or `C1` suffers early instability / worse `peak_err_bpm` by `>= 0.5 bpm`. Retain `E_warm = 20` in ADR-007 and cite this controlled ablation directly in Chapter 4.
  2. **Two-phase curriculum neutral (`C0 ≈ C1`)**: `|Δ r_masked| < 0.03` (or 95% CI spans 0) on both `TIR-200` and `TIR-900`, with comparable `Var(ŷ)`, `peak_err_bpm`, and `mse_tir`. Report honestly that `E_warm = 20` neither helps nor hurts on this 2-stream ADR-008 setup (optional simplification to `E_warm = 0` for future 5-fold runs after a quick Stage-3 check).
  3. **Flat `E_warm = 0` wins (`C1 > C0`)**: `C1` beats `C0` by `>= +0.03` (95% CI > 0) without degrading `mse_tir`. Run paired Fold-0 Stage-3 `band_limited_pearson` before updating ADR-007 §2.7.
- **Rollback**: None required — shipped configs and code are untouched.
- **Stop/Retire Rule**: Do not run optional `C2` (`p = 0.10` flat) or expand to folds 1–4 unless `C1` results warrant further curriculum investigation.
- **Reproducibility Artifacts**: `git rev-parse HEAD`, `partition.json` `digest` (`dc80d46c…`), `masking.json` (`virtual_sensing_warmup_epochs: 0`), Slurm job IDs, `sha256sum checkpoint-0149.pth`, replay JSON from `scripts/project/figure_token_allocation.py`, all 5 probe JSONs, and paired `c0_vs_c1_*.json` contrast files.
- **Outcome Record**: Do **not** populate measured outcomes here. Land verified results under `code/notes/eval/baselines/tir_resp/adr007_curriculum_ablation_fold0.md` and update ADR-007 §5 once complete.
