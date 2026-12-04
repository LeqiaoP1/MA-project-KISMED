# EXP-20261129-03: Fold-0 Symmetric InfoNCE Alignment Ablation (`λ_align = 0.0` vs. `0.5`) *(Archived — Superseded)*

> **Status: Archived (2026-12-03) — Superseded by [`EXP-20261203-02`](../exp_20261203_adr008_composite_sw1_noalign.md).**
> Preserved read-only for provenance of the completed Fold-0 FP32 (`signal_weight = 5.0`, `λ_align = 0.0`) InfoNCE ablation recorded in [`adr008_infonce_ablation_fold0.md`](../../../eval/baselines/tir_resp/adr008_infonce_ablation_fold0.md). Active `ADR-008` runs (`signal_weight = 1.0`, `align_weight = 0.0`, `bf16`, `ADR-019`) are governed by [`exp_20261203_adr008_composite_sw1_noalign.md`](../exp_20261203_adr008_composite_sw1_noalign.md).

- **Experiment ID**: `EXP-20261129-03`
- **Author**: LeqiaoP1
- **Status**: Arm `I0` (`λ_align = 0.0`) Fold-0 Stage-2 & pretext probes **complete** (`checkpoint-0149.pth`, chain `57743418`–`57743444`, probe Slurm `57757592`, `rc=0 missing=0`) — outcome record in [`adr008_infonce_ablation_fold0.md`](../../eval/baselines/tir_resp/adr008_infonce_ablation_fold0.md) (Gate G3 strongly validates InfoNCE: `A0 > I0`); downstream Stage-3 Gate G4 pending.
- **Associated ADR**: [`code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (§2.3 Mode-2-gated symmetric InfoNCE, §2.4 Contract 7 neutral `align_weight = 0.0`, §3.2–§3.3 verification gates, §4 rollback condition) and [`code/notes/design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (unchanged two-stream masking & curriculum)
- **Target Thesis Section**: Chapter 4 (Experiments — controlled Stage-2 ablation isolating whether ADR-008's Mode-2-gated symmetric InfoNCE alignment regularizer actually improves contactless respiratory sensing and encoder transfer beyond the composite waveform objective `MSE + 2·Pearson + 1·Spectral` + `signal_weight = 5.0` alone).

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `code/core/multimae.py` (lines 592–602, 1219–1265, 1599–1621), `code/core/align_infonce.py`, `code/runners/{run_pretrain.py,run_eval_recon.py,run_partition.py}`, `code/scripts/hpc/{submit_pretrain_chain.sh,submit_pretrain_sweep.sbatch,submit_adr007_probes.sbatch}`, `code/scripts/project/compare_recon_arms.py`, `code/notes/design/{ADR-001,ADR-007,ADR-008,ADR-009}-*.md`, `code/notes/eval/baselines/tir_resp/{README.md,mode1_pretext_fold0.md,adr007_pure_mse_fold0.md}`, `code/notes/plan/experiments/{exp_20261128_adr007_tir_resp_pure_mse.md,exp_20261129_adr008_weight_sweep.md,exp_20261129_adr007_curriculum_ablation.md}`.
> - **Active stage and runner**: Stage 2 pre-training via `code/runners/run_pretrain.py` using the shipped ADR-008 config `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` verbatim plus **one** CLI override: `--align_weight 0.0` — **zero new YAML files and zero code changes needed**.
> - **Exact single-factor isolation**: Verified against `run_pretrain.py:get_args()` and `multimae.py`: passing `--align_weight 0.0` disables `self.align_proj` (`None`, removing the `1,378,048` auxiliary projection MLP parameters: `102,528,032` vs. `103,906,080`) while keeping `self.objective_active = True`, `signal_weight = 5.0`, `alpha/beta/gamma = 1.0/2.0/1.0`, `grad_balance_freq = 50`, and the entire ADR-007 masking/curriculum schedule (`E_warm = 20`, `p: 0.10 -> 0.50`, `seed = 42`) **bit-identical across all 16,800 steps**.
> - **Three-point thesis decomposition (at 1-run cost, ~21.7 GPU-h)**: Pairing this single arm `I0` (`λ_align = 0.0`) with the two already-completed Fold-0 baselines — `P0` (`ADR-007` pure MSE, `EXP-20261128-01`) and `A0` (`ADR-008` full, `λ_align = 0.5`) — cleanly separates the total `+0.082 / +0.090` Fold-0 gain into:
>   1. **`I0 − P0`**: Contribution of composite `L_resp` (`MSE + 2·Pearson + 1·Spectral`) + `signal_weight = 5.0` without InfoNCE.
>   2. **`A0 − I0`**: **Pure isolated contribution of symmetric InfoNCE (`λ_align = 0.5` vs. `0.0`)**.
> - **Interaction with `EXP-20261129-01` (weight sweep)**: Block 3 of [`exp_20261129_adr008_weight_sweep.md`](exp_20261129_adr008_weight_sweep.md) sweeps `λ_align ∈ {0.1, 1.0}` without testing `0.0`. Running `EXP-20261129-03` (`λ_align = 0.0`) **first** answers the binary necessity question (`0.0` vs. `0.5`) in 1 run (~21.7 GPU-h) and avoids spending ~43 GPU-h on Block 3 if InfoNCE proves unnecessary.

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: On Fold 0, the full ADR-008 objective (`A0`: `signal_weight = 5.0`, `alpha/beta/gamma = 1/2/1`, `λ_align = 0.5`) outperformed matched pure-MSE ADR-007 (`P0`, `EXP-20261128-01`) by paired `Δ r_masked = +0.0820` (`t = +14.23`) on `TIR-200` and `+0.0900` (`t = +12.71`) on `TIR-900`, while InfoNCE loss itself converged cleanly from chance (`4.18` train / `2.76` val) to `0.032` train / `0.022` on 14 unseen validation subjects (`code/notes/explanation/figures/adr008_infonce_loss_fold0.png`). However, because ADR-008 introduced **three changes simultaneously** (composite `L_resp`, `signal_weight = 5.0`, and InfoNCE `λ_align = 0.5`), **InfoNCE's isolated value is currently unproven**:
  1. **Direct encoder alignment hypothesis (for `A0 > I0`)**: On Mode-2 batches (`K_resp > 0`, 90% of Phase I and 50% of Phase II), the `resp` decoder can interpolate masked tokens from visible `resp` tokens with little reliance on `z_tir`. InfoNCE injects direct cross-modal gradients into `z_tir` before the decoders, which should improve sensor-free Mode-1 zero-shot correlation (`TIR-200`, `TIR-900`), reduce breathing-rate error (`peak_err_bpm`), and/or produce stronger Stage-3 encoder representations.
  2. **Redundancy / visual-interference null hypothesis (for `I0 >= A0`)**: The composite `L_resp` + `signal_weight = 5.0` alone may already supply strong enough Mode-1 gradients to `z_tir` (Phase-II `grad_ratio = 66.5`), making clip-level InfoNCE redundant — or even mildly harmful to fine-grained visual reconstruction (`mse_tir`) or temporal phase precision (via same-session false negatives in the 64-clip mini-batch, ADR-008 §4).
- **Comparison Baselines (both already measured on identical Fold-0 partition `digest = dc80d46c…`, 0 extra GPU-hours)**:
  - **Primary comparator `A0` — Full ADR-008 (`λ_align = 0.5`)** ([`code/notes/eval/baselines/tir_resp/README.md`](../../eval/baselines/tir_resp/README.md), `checkpoint-0149.pth`, 27 scored held-out test subjects / 213 sessions / 1,742 clips, 5 repeats, `--batch_size 16`, `--seed 0`):
    - Epoch-149 training diagnostics: `mse_tir = 0.769` (`0.781` Phase-II median), `mse_resp = 0.220`, `resp_pearson = 0.127`, `resp_spectral = 0.213`, `loss_align = 0.015` (Mode-2 active `0.032`; val `0.022`), Phase-II median `grad_ratio = 66.5`.
    - Mode-1 `TIR-200` (`200/0`): subject-median `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716 [0.4571, 0.5299]`, `peak_err_bpm = 4.92 bpm [4.01, 5.61]`, MSE mean `0.9794 z²`.
    - Remote sensing `TIR-900` (`900/0`): subject-median `r_masked = +0.3819 [+0.2731, +0.5349]`, `Var(ŷ) = 0.6518 [0.6237, 0.7102]`, `peak_err_bpm = 3.66 bpm [1.83, 3.66]`, MSE mean `1.0036 z²`.
    - Content control `TIR-900-rolled` (`900/0`): subject-median `r_masked = +0.0823 [+0.0379, +0.1527]`, `Var(ŷ) = 0.6277 [0.6034, 0.6873]`.
  - **Lower reference `P0` — Matched Pure-MSE ADR-007 (`λ_align = 0.0`, `beta = gamma = 0`, `signal_weight = 0.5`)** ([`adr007_pure_mse_fold0.md`](../../eval/baselines/tir_resp/adr007_pure_mse_fold0.md)):
    - Epoch-149 training diagnostics: `mse_tir = 0.4274`, Phase-II median `grad_ratio = 0.9541`.
    - Mode-1 `TIR-200`: subject-median `r_masked = +0.2266`, `Var(ŷ) = 0.6157`, MSE mean `1.2152 z²`.
    - Remote sensing `TIR-900`: subject-median `r_masked = +0.2887`, `Var(ŷ) = 0.4030`, MSE mean `1.0444 z²`.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reusing the existing offline TIR-ROI pixel cache (`--roi_cache`, ADR-011) and 1000 Hz respiration session cache (`--resp_cache`, ADR-003).
- **Expected Delta (pre-registered decision thresholds)**:
  - **InfoNCE is helpful (`A0 > I0`)**: Paired `Δ r_masked (A0 − I0) >= +0.025` on `TIR-200` and/or `TIR-900` with 27-subject 95% bootstrap CI strictly `> 0`, **or** `A0` reduces `peak_err_bpm` by `>= 0.5 bpm` without degrading `r_masked` or `mse_tir`.
  - **InfoNCE is neutral (`A0 ≈ I0`)**: `|Δ r_masked (A0 − I0)| < 0.025` (or 27-subject 95% CI spans `0`) on both `TIR-200` and `TIR-900`, with comparable `Var(ŷ)` and `peak_err_bpm` (`|Δ| < 0.5 bpm`). Check paired Stage-3 fine-tuning (Layer C) before declaring InfoNCE unnecessary, since contrastive encoder alignment can aid downstream transfer even when frozen pretext probes tie.
  - **InfoNCE hurts (`I0 > A0`)**: `I0` beats `A0` by paired `Δ r_masked (I0 − A0) >= +0.025` (95% CI `> 0`) **or** ties `r_masked` while substantially improving `mse_tir` (`> 10%` drop below `0.769`, i.e. `< 0.692`) and/or `peak_err_bpm`.

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is created: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` is used verbatim with `--align_weight 0.0`.*

- **Stage**: Stage 2 pre-training (Fold 0 only; paired Fold-0 Stage-3 fine-tuning follow-up per §5 Layer C)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config (shipped, used verbatim)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261129_infonce_ablation_smoke/`
  - HPC Arm `I0` (`λ_align = 0.0`): `$WORK_SCRATCH/exp_20261129_adr008_no_infonce/fold0/stage2/`
  - HPC Fold-0 zero-shot probe reports: `$PROJ_DIR/output/eval/exp_20261129_no_infonce_fold0/`
- **Initial Checkpoint**:
  - Stage 2: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; already cached).
- **Arm Comparison Table (all other keys byte-identical)**:

| Arm | Status | `signal_weight` ($\lambda_{\text{resp}}$) | `α / β / γ` | `align_weight` ($\lambda_{\text{align}}$) | Params | Exact CLI override vs. `adr008.yaml` | GPU-h (Fold 0) |
| :--- | :--- | ---: | :--- | ---: | ---: | :--- | ---: |
| **`P0` (ADR-007)** | Done (`EXP-20261128-01`) | `0.5` | `1 / 0 / 0` | `0.0` | `102,528,032` | *(pure-MSE YAML + `--grad_balance_freq 50`)* | `0` |
| **`A0` (ADR-008)** | Done (`adr008_2stream_fold0`) | `5.0` | `1 / 2 / 1` | **`0.5`** | `103,906,080` | *(none)* | `0` |
| **`I0` (this arm)** | **New run** | `5.0` | `1 / 2 / 1` | **`0.0`** | `102,528,032` | `--align_weight 0.0` | ~21.7 |

```yaml
# ONLY active parameter change vs. A0 (passed via CLI flag):
align_weight: 0.0    # was: 0.5 (disables InfoNCE & omits both 768->768->128 projection MLPs)
```

*(Everything else in `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` remains unchanged: `signal_weight: 5.0`, `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 2.0`, `resp_loss_spectral_weight: 1.0`, `spectral_f_min: 0.10`, `spectral_f_max: 0.60`, `spectral_n_fft: 0`, `grad_balance_freq: 50`, `n_budget: 200`, `spatial_sampling: anatomy_aware`, `E_warm: 20`, `p_warm: 0.10`, `p_target: 0.50`, `physio_placement: scattered`, `epochs: 150`, `batch_size: 16`, `blr: 1.5e-4`, `warmup_epochs: 10`, `split_seed: 42`.)*

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, paired with `--roi_cache` and `--resp_cache`).
- **Subjects/Sessions/Windows**: Fold-0 partition (`split_seed = 42`, `split_stratify = sex`): 97 `train` (7,205 clips, 112 steps/epoch at batch 64) / 14 `val` / 28 assigned `test` → **27 scored test subjects / 213 sessions / 1,742 clips** (verify `partition.json` `digest` and `masking.json` `run.role_digest` match `dc80d46cf8e7…` after Link 1).
- **Partition**: `<exp_root>/fold0/partition.json` (write-once via `runners/run_partition.py`). Test subjects are never loaded during Stage-2 training.
- **Fold Scope**: Fold `0` only. Do not expand to folds 1–4 until both Stage-2 pretext probes (Layer B) and paired Fold-0 Stage-3 fine-tuning (Layer C) determine whether `λ_align = 0.5` or `0.0` is the winning Stage-2 objective.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` and `$WORK_SCRATCH/resp_cache` (already built; reused verbatim).
- **Selection Rule**: `val_select: fixed_epoch` (`val_criterion: joint_loss`, `eval_freq: 5`), delivering `checkpoint-0149.pth` (epoch 149 = all 150). Note: total `joint_loss` is **not** directly comparable between `A0` and `I0` because `A0` adds `0.5 * loss_align`; compare raw `mse_tir`, raw `mse_resp`, `resp_pearson`, `resp_spectral`, `grad_ratio`, frozen Stage-2 probes, and Stage-3 `band_limited_pearson` instead (ADR-008 §4).

---

## 4. Geometry and Modality Contract

Byte-identical to `A0` and `P0` (ADR-007 §2.2):
- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]`, `fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `(G_t, G_h, G_w) = (25, 6, 6)` = `36` spatial tubes × `25` tokens/tube = `900` visual tokens.
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`8.0 s × 1000 Hz`), `sig_kernel = 32` → `250` signal tokens (`32 ms` each).
- **ROI Contract**: `roi_padding = 0.10`, `crop_rule = square`, `roi_landmarks = ''` (12-point TIR `nose_mouth`), `max_sway_px = 40`.
- **Time Alignment**: $\text{sig\_kernel} / fs = 32 / 1000 = 0.032\text{ s}$; $\text{tubelet}_t \cdot \text{temporal\_stride} / fps = 2 \cdot 4 / 25 = 0.320\text{ s}$; exact integer ratio $R = 250 / 25 = 10$.
- **Masking Geometry**: Constant `[B, 200, 768]` encoder input; anatomy-aware core `r ∈ {2,3}, c ∈ {2,3}`, `S_core ∈ {1, 2}`, `physio_placement = scattered`, `E_warm = 20`.
- **Normalisation**: Dataset per-clip z-score (`physio_norm: zscore`); model `target_norm: none`.
- **Checkpoint Compatibility**: `102,528,032` params (`align_proj = None`, identical parameter set to `P0` and to the Stage-3-transferred subset of `A0`), directly transferable into 1000 Hz / 96 px Stage-3 fine-tuning.

---

## 5. Evaluation Contract

- **Layer A — Training & Validation Optimization Trajectory (epochs 0–149, CPU-only from Slurm logs)**:
  - Compare `I0` (`λ_align = 0.0`) vs. `A0` (`λ_align = 0.5`) across epochs `0..19` (Phase I, where `A0` runs InfoNCE on 90% of steps) and `20..149` (Phase II) on:
    - `mse_tir` (tests whether InfoNCE contributed to `mse_tir` inflation `0.427 → 0.769`),
    - `mse_resp`, `resp_pearson`, `resp_spectral` (both train and unseen val),
    - `grad_ratio_resp_to_tir` (note: `grad_norm_resp` measures `‖∇(5·L_resp)‖`, so comparing `grad_ratio` between `A0` and `I0` reveals whether InfoNCE alters encoder sensitivity indirectly).
  - Verify `loss_align == 0.0` and `align_active == 0` on every epoch of `I0`.
- **Layer B — Fold-0 Stage-2 Zero-Shot Probes (`test` role, non-gating, `scripts/hpc/submit_adr007_probes.sbatch`)**:
  - Score all 5 canonical conditions (`respmax`, `mid`, `mode1` [`TIR-200`], `remote_sensing` [`TIR-900`], `remote_sensing_tir_rolled` [`TIR-900-rolled`]) with `--split test --repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics --interp_baseline` and `DCKPT=/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth` to pin bit-identical clip order and masks.
  - Run paired clip-aligned contrasts `A0` vs. `I0` (and `I0` vs. `P0`) across all 1,742 matched clips via `scripts/project/compare_recon_arms.py` on `r_masked`, `var_hat`, `peak_err_bpm`, and `mse`, plus 27-subject 95% bootstrap CIs (2,000 resamples, seed 0).
- **Layer C — Downstream Stage-3 Tie-Breaker (mandatory before declaring InfoNCE unnecessary, gating per ADR-009)**:
  - Because InfoNCE operates directly on encoder representations `Z_tir` (whose benefit may appear more strongly under downstream fine-tuning than under frozen pretext decoding), run paired Fold-0 Stage-3 TIR-only fine-tuning from `A0` (`λ_align = 0.5`), `I0` (`λ_align = 0.0`), and `P0` (`ADR-007`) and compare session-wide `band_limited_pearson` (`0.10–0.60 Hz`) and breath-rate MAE (`bpm`) on the held-out Fold-0 subjects.

- **Numerical Gates**:

| Gate | Metric | Required Threshold / Purpose | Measurement Scope |
|---|---|---|---|
| G1 (Contract & Isolation) | Startup invariants, param count, & zero-InfoNCE verify | `0` NaN/Inf, `[B, 200, 768]`, `[objective]` prints `alpha=1 beta=2 gamma=1 lambda_resp=5 ... lambda_align=0` + `OFF-ADR-008` ablation banner, `102,528,032` params (`align_proj is None`), `loss_align == 0.0` & `align_active == 0` every epoch, `partition.json` `digest == dc80d46c…` | Local smoke + HPC Link 1 + full 150-ep logs |
| G2 (Visual & Collapse Health) | `mse_tir`, `Var(ŷ)`, `TIR-900` vs. `TIR-900-rolled` | No collapse (`Var(ŷ) >= 0.40`), strong content control (`r_masked(TIR-900) - r_masked(rolled) >= +0.20`), and check whether `mse_tir` improves over `A0` (`0.769`) | Fold-0 Stage-2 logs & probes |
| G3 (Isolated InfoNCE Pretext Effect) | Paired `Δ(A0 − I0)` on `TIR-200` and `TIR-900` (`r_masked`, `var_hat`, `peak_err_bpm`, `mse`) | **InfoNCE helps Stage-2 pretext** if `Δ r_masked >= +0.025` (27-subject 95% CI > 0) or `Δ peak_err_bpm <= -0.5 bpm`; **neutral** if `|Δ r_masked| < 0.025` (or CI spans 0); **hurts** if `Δ r_masked <= -0.025` (CI < 0) | Fold-0 `test` (27 subjects, 1,742 matched clips, 5 draws) |
| G4 (Downstream Transfer Verdict) | Paired Fold-0 Stage-3 session-wide `band_limited_pearson` (`A0` vs. `I0` vs. `P0`, ADR-009) | Decides final thesis recommendation on whether `λ_align = 0.5` stays in the 5-fold ADR-008 recipe or is pruned to `0.0` | Fold-0 Stage-3 `test` (after `val`-only checkpoint selection) |

---

## 6. Resource Envelope

- **Hardware**:
  - Stage-2 pre-training (`I0`): Lichtenberg HPC `acc_short` via `scripts/hpc/submit_pretrain_chain.sh`, 1 node, `gpu:a100:4`, `ntasks=4`, `cpus-per-task=16`, `--mem-per-cpu=1G`, `TIME=00:25:00`, `LINKS=13` (identical to `A0`, `P0`, and `EXP-20261129-02`).
  - Stage-2 zero-shot probes: 1× A100 via `scripts/hpc/submit_adr007_probes.sbatch` (`acc_short`, `time=02:00:00`). **Never run on a login node** (`AGENTS.md` §2).
- **Peak VRAM Cap**: Slightly below `A0`'s measured batch-16 FP32 A100 footprint (**~6.6–6.8 GB allocated / ~9.2 GB reserved**, well below 40 GB; `1.38M` fewer parameters and no cross-rank `all_gather`).
- **Batch Size**: `16` per GPU (`64` global across 4 GPUs; peak `lr = 3.75e-5`).
- **Workers**: `8` per rank on HPC (`0` in local smoke).
- **Expected Runtime**:
  - `I0` Stage-2 (150 epochs, 4× A100): **~5.0 wall-clock hours (~20–21.5 GPU-hours)** (slightly faster than `A0` with no InfoNCE MLP + DDP gather).
  - `I0` Stage-2 5-condition probe suite (1× A100): **~18 min**.
- **Abort Rule**: Any `NaN`/`Inf` loss, CUDA OOM, `partition.json` `digest != dc80d46c…`, `lambda_align != 0` in Link-1 `[objective]` banner / `masking.json`, or `align_active != 0`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (CPU-only tests + minimal 1-epoch smoke — run only the pytest command on HPC login nodes; run the 1-epoch smoke on local WSL GPU or a compute node):

```bash
# 7.1 Zero-data contract tests (CPU-only, safe on login node)
pytest tests/test_adr008_alignment.py tests/test_two_stream_anatomy_masking.py \
  tests/test_notes_adr_governance.py -q

# 7.2 Minimal I0 smoke (local WSL GPU or compute node — verifies lambda_align=0 & param count)
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml \
  --align_weight 0.0 \
  --exp_root /tmp/exp_20261129_infonce_ablation_smoke --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 --num_workers 0 \
  --max_entries 16 --batch_size 4 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261129_infonce_ablation_smoke/i0_out
```

- **Success Condition**: Exit code `0`, zero `NaN`/`Inf`, `[objective]` prints `alpha=1 beta=2 gamma=1  lambda_resp=5 ... lambda_align=0` followed by `[objective] OFF-ADR-008: ... align_weight=0`, logged `loss_align=0.0000` and `align_active=0.0000`, and `masking.json` records `align_weight: 0.0`.
- **Recorded Artifacts**: Smoke log, `<out>/masking.json`, `<out>/selection.json`, `<exp_root>/fold0/partition.dev.json`.

---

## 8. HPC and Full Run *(Draft — Do NOT Submit Until Approved)*

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`.

### Step 8.1 — Dry-run check for Arm `I0` (`λ_align = 0.0`, login node, zero GPU)

```bash
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr008_no_infonce" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --align_weight 0.0
```

### Step 8.2 — Launch Arm `I0` (`λ_align = 0.0`, 150 epochs)

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr008_no_infonce" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --align_weight 0.0
```

### Step 8.3 — Fold-0 Stage-2 Zero-Shot Probes (1× A100 via Slurm, after `checkpoint-0149.pth`)

> **Compute placement**: Submit from `code/` via `sbatch`. **Never run on a login node.**

```bash
CKPT="$WORK_SCRATCH/exp_20261129_adr008_no_infonce/fold0/stage2/checkpoints/checkpoint-0149.pth" \
DCKPT="/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth" \
OUT_DIR="$PROJ_DIR/output/eval/exp_20261129_no_infonce_fold0" \
sbatch --export=ALL scripts/hpc/submit_adr007_probes.sbatch
```

### Step 8.4 — Paired Clip-Aligned Contrasts (`A0` vs. `I0` and `I0` vs. `P0`, CPU-only on login node)

```bash
A0_PRETEXT="../output/eval/adr008_pretext"
A0_RECON="../output/eval/adr008_recon"
P0_OUT="../output/eval/exp_20261128_adr007_fold0"
I0_OUT="../output/eval/exp_20261129_no_infonce_fold0"

for metric in r_masked var_hat peak_err_bpm mse; do
  # Pure InfoNCE effect: Δ(A0 − I0)
  python -m scripts.project.compare_recon_arms \
    --a "$I0_OUT/mode1_fold0.json" \
    --b "$A0_PRETEXT/mode1_fold0.json" \
    --metric "$metric" --out "$I0_OUT/a0_vs_i0_mode1_${metric}.json"

  python -m scripts.project.compare_recon_arms \
    --a "$I0_OUT/remote_sensing_fold0.json" \
    --b "$A0_RECON/remote_sensing_fold0.json" \
    --metric "$metric" --out "$I0_OUT/a0_vs_i0_remote_${metric}.json"

  # Composite + weight effect without InfoNCE: Δ(I0 − P0)
  python -m scripts.project.compare_recon_arms \
    --a "$P0_OUT/mode1_fold0.json" \
    --b "$I0_OUT/mode1_fold0.json" \
    --metric "$metric" --out "$I0_OUT/i0_vs_p0_mode1_${metric}.json"

  python -m scripts.project.compare_recon_arms \
    --a "$P0_OUT/remote_sensing_fold0.json" \
    --b "$I0_OUT/remote_sensing_fold0.json" \
    --metric "$metric" --out "$I0_OUT/i0_vs_p0_remote_${metric}.json"
done
```

---

## 9. Decision, Rollback, and Reporting

- **Outcome Matrix**:
  1. **InfoNCE validated (`A0 > I0`)**: `A0` beats `I0` on Fold-0 pretext (`Δ r_masked >= +0.025`, 95% CI `> 0`, or `peak_err_bpm` better by `>= 0.5 bpm`) and/or wins Stage-3 `band_limited_pearson` (Layer C). Retain `λ_align = 0.5` in ADR-008, optionally proceed to Block 3 of `EXP-20261129-01` (`λ_align ∈ {0.1, 1.0}`), and report the clean 3-arm decomposition (`P0` → `I0` → `A0`) in Chapter 4.
  2. **InfoNCE neutral on pretext (`A0 ≈ I0`)**: `|Δ r_masked| < 0.025` (or 95% CI spans `0`) on both `TIR-200` and `TIR-900`. Run the Layer-C paired Fold-0 Stage-3 fine-tuning check (`A0` vs. `I0`). If Stage-3 also ties (`|Δ| < 0.01`), **prune InfoNCE (`λ_align = 0.0`)** per Occam's razor and ADR-008 §4 rollback rule — simplifying the Stage-2 objective and skipping Block 3 of `EXP-20261129-01`.
  3. **InfoNCE hurts (`I0 > A0`)**: `I0` beats `A0` by `>= +0.025` (95% CI `> 0`) or matches `r_masked` with meaningfully healthier visual reconstruction (`mse_tir < 0.692`). Confirm on Stage-3 (Layer C), then retire `λ_align = 0.5` in favor of `λ_align = 0.0` for 5-fold runs.
- **Rollback**: None required — shipped configs (`stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`) and code are untouched.
- **Reproducibility Artifacts**: `git rev-parse HEAD`, `partition.json` `digest` (`dc80d46c…`), `masking.json` (`align_weight: 0.0`), Slurm job IDs, `sha256sum checkpoint-0149.pth`, all 5 probe JSONs, and paired `a0_vs_i0_*.json` + `i0_vs_p0_*.json` contrast files.
- **Outcome Record**: Do **not** populate measured outcomes here. Land verified results under `code/notes/eval/baselines/tir_resp/adr008_infonce_ablation_fold0.md` and update ADR-008 §5 once complete.
