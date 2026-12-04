# EXP-20261128-01: Matched Two-Stream TIR-ROI + RESP Stage-2 Pure-MSE Comparator (ADR-007 Fold-0) *(Archived — Superseded)*

> **Status: Archived (2026-12-03) — Superseded by [`EXP-20261203-01`](../exp_20261203_adr007_tir_resp_pure_mse.md).**
> Preserved read-only for provenance of the completed Fold-0 FP32 (`signal_weight = 0.5`) pure-MSE comparator recorded in [`adr007_pure_mse_fold0.md`](../../../eval/baselines/tir_resp/adr007_pure_mse_fold0.md). Active pure-MSE runs (`signal_weight = 1.0`, `scattered`, `bf16`, `ADR-019`) are governed by [`exp_20261203_adr007_tir_resp_pure_mse.md`](../exp_20261203_adr007_tir_resp_pure_mse.md).

- **Experiment ID**: `EXP-20261128-01`
- **Author**: LeqiaoP1
- **Status**: Fold-0 Stage-2 & pretext probes **complete** (`checkpoint-0149.pth`, probe Slurm `57667607`, `rc=0 missing=0`) — outcome record in [`adr007_pure_mse_fold0.md`](../../eval/baselines/tir_resp/adr007_pure_mse_fold0.md); downstream Stage-3 Gate G4 pending.
- **Associated ADR**: [`code/notes/design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (baseline pure-MSE arm) and [`code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (§3.2–§3.3 comparator denominator)
- **Target Thesis Section**: Chapter 4 (Experiments — controlled 2-stream `tir,resp` Stage-2 ablation isolating ADR-008 composite objective + InfoNCE against matched pure masked MSE; calibration of gradient-balance scale and Stage-3 transfer baseline).

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`, `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `code/core/multimae.py`, `code/notes/design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md`, `code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`, `code/notes/design/ADR-009-resp-waveform-evaluation-protocol.md`, `code/notes/plan/features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md`, `code/notes/eval/baselines/tir_resp/{README.md,mode1_pretext_fold0.md,multimae_style_panel.md}` + `artifacts/*_fold0_summary.json`, `code/runners/{run_pretrain.py,run_eval_recon.py,run_partition.py}`, `code/scripts/hpc/{submit_pretrain_chain.sh,submit_pretrain_sweep.sbatch,submit_pretrain_sweep.sh,submit_adr007_probes.sbatch}`, `code/scripts/project/compare_recon_arms.py`.
> - **Active stage and runner**: Stage 2 pre-training via `code/runners/run_pretrain.py` using the shipped pure-MSE config `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml` verbatim (no new YAML needed), plus `--grad_balance_freq 50` (pure logging cadence, zero effect on weights or gradients). Followed by 1-GPU Stage-2 zero-shot probes via `code/runners/run_eval_recon.py` (`code/scripts/hpc/submit_adr007_probes.sbatch`) and paired clip-aligned comparison via `code/scripts/project/compare_recon_arms.py`.
> - **Falsifiable hypothesis**: Removing ADR-008's composite respiration loss (`beta = 2.0`, `gamma = 1.0`), elevated respiration weight (`signal_weight = 5.0`), and Mode-2 symmetric InfoNCE alignment (`align_weight = 0.5`) — reverting to pure masked MSE (`alpha = 1.0`, `beta = 0.0`, `gamma = 0.0`, `signal_weight = 0.5`, `align_weight = 0.0`) on the exact same 2-stream anatomy-aware Fold-0 setup — will (1) quantify whether pure MSE suffers conditional-mean collapse (`Var(ŷ) < 0.10`, `r_masked < +0.10`, or `mse >= mse_const`) under `K_resp = 0`, (2) measure the converged Phase-II `grad_ratio` to test whether it scales purely with `signal_weight` (`≈ 6.6`) or is amplified by composite/InfoNCE terms (`≲ 2.0`), and (3) produce the exact matched pure-MSE encoder required for downstream Stage-3 `band_limited_pearson` Go/No-Go evaluation (ADR-008 §3.3).
> - **Exact parameter delta** (vs. `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`): `signal_weight: 5.0 -> 0.5`, `resp_loss_pearson_weight: 2.0 -> 0.0`, `resp_loss_spectral_weight: 1.0 -> 0.0`, `align_weight: 0.5 -> 0.0` (so no alignment MLP heads are instantiated; `102,528,032` vs. `103,906,080` params). All geometry, caches, partition seed, masking policy, curriculum, optimizer, and LR schedule keys are byte-identical; `--grad_balance_freq 50` is matched via CLI.
> - **Comparator reference**: Fold-0 ADR-008 two-stream arm in `code/notes/eval/baselines/tir_resp/` (`checkpoint-0149.pth`, `partition.json` `digest` = `dc80d46c…`, `masking.json` `run.role_digest` = `dc80d46c…`): Mode-1 `TIR-200` subject-median `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716 [0.4571, 0.5299]`, spectral peak error `4.92 bpm [4.01, 5.61]`; full-frame `TIR-900` `+0.3819 [+0.2731, +0.5349]`, `Var(ŷ) = 0.6518 [0.6237, 0.7102]`, peak error `3.66 bpm`; `TIR-900-rolled` `+0.0823 [+0.0379, +0.1527]`, `Var(ŷ) = 0.6277 [0.6034, 0.6873]`; Phase-II median `grad_ratio = 66.5` (4-decimal `Var(ŷ)` values read from `code/notes/eval/baselines/tir_resp/artifacts/{mode1_pretext,remote_sensing,remote_sensing_tir_rolled}_fold0_summary.json`).
> - **Decision & follow-up rule**: This run supplies the missing 2-stream pure-MSE denominator (not a standalone adoption gate). After Fold-0 zero-shot probing, run paired Fold-0 Stage-3 fine-tuning (ADR-009 session-wide `band_limited_pearson`) on both ADR-007 and ADR-008 encoders before deciding whether to scale both arms to all 5 folds (`ADR-008 §3.3` Go/No-Go: pooled Δ `>= +0.02`, 95% CI > 0).

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: The ADR-008 Fold-0 two-stream (`tir,resp`) run currently achieves non-collapsed zero-shot thermal-to-respiration sensing (`r_masked = +0.326` on `TIR-200`, `+0.382` on `TIR-900`, vs. `+0.082` on time-shifted `TIR-900-rolled`), but has **no matched 2-stream pure-MSE comparator** trained under the same ADR-007 anatomy-aware constant-budget policy (`n_budget = 200`, `fs = 1000 Hz`, `sig_kernel = 32`, Mode-1/Mode-2 curriculum, decoder prefix conditioning). Comparing ADR-008 against older 3-stream or 4-stream pure-MSE runs confounds loss design with stream count, token budget, and tokenizer debt. Training the shipped ADR-007 pure-MSE arm (`stage2_budget_tir_resp_2stream_anatomy.yaml`) for 150 epochs on the identical Fold-0 partition isolates the bundled ADR-008 objective (`signal_weight = 5.0` + Pearson/spectral composite loss + Mode-2 InfoNCE) cleanly:
  1. **Zero-shot collapse test (Stage 2, non-gating)**: Under pure masked MSE, phase ambiguity when `K_resp = 0` pushes the Bayes-optimal point estimate toward the clip mean (`0`), predicting lower `Var(ŷ)`, MSE near or above the constant-zero floor (`mse >= mse_const`), and lower paired `r_masked` than ADR-008 on both `TIR-200` and `TIR-900`. Passing `--interp_baseline` records `mse_const` directly on the identical masks so collapse is tested against both `Var(ŷ)` and `mse_const`.
  2. **Pre-registered `grad_ratio` prediction (Stage 2)**: ADR-008 measured a Phase-II median `grad_ratio = 66.5` (and 1-epoch smoke `99.1` vs. pure-MSE 1-epoch smoke `4.47`, both above ADR-008 §3.2's `[0.05, 0.50]` target band). Logging `--grad_balance_freq 50` across all 150 epochs distinguishes two mechanisms:
     - **`grad_ratio ≈ 6.6`** (≈ 10× below `66.5`): `grad_ratio` scales primarily with `signal_weight` (`0.5` vs. `5.0`), confirming that ADR-008 §3.2's `[0.05, 0.50]` band is miscalibrated for this architecture.
     - **`grad_ratio ≲ 2.0`**: the composite (`Pearson + spectral`) and/or InfoNCE terms substantially amplify respiration gradients beyond the 10× `signal_weight` factor alone.
  3. **MultiMAE transfer caveat (Stage 3, gating)**: As noted in MultiMAE (Bachmann et al., 2022, §5), pixelwise L1/L2 reconstruction losses produce blurry/shrunk zero-shot reconstructions under ambiguity yet can still learn competitive encoder features for downstream fine-tuning. Therefore, Stage-2 zero-shot probes diagnose collapse, while **paired Stage-3 fine-tuning + ADR-009 session-wide `band_limited_pearson`** is required to determine whether ADR-008 actually outperforms pure-MSE pre-training.
- **Comparison Baseline (already measured)**: [`code/notes/eval/baselines/tir_resp/`](../../eval/baselines/tir_resp/README.md) — Fold-0 ADR-008 two-stream arm (`checkpoint-0149.pth`, epoch 149 = all 150, `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `partition.json` `digest` = `dc80d46c…`, 28 assigned test subjects → 27 scored held-out test subjects / 213 sessions / 1,742 clips, 5 repeats, seed 0; 4-decimal `Var(ŷ)` + CIs sourced from `code/notes/eval/baselines/tir_resp/artifacts/*_fold0_summary.json`):
  - Mode-2 `scattered` `resp-max` (`100/100`): subject-median `r_masked = +0.9989 [+0.9986, +0.9990]`, `Var(ŷ) = 0.9997 [0.9965, 1.0018]`, MSE mean `0.0037 z²` (`respmax_fold0_summary.json`, [`multimae_style_panel.md`](../../eval/baselines/tir_resp/multimae_style_panel.md) §4).
  - Mode-2 `scattered` `mid` (`125/75`): subject-median `r_masked = +0.9986 [+0.9983, +0.9987]`, `Var(ŷ) = 0.9897 [0.9866, 0.9920]`, MSE mean `0.0043 z²` (`mid_fold0_summary.json`).
  - Mode-1 `TIR-200` (`200/0`): subject-median `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716 [0.4571, 0.5299]`, spectral peak error `4.92 bpm [4.01, 5.61]`, MSE mean `0.9794 z²` (median `0.9631 z²`), Phase-II median `grad_ratio = 66.5` (`mode1_pretext_fold0_summary.json`, [`mode1_pretext_fold0.md`](../../eval/baselines/tir_resp/mode1_pretext_fold0.md)).
  - Remote sensing `TIR-900` (`900/0`): subject-median `r_masked = +0.3819 [+0.2731, +0.5349]`, `Var(ŷ) = 0.6518 [0.6237, 0.7102]`, spectral peak error `3.66 bpm [1.83, 3.66]` (`remote_sensing_fold0_summary.json`).
  - Content control `TIR-900-rolled` (`900/0`, shifted 16 frames / 2.56 s): subject-median `r_masked = +0.0823 [+0.0379, +0.1527]`, `Var(ŷ) = 0.6277 [0.6034, 0.6873]`, spectral peak error `5.49 bpm [3.66, 5.49]` (`remote_sensing_tir_rolled_fold0_summary.json`).
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reading the offline native-resolution TIR-ROI pixel cache (`--roi_cache`, ADR-011) and offline 1000 Hz respiration session cache (`--resp_cache`, ADR-003). Both caches already exist and are reused verbatim.
- **Expected Delta**:
  - **Stage-2 Mode-2 inpainting (`100/100`, `125/75`)**: Both arms share `physio_placement: scattered`, so both are expected to sit near the local-interpolation ceiling (`r_masked ≈ +0.998`).
  - **Stage-2 Mode-1 (`TIR-200`) & Remote Sensing (`TIR-900`)**: Pure MSE is expected to show lower `Var(ŷ)` (stronger amplitude shrinkage toward the clip mean), higher `mse` relative to `mse_const`, and lower paired `r_masked` than ADR-008 (`Δ(ADR-008 − ADR-007) > 0`).
  - **Stage-2 `mse_tir` & `grad_ratio`**: Raw `mse_tir` should converge to a comparable or slightly lower value than ADR-008 (`0.769` at epoch 149); Phase-II median `grad_ratio` tests the pre-registered `≈ 6.6` vs. `≲ 2.0` hypothesis above.
  - **Optional follow-up sub-arm (no new YAML needed)**: Only if pure MSE at `signal_weight: 0.5` collapses **and** stakeholders need to separate loss weighting (`0.5 → 5.0`) from the composite/InfoNCE terms should a follow-up pure-MSE run be launched — requiring **no new YAML**, simply passing `--signal_weight 5.0 --grad_balance_freq 50` on top of `stage2_budget_tir_resp_2stream_anatomy.yaml`.

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml` is already the exact neutral ADR-007 pure-MSE config (verified by `tests/test_two_stream_anatomy_masking.py` and `tests/test_task_group_configs.py`). Passing `--grad_balance_freq 50` on the CLI enables gradient-balance logging under `masking.json['run']` without altering weights, gradients, or neutral objective semantics. Likewise, the optional future `signal_weight = 5.0` pure-MSE sub-arm needs no new YAML (`--signal_weight 5.0 --grad_balance_freq 50`).*

- **Stage**: Stage 2 pre-training (Fold 0 first; 5-fold expansion + Stage-3 fine-tuning conditional on Fold-0 audit)
- **Runner**: `code/runners/run_pretrain.py`
- **Arm Config (shipped, used verbatim)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml`
- **Paired Comparator Config**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261128_adr007_pure_mse_smoke/`
  - HPC Fold-0 run: `$WORK_SCRATCH/exp_20261128_adr007_tir_resp_pure_mse/fold0/stage2/`
  - HPC Fold-0 zero-shot probe reports: `$PROJ_DIR/output/eval/exp_20261128_adr007_fold0/` (mirrored summaries under `code/notes/eval/baselines/tir_resp/` after completion)
- **Initial Checkpoint**:
  - Stage 2: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; pre-fetched once on a login node via `bash scripts/hpc/download_weights.sh`).
  - Stage 3 (follow-up only): `<exp_root>/fold0/stage2/checkpoints/checkpoint-0149.pth`, verified via `partition.json` `digest` and `masking.json` `run.role_digest`.
- **Exact Parameter Delta vs. `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`**:

```yaml
# ONLY active differences vs. stage2_budget_tir_resp_2stream_anatomy_adr008.yaml
# (all five are already the neutral values in stage2_budget_tir_resp_2stream_anatomy.yaml):
signal_weight: 0.5                # was: 5.0  (ADR-007 baseline weight)
resp_loss_mse_weight: 1.0         # neutral default (pure masked MSE)
resp_loss_pearson_weight: 0.0     # was: 2.0  (disabled)
resp_loss_spectral_weight: 0.0    # was: 1.0  (disabled)
align_weight: 0.0                 # was: 0.5  (disabled; 0 alignment heads created)

# Passed as an explicit CLI flag (pure diagnostic logging, no effect on optimisation):
# --grad_balance_freq 50          # matches ADR-008 logging cadence for direct comparison
```

- **Key Shared Base Parameters (byte-identical to `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, held fixed)**:

```yaml
# Data, split & geometry
data_set: tir_roi
streams: tir,resp
tir_channels: 3
model: project_multimae_base
pretrained_encoder: videomae:k400
patch_stream: tir
clip_duration: 8.0
clip_stride: 4.0
fps: 25.0
temporal_stride: 4
tubelet: 2,16,16
input_size: 96
fs: 1000.0
sig_kernel: 32
seq_len: 0
roi_padding: 0.10
crop_rule: square
max_sway_px: 40
roi_landmarks: ''
min_signal_spread: 0.0
rail_touch_v: 0.0
physio_norm: zscore
split_seed: 42
split_stratify: sex
eval_freq: 5
val_select: fixed_epoch
val_criterion: joint_loss

# ADR-007 constant-budget anatomy-aware masking policy
n_budget: 200
video_cap_ratio: 0.25
physio_cap_ratio: 0.40
video_min_tubes: 4
p_virtual_sensing: 0.50
virtual_sensing_warmup_p: 0.10
virtual_sensing_warmup_epochs: 20
spatial_sampling: anatomy_aware
core_row_bounds: 2,3
core_col_bounds: 2,3
core_tubes_min: 1
core_tubes_max: 2
periph_min_tubes: 1
physio_draw_min: 1
spatial_patches: 36
physio_tokens: 250
physio_placement: scattered
physio_span_tokens: 0

# Optimisation
epochs: 150
batch_size: 16
save_ckpt_freq: 10
opt: adamw
blr: 1.5e-4
min_lr: 0.0
warmup_epochs: 10
```

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, raw BP4D+ tree paired with offline caches `--roi_cache` and `--resp_cache`).
- **Subjects/Sessions/Windows**:
  - Fold-0 partition (identical `split_seed=42`, `split_stratify=sex` to ADR-008): `partition.json` assigns 97 `train` / 14 `val` / **28 `test`** subjects (verify `partition.json` `digest` and `masking.json` `run.role_digest` — also stamped as `role_digest` on every `metrics.jsonl` row — match ADR-008's `dc80d46c…` immediately after Link 1).
  - **28-vs-27 test-subject accounting**: One of the 28 assigned Fold-0 test subjects produces zero valid clips after the `tir_roi` / `resp_cache` validity and sway gates, so **27 held-out test subjects / 213 sessions / 1,742 clips** are scored on Fold 0 (identical to ADR-008 and ADR-017).
- **Partition**: `<exp_root>/fold0/partition.json` (write-once via `runners/run_partition.py`, recording field `digest`; mirrored into `masking.json` as `run.role_digest` and every `metrics.jsonl` row as `role_digest`).
- **Split Policy**: `split_seed=42`, `split_stratify=sex`, subject-disjoint `train` / `val` / `test` roles (ADR-001). Test subjects are never loaded during Stage-2 training.
- **Fold Scope**: Fold `0` only in Phase A. Folds `1..4` are deferred until Fold-0 Stage-2 and Fold-0 Stage-3 comparisons confirm value.
- **Cache Dependencies**:
  - **TIR-ROI pixel cache (`--roi_cache`)**: `$WORK_SCRATCH/tir_roi_cache` (already built; keys `roi_padding=0.10`, `crop_rule=square`, `roi_landmarks=''`, `clip_seconds=8`, `fps=25`).
  - **1000 Hz respiration session cache (`--resp_cache`)**: `$WORK_SCRATCH/resp_cache` (already built; `min_signal_spread: 0.0`, `rail_touch_v: 0.0`).
- **Selection Rule**: `val_select: fixed_epoch` (`val_criterion: joint_loss`, `eval_freq: 5`). The delivered checkpoint is `checkpoint-0149.pth` (epoch 149 = all 150 epochs). Note that total `val_loss` is **not** numerically comparable against ADR-008 because the loss definitions differ; compare raw `mse_tir`, raw `mse_resp`, Stage-2 zero-shot probes, and downstream Stage-3 metrics instead (ADR-008 §4).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir` (3-channel false-colour thermal ROI), shape `[B, 3, 50, 96, 96]` (`fps = 25.0`, `temporal_stride = 4` → `T = 50` frames). With `tubelet = (2, 16, 16)`, grid is `(G_t, G_h, G_w) = (25, 6, 6)` → `36` spatial tubes × `25` tokens/tube = `900` total visual tokens.
- **Physiological Stream**: `resp` (1-D respiration waveform), shape `[B, 1, 8000]` (`clip_duration = 8.0 s × fs = 1000.0 Hz`, `seq_len = 0`). With `sig_kernel = 32`, `N_s = 250` signal tokens (`32 ms` each).
- **ROI Contract**: `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''` (12-point TIR `nose_mouth` set), `max_sway_px: 40`.
- **Time Alignment**:
  $$\frac{\text{sig\_kernel}}{fs} = \frac{32}{1000} = 0.032\ \text{s},\qquad \frac{\text{tubelet}_t \cdot \text{temporal\_stride}}{fps} = \frac{2 \cdot 4}{25} = 0.320\ \text{s},$$
  giving exact integer ratio $R = N_s / G_t = 250 / 25 = 10$ signal tokens per visual tubelet.
- **Masking Geometry**: Constant encoder input `[B, 200, 768]` on every training step. Mode 1 (`K_resp = 0`) keeps `200` TIR tokens (`8` tubes, `S_core ∈ {1, 2}`); Mode 2 draws $K_\text{resp} \in \{25, 50, 75, 100\}$ uniformly with `scattered` placement.
- **Normalisation**: Dataset-side per-clip z-score `physio_norm: zscore`; model-side `target_norm` pinned to `'none'` for every ROI lineage.
- **Checkpoint Compatibility**:
  - `102,528,032` parameters (= ADR-008's `103,906,080` minus `1,378,048` Stage-2-only InfoNCE projection-head parameters). Encoder weights transfer identically into Stage-3 (`96 px` / `tubelet (2,16,16)` / `tir_channels = 3`).
  - **Stage-3 alignment reminder**: When proceeding to paired Stage-3 fine-tuning (ADR-007 vs. ADR-008), both arms must use a `1000 Hz` / `temporal_stride: 4` / `sig_kernel: 32` / `--roi_cache` / `--resp_cache` Stage-3 config (not the legacy 100 Hz `resp_tir_roi_hpc.yaml` defaults).

---

## 5. Evaluation Contract

Two evaluation layers cleanly separate Stage-2 pretext diagnostics from downstream scientific Go/No-Go:

1. **Layer A — Fold-0 Stage-2 Zero-Shot Probes (`test` role, non-gating, `runners/run_eval_recon.py`)**:
   Scored identically to ADR-008 (`--split test --repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics`, 1× A100 via `scripts/hpc/submit_adr007_probes.sbatch`):
   - **Mode-2 inpainting sanity (`scattered`)**: `respmax` (`--kept_tir 0.111 --kept_resp 0.40 --resp_probe random`) and `mid` (`--kept_tir 0.139 --kept_resp 0.30 --resp_probe random`), with `--interp_baseline` enabled so `np.interp` and `mse_const` are scored on the identical masks.
   - **Mode-1 budgeted virtual sensing (`TIR-200`)**: `--kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden --interp_baseline` (recording `mse_const` alongside `Var(ŷ)` so collapse is directly testable against the constant-zero MSE floor).
   - **Remote-sensing deployment (`TIR-900`) & content control (`TIR-900-rolled`)**: `--kept_tir 1.0 --resp_probe hidden --exempt_budget --interp_baseline` (intact and `--ablate_stream tir --ablate_mode roll`).
   - **Mask-identity & clip-order caveat**: In `run_eval_recon.py`, `placement_generator` is re-seeded **per batch** (`seed + rep`), and neither `--batch_size` nor the clip-order hash is written into the output JSON. Therefore, bit-identical mask pairing across arms requires matching **`--seed 0`, `--batch_size 16`, and identical clip order** — optionally enforced via `DCKPT=...` (`--data_checkpoint` pointing to the ADR-008 checkpoint) in `submit_adr007_probes.sbatch`, and logged in the Slurm header.
   - **Metrics**: `r_masked` (pretext headline), `r_full`, `mse`, `mae`, `rmse`, `var_hat` (`Var(ŷ)`), `peak_err_bpm` (`0.10–0.60 Hz`), plus `mse_const` (and `mse_interp` / `r_masked_interp` for Mode 2) from `--interp_baseline`.
   - **Paired clip-aligned contrast vs. ADR-008 (`scripts/project/compare_recon_arms.py`)**: Joins all `1,742 / 1,742` test clips on `(subject, session, t_start)` for `TIR-200`, `TIR-900`, and `TIR-900-rolled` across `r_masked`, `var_hat`, `peak_err_bpm`, and `mse`. **Tooling contract**: `compare_recon_arms.py` outputs **per-clip paired `mean_delta ± se_delta`, a `t`-statistic, clip win/loss/tie counts, and `per_subject_median_delta` — it does NOT compute a bootstrap CI.** Any subject-level 95% bootstrap CI on the paired median delta (2,000 resamples over the 27 subjects' `per_subject_median_delta`, seed 0 — matching the derivation in `adr017_pretext_fold0.md`) is computed in a separate post-hoc reporting script from `compare_recon_arms.py`'s JSON output.
   - **Training-side observables**: Converged epoch-149 raw `mse_tir`, raw `mse_resp`, and Phase-II median `grad_ratio_resp_to_tir` (from `--grad_balance_freq 50`).
2. **Layer B — Downstream Stage-3 Follow-Up (`test` role, gating, `ADR-009`)**:
   - **Primary Tier 1**: Session-assembled **band-limited Pearson (`0.10–0.60 Hz`)** (Hann overlap-add against `resp_cache`, per session → per-subject median → across-subject median + 95% bootstrap CI), plus plain `pearson` and `mae_bpm`.
   - **Tier 2 Spectral**: `psd_mae`, `dominant_freq_error_hz`, `hf_power_rel`, plus fraction of subjects beating the single-tone template baseline.
   - **Tier 3 Physiological (HRV)**: **Not applicable** (applies to `bp` ≥ 30 s only).
   - **Gating scope**: Fold-0 Stage-3 first as an early signal; full 5-fold Stage-3 required for formal ADR-008 §3.3 Go/No-Go (`Δ >= +0.02`, 95% CI > 0).

- **Numerical Gates**:

| Gate | Metric | Required Threshold / Purpose | Measurement Scope |
|---|---|---|---|
| G1 (Smoke & Contract) | Startup invariants, banners & neutral manifest | `0` NaN/Inf, `[B, 200, 768]`, `[objective] alpha=1 beta=0 gamma=0 lambda_resp=0.5 …` + `[objective] OFF-ADR-008` banners printed, `objective` key absent from `masking.json`, `run.grad_balance_freq == 50`, `partition.json` `digest` & `masking.json` `run.role_digest` == `dc80d46c…` | Local smoke + HPC Link 1 |
| G2 (Training Health & Calibration) | Raw `mse_tir` & converged Phase-II `grad_ratio` | `mse_tir` converges smoothly without divergence; test `grad_ratio ≈ 6.6` (weight-only scaling) vs. `≲ 2.0` (composite/InfoNCE amplification) | Fold-0 Stage-2 epochs 0–149 |
| G3 (Stage-2 Paired Pretext) | Paired `Δ(ADR-008 − ADR-007)` on `TIR-200` and `TIR-900` (`r_masked`, `var_hat`, `peak_err_bpm`, `mse` vs. `mse_const`) | Report `compare_recon_arms.py` paired `mean_delta ± SE`, `t`, clip win %, and `per_subject_median_delta` (+ post-hoc 2,000-resample subject bootstrap CI) against the §9 pre-registered collapse / comparable rules | Fold-0 `test` (27 scored subjects, 1,742 matched clips, 5 draws, `--batch_size 16`, `--seed 0`) |
| G4 (Downstream Go/No-Go, follow-up) | Stage-3 subject-median `Δ band_limited_pearson` (`ADR-008 − ADR-007`) | Early Fold-0 check, then 5-fold pooled adoption gate `>= +0.02` (95% CI > 0) and `> 50%` subjects beating single-tone template | Fold-0 (early) → 5-fold `test` (ADR-009) |

---

## 6. Resource Envelope

- **Hardware**:
  - Stage-2 pre-training: Lichtenberg HPC `acc_short` chained allocations via `scripts/hpc/submit_pretrain_chain.sh`, 1 node, `gpu:a100:4`, `ntasks=4`, `cpus-per-task=16`, `--mem-per-cpu=1G`, `TIME=00:25:00`, `LINKS=13` (identical to the measured ADR-008 Fold-0 schedule).
  - Stage-2 zero-shot probes: 1× A100 via Slurm (`scripts/hpc/submit_adr007_probes.sbatch`, `acc_short`, `cpus-per-task=8`, `--mem-per-cpu=16G`, `time=02:00:00`). **Never run on a login node** (`AGENTS.md` §2).
- **Peak VRAM Cap**: **Measured G12 baseline (`code/notes/plan/features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md`, 2026-11-25)** — the matched pure-MSE ADR-007 arm measured **3.78 GB allocated / 4.67 GB reserved** at `1.97 s/it` on a Tesla T4 (15 GB, FP32, `batch_size = 8`, `102,528,032` params; vs. ADR-008 `3.80 GB / 4.82 GB` at `2.03 s/it`). Record the batch-16 A100-40GB peak allocated/reserved VRAM from Link 1 (comfortably within 40 GB).
- **Batch Size**: `16` per GPU (`64` global across 4 GPUs; peak `lr = 1.5e-4 * 64 / 256 = 3.75e-5` after 10-epoch warmup).
- **Workers**: `num_workers` default (`8` via `env_hpc.sh`; `0` in local smoke).
- **Expected Runtime**:
  - Fold-0 Stage 2 (150 epochs, 4× A100): **~5.0–5.4 wall-clock hours (~20–22 GPU-hours)** across ~13 `acc_short` links (based on the identical ADR-008 Fold-0 measurement of 13 × 25 min).
  - Fold-0 Stage-2 probe suite (5 conditions × 5 repeats, 1× A100, `--preload`): **~15–20 min** wall-clock (measured `16:10` for the 5-condition ADR-017 probe job `57574325`).
- **Abort Rule**:
  - Any `NaN`/`Inf` loss, CUDA OOM, or mismatch in `partition.json` `digest` / `masking.json` `run.role_digest` vs. ADR-008 Fold 0 (`dc80d46c…`).
  - `objective` block accidentally present in `masking.json` or missing `[objective] OFF-ADR-008` startup banner (would indicate non-neutral ADR-008 flags leaked into the pure-MSE run).
  - Encoder input shape deviates from `[B, 200, 768]`.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (CPU-only tests first, then minimal smoke):

**Step 7.1 — Config & neutrality contract tests (zero data, CPU)**

```bash
pytest tests/test_two_stream_anatomy_masking.py tests/test_task_group_configs.py \
  tests/test_adr008_alignment.py tests/test_notes_adr_governance.py -q
```

**Step 7.2 — Minimal Stage-2 pure-MSE smoke with gradient-balance logging**

```bash
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml \
  --exp_root /tmp/exp_20261128_adr007_pure_mse_smoke --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 \
  --num_workers 0 --max_entries 16 --batch_size 4 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261128_adr007_pure_mse_smoke/out
```

*(Add `--roi_cache <LOCAL_ROI_CACHE> --resp_cache <LOCAL_RESP_CACHE>` when using caches; if running on raw files without `--resp_cache`, pass `--min_signal_spread 0.1 --rail_touch_v 9.900`.)*

- **Success Condition**: Exit code `0`, no `NaN`/`Inf`, `[mask]` banner reports `streams=['tir', 'resp']`, `n_budget=200`, `spatial_sampling=anatomy_aware`, `physio_placement=scattered`; startup prints both `[objective] alpha=1 beta=0 gamma=0  lambda_resp=0.5 …` and `[objective] OFF-ADR-008: … alpha=1, beta=0, gamma=0, align_weight=0` (confirming pure-MSE neutrality); `masking.json` contains **no** `objective` key and records `run.grad_balance_freq == 2` (or `50` in HPC) plus `run.role_digest`; and `grad_ratio_resp_to_tir` appears in step logs.
- **Recorded Artifacts**: Smoke log, `<out>/masking.json`, `<out>/selection.json`, `<exp_root>/fold0/partition.dev.json`.

---

## 8. HPC and Full Run *(Ready — Do NOT Submit Until Approved)*

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env` (submitting from `code/` ensures `#SBATCH --output=logs/...` resolves to `code/logs/`).

### Step 8.1 — Dry-run check of the chained submission (login node, zero GPU)

```bash
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261128_adr007_tir_resp_pure_mse" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --grad_balance_freq 50
```

### Step 8.2 — Launch Fold-0 2-stream pure-MSE Stage-2 pre-training (`acc_short` chain)

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261128_adr007_tir_resp_pure_mse" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --grad_balance_freq 50
```

*(After Link 1 writes `fold0/partition.json` and `stage2/masking.json`, verify `partition.json` `digest` and `masking.json` `run.role_digest` match `/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/partition.json` (`dc80d46c…`). If 13 links stop before epoch 149, submit a 2–3 link top-up with the exact same command — `auto_resume_model()` resumes seamlessly from the latest checkpoint.)*

### Step 8.3 — Fold-0 Stage-2 Zero-Shot Probes (1× A100 via Slurm, after `checkpoint-0149.pth`)

> **Compute placement**: Submit from `code/` via `sbatch` (`acc_short`, `--gres=gpu:a100:1`). **Never run on a login node.**

```bash
# Optionally pass DCKPT=/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth
# to pin the exact clip inventory via --data_checkpoint:
sbatch scripts/hpc/submit_adr007_probes.sbatch
```

*(Runs `respmax`, `mid`, `mode1` (`TIR-200`), `remote_sensing` (`TIR-900`), and `remote_sensing_tir_rolled` (`TIR-900-rolled`) with `--split test --repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics --interp_baseline`, logs `git rev-parse HEAD` and `sha256sum "$CKPT"`, asserts all five JSONs exist and are non-empty, and writes reports + logs to `output/eval/exp_20261128_adr007_fold0/`.)*

### Step 8.4 — Paired Clip-Aligned Contrasts vs. ADR-008 (CPU-only, safe on login node)

```bash
ADR008_PRETEXT="../output/eval/adr008_pretext"
ADR008_RECON="../output/eval/adr008_recon"
ADR007_OUT="../output/eval/exp_20261128_adr007_fold0"

for metric in r_masked var_hat peak_err_bpm mse; do
  python -m scripts.project.compare_recon_arms \
    --a "$ADR007_OUT/mode1_fold0.json" \
    --b "$ADR008_PRETEXT/mode1_fold0.json" \
    --metric "$metric" --out "$ADR007_OUT/adr008_vs_adr007_mode1_${metric}.json"

  python -m scripts.project.compare_recon_arms \
    --a "$ADR007_OUT/remote_sensing_fold0.json" \
    --b "$ADR008_RECON/remote_sensing_fold0.json" \
    --metric "$metric" --out "$ADR007_OUT/adr008_vs_adr007_remote_${metric}.json"
done
```

*(To obtain subject-level 95% bootstrap CIs on the paired median deltas for reporting, bootstrap over the 27 entries of `per_subject_median_delta` in the output JSONs with 2,000 resamples and `seed = 0`.)*

---

## 9. Decision, Rollback, and Reporting

- **Outcome Matrix (pre-registered numeric rules, evaluated after Fold-0 probes complete)**:
  1. **Pure MSE collapses** (`Var(ŷ) < 0.10`, or subject-median `r_masked < +0.10`, or clip-mean `mse >= mse_const` on `TIR-200` / `TIR-900`): Confirms within the exact 2-stream architecture that ADR-008 prevents conditional-mean collapse; update Takeaway 1 (`code/notes/explanation/stage2_takeaway1_zeroshot_sensing_without_collapse.md` & figure) and proceed to paired Fold-0 Stage-3 fine-tuning to test whether that gain transfers downstream. (Only if stakeholders also want to isolate `signal_weight` scaling from composite/InfoNCE terms, run the optional `--signal_weight 5.0 --grad_balance_freq 50` pure-MSE sub-arm with no new YAML.)
  2. **Pure MSE is non-collapsed and comparable to ADR-008** (pre-registered rule, calibrated against ADR-017's `−0.028 / +0.008` precedent): `Var(ŷ) >= 0.25` (ADR-007 §3.2 `σ >= 0.50·σ_ref`), `mse < mse_const`, **and** paired `|Δ r_masked (ADR-008 − ADR-007)| < 0.03` (or post-hoc 27-subject 95% bootstrap CI spans `0`) on both `TIR-200` and `TIR-900`. Indicates that the 2-stream anatomy-aware architecture + decoder conditioning (not ADR-008 alone) drove most of the Stage-2 gain; inspect `Var(ŷ)`, `peak_err_bpm`, and Stage-3 transfer before retaining ADR-008's added complexity.
  3. **Intermediate regime** (pure MSE does not collapse, `mse < mse_const`, `Var(ŷ) >= 0.10`, yet ADR-008 beats it by paired `Δ r_masked >= +0.03` with 95% subject bootstrap CI strictly `> 0`): Confirms a real Stage-2 sensing advantage for ADR-008; still requires paired Stage-3 `band_limited_pearson` for adoption.
  4. **Gradient-balance calibration**: Compare Phase-II median `grad_ratio` against the pre-registered predictions — `≈ 6.6` (pure `signal_weight` scaling ⇒ revise ADR-008 §3.2's `[0.05, 0.50]` calibration band) vs. `≲ 2.0` (composite/InfoNCE amplification ⇒ document and keep ADR-008 §5 weight sweep as an option if downstream rate error persists).
- **Rollback**: None required — this run is a read-only comparator using the shipped neutral ADR-007 config; no active config or code is modified.
- **Stop/Retire Rule**: Do not expand to 5 folds until Fold-0 Stage-2 probes and a matched Fold-0 Stage-3 check establish whether ADR-008 outperforms pure MSE on session-wide `band_limited_pearson`.
- **Reproducibility Artifacts**: `git rev-parse HEAD` commit SHA, `fold0/partition.json` `digest` (`dc80d46c…`), `masking.json` (`run.role_digest`, `run.grad_balance_freq: 50`, absence of `objective` key), `metrics.jsonl` (`role_digest`), `selection.json`, `sha256sum checkpoint-0149.pth`, Slurm job IDs (recording `--batch_size 16`, `--repeats 5`, `--seed 0`, optional `DCKPT`), all 5 probe JSONs, and paired `adr008_vs_adr007_*.json` contrast files.
- **Outcome Record**: Do **not** populate measured outcomes here. Land verified results under `code/notes/eval/baselines/tir_resp/adr007_pure_mse_fold0.md` and update `code/notes/explanation/stage2_takeaway1_zeroshot_sensing_without_collapse.md` (and ADR-007 §3.3 / §5 once complete).
