# EXP-20261129-01: Two-Stream TIR-ROI + RESP Stage-2 Loss-Weight Sweep (ADR-008 $\gamma$, $\lambda_{\text{resp}}$, $\lambda_{\text{align}}$)

- **Experiment ID**: `EXP-20261129-01`
- **Author**: LeqiaoP1
- **Status**: Draft — gated on `EXP-20261128-01` (matched pure-MSE ADR-007 comparator); **not submitted yet**
- **Associated ADR**: [`code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (§5 deferred sensitivity sweep over $\lambda_{\text{resp}} \in \{2.0, 5.0, 10.0\}$ and $\lambda_{\text{align}} \in \{0.1, 0.5, 1.0\}$, plus spectral weight $\gamma$ per `mode1_pretext_fold0.md`), [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (unchanged masking policy), and [`ADR-001`](../../design/ADR-001-subject-disjoint-split-and-selection.md) (validation-only hyperparameter selection)
- **Target Thesis Section**: Chapter 4 (Experiments — Stage-2 composite objective hyperparameter sensitivity on respiratory spectral rate precision, zero-shot correlation, and encoder gradient balance).

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `code/core/multimae.py`, `code/runners/{run_pretrain.py,run_eval_recon.py,run_partition.py}`, `code/scripts/hpc/{submit_pretrain_chain.sh,submit_pretrain_sweep.sbatch,submit_pretrain_sweep.sh}`, `code/scripts/project/compare_recon_arms.py`, `code/notes/design/{ADR-001,ADR-007,ADR-008,ADR-009}-*.md`, `code/notes/plan/features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md`, `code/notes/eval/baselines/tir_resp/{README.md,mode1_pretext_fold0.md,multimae_style_panel.md}` + `artifacts/*_fold0_summary.json`.
> - **Active stage and runner**: Stage 2 pre-training via `code/runners/run_pretrain.py` using `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` verbatim plus explicit CLI overrides (`--resp_loss_spectral_weight`, `--signal_weight`, `--align_weight`) — **zero new YAML files needed**.
> - **Falsifiable hypothesis**: On the Fold-0 ADR-008 anchor (`A0`: `signal_weight = 5.0`, `alpha/beta/gamma = 1.0/2.0/1.0`, `align_weight = 0.5`), waveform correlation and variance are healthy (`TIR-200` `r_masked = +0.3256`, `Var(ŷ) = 0.4716`; `TIR-900` `r_masked = +0.3819`, `Var(ŷ) = 0.6518`), but dominant breathing-rate error fails ADR-008's `> 3.0 bpm` threshold (`4.92 bpm` in `TIR-200`, `3.66 bpm` in `TIR-900`). A structured one-factor-at-a-time (OFAT) sweep over spectral weight $\gamma \in \{1.0, 2.0, 4.0\}$ (targeted rate lever), physiological loss weight $\lambda_{\text{resp}} \in \{2.0, 5.0, 10.0\}$, and alignment weight $\lambda_{\text{align}} \in \{0.1, 0.5, 1.0\}$ (6 new runs, reusing `A0` as the shared center point) will test whether emphasizing band-limited spectral supervision or rebalancing $\lambda_{\text{resp}}$ / $\lambda_{\text{align}}$ lowers breathing-rate error without hurting correlation or starving visual reconstruction (`mse_tir`).
> - **Leakage firewall (ADR-001)**: All 6 sweep arms are ranked and selected **strictly on the Fold-0 `val` role (14 subjects)** — never on `test`. Because `run_eval_recon.py` currently accepts `--split {test,corpus}`, selection uses `--split corpus --subjects <14_val_ids>` (or `--split val` after a 5-line helper addition matching `run_probe_masking_baselines.py`). Fold-0 `test` is scored **once** on the single `val`-selected winner only.
> - **Prerequisite**: Run `EXP-20261128-01` (matched pure-MSE ADR-007 Fold-0 comparator) **before** launching Blocks 2–3 so the `grad_ratio` baseline is calibrated first (`mode1_pretext_fold0.md` §"What this justifies doing next").

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Every executed ADR-008 / ADR-017 Stage-2 run has used a single hand-picked weight tuple (`signal_weight = 5.0`, `alpha = 1.0`, `beta = 2.0`, `gamma = 1.0`, `align_weight = 0.5`). On Fold 0, that anchor (`A0`) eliminated flat-line collapse (`Var(ŷ) = 0.4716` in `TIR-200`, `0.6518` in `TIR-900`) and achieved genuine content-driven sensing (`r_masked = +0.3256` / `+0.3819` vs. `+0.0823` rolled-TIR control), yet missed ADR-008's spectral peak error threshold (`4.92 bpm` / `3.66 bpm`, both inside the `> 3.0 bpm` failure band vs. `≤ 1.5 bpm` target). Three distinct static weight knobs control that trade-off:
  1. **Block 1 — Spectral weight $\gamma =$ `resp_loss_spectral_weight` $\in \{2.0, 4.0\}$ (highest priority):** Directly amplifies the band-limited `[0.10, 0.60] Hz` PSD L1 penalty relative to MSE (`1.0`) and Pearson (`2.0`). Hypothesis: raising $\gamma$ sharpens dominant-frequency alignment on 8 s clips (lowering `peak_err_bpm`) without starving `mse_tir`, though overly large $\gamma$ may trade off time-domain phase (`r_masked`).
  2. **Block 2 — Physiological multiplier $\lambda_{\text{resp}} =$ `signal_weight` $\in \{2.0, 10.0\}$ (ADR-008 §5):** Scales the entire composite respiration objective against visual MSE (`1.0`). Hypothesis: `2.0` tests whether lower physiological gradient pressure improves visual encoder features (`mse_tir`) without hurting respiration sensing; `10.0` tests whether stronger respiration emphasis helps or causes `mse_tir` starvation (`> 2×` pure-MSE baseline).
  3. **Block 3 — Cross-modal InfoNCE weight $\lambda_{\text{align}} =$ `align_weight` $\in \{0.1, 1.0\}$ (ADR-008 §5):** Scales Mode-2 direct encoder alignment. Hypothesis: `0.1` tests whether gentler alignment preserves fine-grained visual/waveform detail; `1.0` tests whether stronger contrastive alignment improves Mode-1 zero-shot transfer (`K_resp = 0`).
  4. **Why OFAT instead of a full $3 \times 3 \times 3$ grid:** Each 150-epoch Fold-0 run costs ~21.7 GPU-hours (4× A100). A full 27-arm Cartesian grid (~585 GPU-hours) is unjustified on one fold before Stage-3 validation. Anchoring on the already-completed `A0` cuts the sweep to **6 new runs (~130 GPU-hours)**, executed block-by-block so unhelpful directions stop early.
- **Comparison Baseline (Anchor `A0`, already measured — 0 extra GPU-hours)**: [`code/notes/eval/baselines/tir_resp/`](../../eval/baselines/tir_resp/README.md) — Fold-0 ADR-008 arm (`checkpoint-0149.pth`, `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, `partition.json` `digest` = `dc80d46c…`, 28 assigned test subjects → 27 scored held-out test subjects / 213 sessions / 1,742 clips, 5 repeats, `--batch_size 16`, `--seed 0`; 4-decimal `Var(ŷ)` + CIs sourced from `code/notes/eval/baselines/tir_resp/artifacts/*_fold0_summary.json`):
  - **Training diagnostics (epoch 149):** `mse_tir = 0.769`, `mse_resp = 0.220`, `resp_pearson = 0.127`, `resp_spectral = 0.213`, Phase-II median `grad_ratio = 66.5`.
  - **Mode-1 `TIR-200` (`200/0`, `test`):** subject-median `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716 [0.4571, 0.5299]`, `peak_err_bpm = 4.92 bpm [4.01, 5.61]`, MSE mean `0.9794 z²`.
  - **Remote sensing `TIR-900` (`900/0`, `test`):** subject-median `r_masked = +0.3819 [+0.2731, +0.5349]`, `Var(ŷ) = 0.6518 [0.6237, 0.7102]`, `peak_err_bpm = 3.66 bpm [1.83, 3.66]`.
  - **Content control `TIR-900-rolled` (`900/0`, `test`):** subject-median `r_masked = +0.0823 [+0.0379, +0.1527]`, `Var(ŷ) = 0.6277 [0.6034, 0.6873]`, `peak_err_bpm = 5.49 bpm [3.66, 5.49]`.
  - **Anchor `A0` on Fold-0 `val` (14 subjects):** *Not yet scored* — must be scored once with the exact same `val`-role probe command before ranking sweep arms against it (Step 8.1, ~5 min on 1 GPU).
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reusing the existing offline TIR-ROI pixel cache (`--roi_cache`, ADR-011) and 1000 Hz respiration session cache (`--resp_cache`, ADR-003).
- **Expected Delta (pre-registered `val`-role promotion rules)**:
  - **Primary rate-improvement win (Block 1 target):** A sweep arm beats `A0` on Fold-0 **`val`** if subject-median `peak_err_bpm` drops by **`≥ 1.0 bpm`** on `TIR-200` (and/or `TIR-900`), while `r_masked` does not drop by more than `0.02`, `Var(ŷ)` stays `≥ 0.45`, `mse < mse_const`, and converged `mse_tir` does not degrade by `> 10%` vs. `A0` (`0.769` → cap `≤ 0.846`).
  - **Primary correlation-improvement win:** A sweep arm beats `A0` on Fold-0 **`val`** if paired `Δ r_masked (arm − A0) ≥ +0.03` on `TIR-200` and/or `TIR-900` (with post-hoc 14-subject 95% bootstrap CI `> 0`), `peak_err_bpm` does not worsen by `> 0.5 bpm`, `Var(ŷ) ≥ 0.45`, and `mse_tir ≤ 0.846`.
  - **Visual-starvation abort:** Any arm whose epoch-149 `mse_tir` exceeds `1.5×` `A0` (`> 1.15`) or `2×` the matched pure-MSE ADR-007 baseline (`EXP-20261128-01`) is rejected regardless of respiration score (ADR-008 §4).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. **No new YAML files are created.** Every sweep arm uses `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` verbatim and overrides only its target weight(s) via CLI flags (`--resp_loss_spectral_weight`, `--signal_weight`, `--align_weight`).*

- **Stage**: Stage 2 pre-training (Fold 0 only for weight selection; 5-fold Stage-2 + Stage-3 adoption follow-up only for the single winning tuple if it clears `val` and `test` gates)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config (used verbatim for all arms)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261129_adr008_sweep_smoke/`
  - HPC Fold-0 sweep root: `$WORK_SCRATCH/exp_20261129_adr008_sweep/<arm_id>/fold0/stage2/`
  - HPC Fold-0 probe reports: `$PROJ_DIR/output/eval/exp_20261129_adr008_sweep/<arm_id>/`
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; pre-fetched once via `bash scripts/hpc/download_weights.sh`).
- **Sweep Matrix (all other keys byte-identical to `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`)**:

| Block | Arm ID | `signal_weight` ($\lambda_{\text{resp}}$) | `resp_loss_mse_weight` ($\alpha$) | `resp_loss_pearson_weight` ($\beta$) | `resp_loss_spectral_weight` ($\gamma$) | `align_weight` ($\lambda_{\text{align}}$) | Exact CLI override vs. `adr008.yaml` | GPU-h (Fold 0) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Anchor | `A0` *(done)* | `5.0` | `1.0` | `2.0` | `1.0` | `0.5` | *(already trained: `adr008_2stream_fold0`)* | `0` |
| **1. Spectral** | `S1` | `5.0` | `1.0` | `2.0` | **`2.0`** | `0.5` | `--resp_loss_spectral_weight 2.0` | ~21.7 |
| **1. Spectral** | `S2` | `5.0` | `1.0` | `2.0` | **`4.0`** | `0.5` | `--resp_loss_spectral_weight 4.0` | ~21.7 |
| **2. Resp Weight** | `W1` | **`2.0`** | `1.0` | `2.0` | `1.0` | `0.5` | `--signal_weight 2.0` | ~21.7 |
| **2. Resp Weight** | `W2` | **`10.0`** | `1.0` | `2.0` | `1.0` | `0.5` | `--signal_weight 10.0` | ~21.7 |
| **3. Align Weight** | `L1` | `5.0` | `1.0` | `2.0` | `1.0` | **`0.1`** | `--align_weight 0.1` | ~21.7 |
| **3. Align Weight** | `L2` | `5.0` | `1.0` | `2.0` | `1.0` | **`1.0`** | `--align_weight 1.0` | ~21.7 |
| **4. Combo** *(opt.)* | `C1` | $\lambda_{\text{resp}}^*$ | `1.0` | `2.0` | $\gamma^*$ | $\lambda_{\text{align}}^*$ | *(only if ≥ 2 blocks beat `A0` on `val`)* | ~21.7 |

- **Recommended Execution Order (staged to save GPU-hours):**
  1. Finish `EXP-20261128-01` (pure-MSE ADR-007 Fold 0) first.
  2. Score `A0` on Fold-0 **`val`** (Step 8.1).
  3. Run **Block 1 (`S1`, `S2`)** first (directly targets the `> 3.0 bpm` rate failure).
  4. Run **Block 2 (`W1`, `W2`)** and **Block 3 (`L1`, `L2`)** next; run **Block 4 (`C1`)** only if multiple blocks produce independent gains on `val`.

- **Held-Fixed Base Parameters (inherited verbatim from `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`)**:

```yaml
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
spectral_f_min: 0.10
spectral_f_max: 0.60
spectral_n_fft: 0
align_proj_dim: 128
align_temperature: 0.07
align_core_weight: 1.0
align_gather_ddp: true
grad_balance_freq: 50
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

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, raw BP4D+ tree paired with `--roi_cache` and `--resp_cache`).
- **Subjects/Sessions/Windows**:
  - Fold-0 partition (`split_seed=42`, `split_stratify=sex`): `partition.json` assigns 97 `train` / **14 `val`** / **28 `test`** subjects (`digest = dc80d46c…`, mirrored as `masking.json` → `run.role_digest` and `metrics.jsonl` → `role_digest`).
  - Verified Fold-0 `val` corpus (from `adr017_floor_probe_fold0_val.md`): **14 subjects / 1,194 clips**.
  - Verified Fold-0 `test` corpus (from `mode1_pretext_fold0.md`): 28 assigned → **27 scored test subjects / 213 sessions / 1,742 clips** (1 assigned test subject yields 0 valid clips after `tir_roi` / `resp_cache` gates).
- **Partition**: `<EXP_ROOT>/<arm_id>/fold0/partition.json` (write-once via `runners/run_partition.py`; assert `digest == dc80d46c…` matches `A0` on every arm).
- **Split Policy & Leakage Firewall (ADR-001)**:
  - `train` (97 subjects): gradient updates only.
  - `val` (14 subjects): **sole role permitted for ranking and selecting among `A0, S1, S2, W1, W2, L1, L2, (C1)`**.
  - `test` (28 assigned / 27 scored subjects): **never loaded during training or sweep ranking**; scored **once** only for the single `val`-selected winning arm.
- **Cache Dependencies**: Existing `$WORK_SCRATCH/tir_roi_cache` (ADR-011) and `$WORK_SCRATCH/resp_cache` (ADR-003).
- **Selection Rule**: Within each arm, `val_select: fixed_epoch` (`checkpoint-0149.pth`, epoch 149 = all 150). Across arms, select strictly on Fold-0 **`val`** zero-shot probes (§5), never on total `val_loss` (which is non-comparable across different loss weights; ADR-008 §4).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir` (3-channel false-colour thermal ROI), `[B, 3, 50, 96, 96]` → `(25, 6, 6)` tubelet grid (`36` tubes × `25` tokens = `900` tokens).
- **Physiological Stream**: `resp` (1-D respiration waveform), `[B, 1, 8000]` at `1000 Hz`, `sig_kernel = 32` → `250` tokens (`32 ms` each).
- **ROI Contract**: `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''` (12-point `nose_mouth`), `max_sway_px: 40`.
- **Time Alignment**: $\frac{32}{1000} = 0.032\ \text{s}$ and $\frac{2 \cdot 4}{25} = 0.320\ \text{s}$ ($R = 10$ exact).
- **Normalisation**: Dataset-side `physio_norm: zscore`; model-side `target_norm` pinned to `'none'`.
- **Checkpoint Compatibility**: Every sweep arm has `alpha > 0, beta > 0, gamma > 0, align_weight > 0` → identical `103,906,080` parameters (including `1,378,048` Stage-2-only InfoNCE projection parameters dropped cleanly on Stage-3 transfer). Changing any weight inside an existing `<EXP_ROOT>` is refused on resume (`masking.json['objective']` guard), so **every arm MUST have its own `<EXP_ROOT>/<arm_id>`**.

---

## 5. Evaluation Contract

Three strictly separated evaluation layers enforce ADR-001 (no selection on `test`) and ADR-009 (Stage-3 gating):

1. **Layer 1 — Fold-0 `val` Sweep Selection (`14` subjects, `1,194` clips, `runners/run_eval_recon.py`)**:
   - **Important tooling note:** `run_eval_recon.py` currently declares `--split` with `choices=('test', 'corpus')` (no `'val'` choice yet). Until `'val'` is added to `run_eval_recon.py` (using `protocol.load_plan(a.partition).roles['val']`, matching `run_probe_masking_baselines.py`), run `val`-role probes with `--split corpus --subjects "$VAL_SUBJECTS"` where `VAL_SUBJECTS` is extracted directly from `fold0/partition.json['roles']['val']` (14 IDs).
   - **Probes per arm (1× A100 via Slurm, never on login node):** `mode1` (`TIR-200`: `--kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden`), `remote_sensing` (`TIR-900`: `--kept_tir 1.0 --resp_probe hidden --exempt_budget`), and `remote_sensing_tir_rolled` (`TIR-900-rolled`: `+ --ablate_stream tir --ablate_mode roll`), all with `--repeats 5 --batch_size 16 --seed 0 --preload --pretext_metrics --interp_baseline --data_checkpoint "$A0_CKPT"`.
   - **Mask identity contract:** Pinning `--batch_size 16`, `--seed 0`, and `--data_checkpoint "$A0_CKPT"` guarantees identical clip ordering and identical per-batch `placement_generator` draws across all arms (since `run_eval_recon.py` re-seeds per batch and does not record `batch_size` in JSON).
   - **Paired arm comparison (`scripts/project/compare_recon_arms.py`):** Compares each arm against `A0` on the identical `1,194` `val` clips for `r_masked`, `peak_err_bpm`, `var_hat`, and `mse`. `compare_recon_arms.py` reports **per-clip paired `mean_delta ± se_delta`, `t`, win/loss/tie counts, and `per_subject_median_delta` (no built-in bootstrap)**; post-hoc 14-subject 95% bootstrap CIs (2,000 resamples, seed 0) are computed from `per_subject_median_delta` for reporting.
   - **Training-side observables:** Compare epoch-149 raw `mse_tir`, raw `mse_resp`, `resp_pearson`, `resp_spectral`, `loss_align`, and Phase-II median `grad_ratio_resp_to_tir` across arms (never total `loss` / `val_loss`).
2. **Layer 2 — One-Shot Fold-0 `test` Confirmation (`27` scored subjects / `1,742` clips, winner ONLY)**:
   - Run **only** on the single arm selected by Layer 1 (if any arm beats `A0`), using `--split test --repeats 5 --batch_size 16 --seed 0 --preload --pretext_metrics --interp_baseline --data_checkpoint "$A0_CKPT"` on `TIR-200`, `TIR-900`, and `TIR-900-rolled`, then paired `compare_recon_arms.py` vs. `A0`'s archived Fold-0 `test` reports.
3. **Layer 3 — Downstream Stage-3 Go/No-Go (ADR-009, follow-up)**:
   - **Primary Tier 1:** Session-assembled `band_limited_pearson` (`0.10–0.60 Hz`, Hann overlap-add against `resp_cache`), plain `pearson`, `mae_bpm`.
   - **Tier 2 Spectral:** `psd_mae`, `dominant_freq_error_hz`, `hf_power_rel`, single-tone template win fraction (`> 50%` subjects).
   - **Tier 3 Physiological (HRV):** **Not applicable** (BP ≥ 30 s only).
   - **Adoption gate:** Only a 5-fold Stage-3 comparison against the matched ADR-007 pure-MSE baseline (`Δ >= +0.02`, 95% CI > 0) authorizes changing the thesis default.

- **Numerical Gates**:

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| G1 (Smoke & Contract) | Startup banners, manifest & role digest | `0` NaN/Inf, `[B, 200, 768]`, `[objective]` prints exact overridden weights, `[objective] OFF-ADR-008` does **NOT** fire, `masking.json['objective']` records exact arm tuple, `partition.json` `digest` & `masking.json` `run.role_digest` == `dc80d46c…` | Local smoke + HPC Link 1 per arm |
| G2 (Visual Non-Starvation) | Converged raw `mse_tir` (epoch 149) | `mse_tir <= 0.846` (`<= 1.10 × A0`'s `0.769`); abort/reject any arm with `mse_tir > 1.15` (`1.5× A0`) or `> 2×` ADR-007 pure-MSE | Fold-0 Stage-2 epoch 149 |
| G3 (`val` Sweep Winner Selection) | `peak_err_bpm`, `r_masked`, `Var(ŷ)`, `mse` vs. `mse_const` on `TIR-200` & `TIR-900` | Promote over `A0` iff either (a) `peak_err_bpm` improves by `≥ 1.0 bpm` with `Δ r_masked >= −0.02`, `Var(ŷ) >= 0.45`, `mse < mse_const`; OR (b) paired `Δ r_masked >= +0.03` (14-subject 95% CI > 0) with `Δ peak_err_bpm <= +0.5 bpm` and `Var(ŷ) >= 0.45` | Fold-0 **`val`** (14 subjects, 1,194 clips, 5 draws) |
| G4 (One-Shot `test` Check) | Paired `Δ (winner − A0)` on `TIR-200`, `TIR-900`, `TIR-900-rolled` | Winner reproduces direction of G3 gain on `test` without rolled-control inflation | Fold-0 **`test`** (27 scored subjects, 1,742 clips; winner ONLY) |
| G5 (Downstream Adoption, follow-up) | Pooled 5-fold Stage-3 `Δ band_limited_pearson` | `>= +0.02` (95% CI > 0) vs. matched pure-MSE ADR-007 & `> 50%` subjects beat single-tone template | All 5 folds Stage-3 `test` (ADR-009) |

---

## 6. Resource Envelope

- **Hardware**:
  - Stage-2 pre-training (per arm): Lichtenberg HPC `acc_short` 13-link chain via `scripts/hpc/submit_pretrain_chain.sh`, 1 node, `gpu:a100:4`, `ntasks=4`, `cpus-per-task=16`, `--mem-per-cpu=1G`, `TIME=00:25:00`.
  - Fold-0 `val` / `test` probes: 1× A100 via Slurm (`acc_short`, `cpus-per-task=8`, `--mem-per-cpu=16G`, `time=01:00:00`). **Never run on a login node** (`AGENTS.md` §2).
- **Peak VRAM Cap**: **Measured G12 baseline (`code/notes/plan/features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md`, 2026-11-25)** — ADR-008 measured **3.80 GB allocated / 4.82 GB reserved** at `2.03 s/it` (batch 8, Tesla T4 15 GB, FP32, `103,906,080` params). Changing scalar loss weights adds `0` parameters and `0` activation memory; batch-16 A100-40GB VRAM matches `A0`.
- **Batch Size**: `16` per GPU (`64` global across 4 GPUs; peak `lr = 3.75e-5` after 10-epoch warmup).
- **Workers**: `8` per rank via `env_hpc.sh` (`0` in local smoke).
- **Expected Runtime & Total Budget**:
  - Per arm (150 epochs, 4× A100): **~5.4 wall-clock hours (~21.7 GPU-hours)** across 13 `acc_short` links (measured on `A0`).
  - Per block (2 arms): **~43.4 GPU-hours** + ~0.4 GPU-h for `val` probes.
  - Full 6-arm OFAT sweep (Blocks 1–3): **~130 GPU-hours** (+ ~22 GPU-h if optional `C1` runs).
- **Abort Rule**:
  - Any `NaN`/`Inf` loss, CUDA OOM, or `digest` / `run.role_digest` mismatch vs. `dc80d46c…`.
  - `[objective] OFF-ADR-008` fires (indicates an accidental zero weight).
  - `mse_tir` diverges (`> 1.5× A0` by epoch 50) — stop chaining remaining links for that arm immediately to save GPU-hours.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment before launching any sweep arm (verifying CLI override propagation and `masking.json['objective']` recording):

```bash
# Test CLI override of spectral weight (S1 example: gamma=2.0)
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml \
  --resp_loss_spectral_weight 2.0 \
  --exp_root /tmp/exp_20261129_sweep_smoke_S1 --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 \
  --num_workers 0 --max_entries 16 --batch_size 4 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261129_sweep_smoke_S1/out
```

- **Success Condition**: Exit code `0`, `0` NaN/Inf, `[objective]` banner prints `alpha=1 beta=2 gamma=2  lambda_resp=5 ... lambda_align=0.5`, `[objective] OFF-ADR-008` does **not** fire, and `masking.json['objective']['resp_loss_spectral_weight'] == 2.0`.

---

## 8. HPC and Full Run *(Ready — Do NOT Submit Until `EXP-20261128-01` Finishes & Approved)*

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`.

### Step 8.1 — Score Anchor `A0` on Fold-0 `val` (1× A100 Slurm job, prerequisite baseline for `val` ranking)

Extract the 14 Fold-0 `val` subject IDs directly from `A0`'s `partition.json` (zero risk of touching `test`):

```bash
A0_ROOT="/work/scratch/ne95ocyg/pretrain/adr008_2stream_fold0"
A0_CKPT="$A0_ROOT/fold0/stage2/checkpoints/checkpoint-0149.pth"
VAL_SUBJECTS=$(python -c "import json; print(','.join(json.load(open('$A0_ROOT/fold0/partition.json'))['roles']['val']))")
echo "[val subjects] $VAL_SUBJECTS"
```

Submit a 1-GPU Slurm job (never on a login node) running `run_eval_recon.py` on `TIR-200`, `TIR-900`, and `TIR-900-rolled` with:
`--split corpus --subjects "$VAL_SUBJECTS" --repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics --interp_baseline --data_checkpoint "$A0_CKPT"`
*(or `--split val` once `val` is added to `run_eval_recon.py --split` choices).*

### Step 8.2 — Launch Block 1 (Spectral Weight $\gamma \in \{2.0, 4.0\}$) — Dry-Run First

```bash
# Dry-run S1 (gamma = 2.0); remove DRY_RUN=1 when ready to submit
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr008_sweep/S1_gamma2" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --resp_loss_spectral_weight 2.0

# S2 (gamma = 4.0)
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261129_adr008_sweep/S2_gamma4" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh --resp_loss_spectral_weight 4.0
```

### Step 8.3 — Launch Block 2 ($\lambda_{\text{resp}} \in \{2.0, 10.0\}$) & Block 3 ($\lambda_{\text{align}} \in \{0.1, 1.0\}$)

Same `submit_pretrain_chain.sh` template with distinct `EXP_ROOT` per arm and the single trailing override from the §2 table:
- `W1_lam2`: `--signal_weight 2.0`
- `W2_lam10`: `--signal_weight 10.0`
- `L1_align0p1`: `--align_weight 0.1`
- `L2_align1p0`: `--align_weight 1.0`

*(Wait to confirm Link 1 writes `partition.json` `digest == dc80d46c…` and clean `masking.json['objective']` on each arm.)*

### Step 8.4 — Fold-0 `val` Evaluation & Paired Ranking (CPU `compare_recon_arms.py` after 1-GPU Slurm probes)

For each completed arm, run the exact same 3 `val`-role probes (`TIR-200`, `TIR-900`, `TIR-900-rolled` with `--data_checkpoint "$A0_CKPT" --batch_size 16 --seed 0 --repeats 5 --pretext_metrics --interp_baseline`) via 1-GPU Slurm, then compare paired against `A0` on `val`:

```bash
for metric in peak_err_bpm r_masked var_hat mse; do
  python -m scripts.project.compare_recon_arms \
    --a "../output/eval/exp_20261129_adr008_sweep/A0/val_mode1_fold0.json" \
    --b "../output/eval/exp_20261129_adr008_sweep/<arm_id>/val_mode1_fold0.json" \
    --metric "$metric" \
    --out "../output/eval/exp_20261129_adr008_sweep/<arm_id>/val_vs_A0_mode1_${metric}.json"
done
```

### Step 8.5 — One-Shot Fold-0 `test` Check (Winner ONLY)

Only after G3 selects a single winning arm on `val`, evaluate that single checkpoint once on Fold-0 **`test`** (`--split test --data_checkpoint "$A0_CKPT" --batch_size 16 --seed 0 --repeats 5 --pretext_metrics --interp_baseline`) via 1-GPU Slurm and pair against `A0`'s archived Fold-0 `test` reports.

---

## 9. Decision, Rollback, and Reporting

- **Accept (Stage-2 Default Candidate):** A sweep arm clears G1, G2, G3 (`val`), and G4 (`test`), demonstrating lower spectral peak error (`≥ 1.0 bpm` drop) and/or higher correlation (`≥ +0.03`) without starving `mse_tir`. Promote that tuple into the Stage-3 5-fold Go/No-Go comparison (G5) against pure-MSE ADR-007 before updating `ADR-008` defaults.
- **Retain `A0` (`5.0 / 1.0 / 0.5`):** If no arm clears G3 on `val` (all deltas within noise or trade off rate against correlation/`mse_tir`), stop immediately, keep `A0` unchanged, and move directly to Stage-3 evaluation — avoiding further Stage-2 tuning.
- **Rollback:** None required; all arms use CLI overrides on top of `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml`, leaving the shipped YAML untouched.
- **Stop/Retire Rule:** If Block 1 (`S1`, `S2`) shows zero `val` improvement in `peak_err_bpm` (e.g., stays `> 4.5 bpm` on `TIR-200`), note that 8 s single-clip FFT peak error is likely bounded by window length / encoder temporal resolution rather than loss weighting, and consider skipping Block 2–3 in favour of Stage-3 session-level evaluation (ADR-009 30 s windows).
- **Reproducibility Artifacts:** `git rev-parse HEAD`, exact CLI command per arm, `partition.json` `digest` (`dc80d46c…`), `masking.json` (`objective.*`, `run.role_digest`), `metrics.jsonl` (`role_digest`), `sha256sum checkpoint-0149.pth`, Slurm job IDs, `val` probe JSONs, paired `val_vs_A0_*.json` reports, and (winner only) one-shot `test` JSONs.
- **Outcome Record:** Do **not** record measured results here. Land verified sweep tables and conclusions under `code/notes/eval/baselines/tir_resp/adr008_weight_sweep_fold0.md`.
