# EXP-20261204-04: Stage-3 Downstream Supervised Waveform Reconstruction — Proving Stage-2 Multimodal Pre-Training Value (`ADR-001` / `ADR-009` / `ADR-015`)

- **Experiment ID**: `EXP-20261204-04`
- **Author**: LeqiaoP1
- **Status**: Draft
- **Associated ADR**: [`ADR-001`](../../design/ADR-001-subject-disjoint-split-and-selection.md) (5-fold subject-disjoint split & single-shot test lock), [`ADR-003`](../../design/ADR-003-resp-session-cache-artefact.md) (`1000 Hz` `sat9.95-0.5s` single-space respiration reference), [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware masking), [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (Stage-2 composite objective + InfoNCE), [`ADR-009`](../../design/ADR-009-resp-waveform-evaluation-protocol.md) (gating subject-level Hann overlap-add evaluation), [`ADR-015`](../../design/ADR-015-stage3-waveform-regression-and-joint-loss.md) (`MultiModalWaveformRegressor`, `load_stage2_encoder`, `WaveformJointLoss`), [`ADR-016`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (`bf16` mixed precision with FP32 `WaveformJointLoss`)
- **Target Thesis Section**: Chapter 4 (Experiments — **Gating downstream evaluation** answering the core thesis question: *Does Stage-2 multimodal TIR+RESP pre-training measurably improve unseen-subject contactless respiration waveform reconstruction over Stage-1 `videomae:k400` direct fine-tuning, and which Stage-2 objective transfers best?*)

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: Fine-tuning `MultiModalWaveformRegressor` (`streams = tir`, `target = resp`, unmasked 900-token TIR ROI → 8 s / 8,000-sample continuous respiration waveform under FP32 `WaveformJointLoss = Huber + Pearson + MR-STFT`) on **clean `ADR-001` folds** (`0..4`, ~135 unique held-out subjects) directly tests whether Stage-2 multimodal pre-training transfers stronger respiratory-thermal encoder representations (`adapters.tir.*`, `positions.tir.pos_embed`, `enc_blocks.*`, `enc_norm.*`) than fine-tuning directly from Stage-1 **`videomae:k400`** (`S1`). Because Stage 3 discards all Stage-2 decoders and `align_proj.*` heads (`head_init = none`), trains end-to-end on all 900 unmasked TIR tokens, and applies uniform `WaveformJointLoss` supervision across every arm, it provides the **only gating, deployment-faithful verdict (`ADR-009`)** on Stage 2's overall value and on the tie between Stage-2 `sw = 1.0` objectives.
- **Arm Ladder (all arms evaluated on bit-identical `ADR-001` fold partitions, `split_seed = 42`, `split_stratify = sex`)**:

| Arm ID | Encoder Initialization (`--finetune`) | Purpose |
| :--- | :--- | :--- |
| **`S0`** *(optional lower anchor)* | `''` (random init) | Quantifies total gain from pre-training (Stage 1 + Stage 2) |
| **`S1` (Primary Comparator)** | `videomae:k400` (Stage-1 VideoMAE-Base directly; `load_pretrained_encoder` maps `patch_embed → adapters.tir`) | **No-Stage-2 baseline** — isolates the pure downstream value of Stage-2 multimodal pre-training (`S2 − S1`) |
| **`S2-A`** | Clean `ADR-001` Stage-2 **`pure_mse_sw1`** (`stage2_budget_tir_resp_2stream_anatomy.yaml` + `--signal_weight 1.0`) | Tests Stage-2 Pure MSE transfer (strongest Stage-2 `mse_tir`, `Var(ŷ)`, and mean `r_masked`) |
| **`S2-B`** | Clean `ADR-001` Stage-2 **`adr008_sw1_align05`** (`stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` + `--signal_weight 1.0 --align_weight 0.5`) | Tests Stage-2 Composite + InfoNCE transfer (best Stage-2 calibration, stability, and direct pre-decoder `z_tir` alignment) |
| **`S2-C`** *(conditional)* | Clean `ADR-001` Stage-2 **`pure_mse_sw1_align05`** (`EXP-20261204-03` winner check) | Include if `pure_mse_sw1_align05` beats or ties `S2-A`/`S2-B` on the `ADR-019` 2×2 grid |

  *(Important `ADR-019` I8 boundary: `ADR-019` 5-repeat sweep checkpoints under `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/` carry `report_poolable: false` and are refused by `run_waveform.py` (`assert_not_adr019_downstream`). Each promoted Stage-2 arm `S2-*` must therefore train its own clean `ADR-001` `<exp_root>/fold<k>/stage2/` checkpoints first — ~25 min/fold on 4× A100 under `bf16`.)*

- **Comparison Baseline**:
  - **Primary paired comparator**: Arm `S1` (`videomae:k400` direct Stage-3 fine-tuning) trained and evaluated on the identical 5-fold `ADR-001` partitions and `sat9.95-0.5s` `1000 Hz` `resp_cache`.
  - **Historical non-comparable reference**: Legacy 100 Hz / `temporal_stride = 2` / pre-Huber archive in `code/notes/eval/archive/tir_resp/resp_5fold_cv_96respgrid.md` (different reference lineage and geometry; never pooled or subtracted against this study).
- **Data Lineage**: `data_set: tir_roi_resp` (`build_tir_roi_finetune_dataset`), reading `--roi_cache` (`tirroi_nose_mouth_pad0.10_square_window-hull_clip8s_src726x480_native_v3_fa9f91bdd5`, `ADR-011`) and `--resp_cache` (`respgrid_src1000_fs1000_sat9.95-0.5s_flat0.3-5s_run8s_v1_3f1f08e91f`, `ADR-003`).
- **Expected Delta**: Pre-registered gating outcomes measured via `run_evaluate_kfold.py` (`ADR-009`) over all 5 subject-disjoint folds (~135 unique held-out test subjects):
  - **Stage-2 Value Gate (`S2* − S1`)**: Paired subject-median `band_limited_pearson` (`0.10–0.60 Hz`) gain **`Δ >= +0.020`** with 95% paired subject bootstrap CI strictly `> 0`, **or** breathing-rate `mae_bpm` reduction **`<= -0.50 bpm`** (CI `< 0`) without degrading `band_limited_pearson`, while maintaining higher `% subjects > single_tone_template` than `S1`.
  - **Stage-2 Objective Winner (`S2-A` vs. `S2-B` [vs. `S2-C`])**: Highest pooled subject-median `band_limited_pearson`, verified by paired subject-level bootstrap difference (`2,000` resamples, `seed = 0`) and stratified across `ADR-010` distortion tiers (`low` / `moderate` / `high`).

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. Zero new YAML file is required.*

- **Stage**: Clean `ADR-001` Stage-2 pre-training (`S2-*` arms only) → **Stage-3 waveform fine-tuning (`S1`, `S2-*`)** → offline `ADR-009` session/subject/k-fold evaluation
- **Runners**:
  - Partitioning: `code/runners/run_partition.py`
  - Stage 2 (`S2-*` arms only): `code/runners/run_pretrain.py`
  - Stage 3 (all arms): `code/runners/run_waveform.py`
  - Offline `ADR-009` evaluation: `code/runners/run_evaluate_kfold.py`
- **Base Config (Stage 3)**: [`code/configs/finetune/resp_tir_roi_hpc.yaml`](../../../configs/finetune/resp_tir_roi_hpc.yaml)
- **Output Artifacts Directories (one clean `ADR-001` root per arm, identical `fold<k>/partition.json` digests)**:
  - Local smoke: `/tmp/exp_20261204_stage3_smoke/`
  - HPC `S1` (`videomae:k400` direct): `$WORK_SCRATCH/exp_20261204_stage3_s1_videomae/`
  - HPC `S2-A` (`pure_mse_sw1` → Stage 3): `$WORK_SCRATCH/exp_20261204_stage3_s2_pure_mse_sw1/`
  - HPC `S2-B` (`adr008_sw1_align05` → Stage 3): `$WORK_SCRATCH/exp_20261204_stage3_s2_adr008_sw1_align05/`
  - *(Optional `S2-C`)*: `$WORK_SCRATCH/exp_20261204_stage3_s2_pure_mse_sw1_align05/`
- **Initial Checkpoint**:
  - `S1`: `--finetune videomae:k400` (auto-resolved from `/home/ne95ocyg/models/initial/videomae_base_patch16_224.pth`; `load_pretrained_encoder` copies `148` encoder tensors including `patch_embed → adapters.tir`, `0` skipped).
  - `S2-*`: `--finetune <EXP_ROOT>/fold<k>/stage2/checkpoints/checkpoint-0149.pth` (verified per fold against `partition_digest`, `ROI_CONTRACT_KEYS`, and `resp_cache_key`).
- **Explicit Stage-3 Parameter Overrides (vs. `configs/finetune/resp_tir_roi_hpc.yaml` — aligning to the `ADR-007/008` `1000 Hz` / `temporal_stride = 4` geometry)**:

```yaml
# Geometry & cache alignment to ADR-007/008 Stage-2 encoders (mandatory!)
temporal_stride: 4              # was: 2  (50 frames -> 25 tubelets x 36 tubes = 900 tokens; matches Stage-2 pos_embed)
fs: 1000.0                      # was: 100 (matches active sat9.95-0.5s 1000 Hz resp_cache; output_len = 8000)
sig_kernel: 32                  # was: 16  (matches Stage-2 32 ms signal tokenization)
head_init: none                 # was: transfer (fair random Linear(768 -> 320) head across S1 and S2-*; samples_per_token=320 != sig_kernel=32)
fft_sizes: '1024,2048,4096'     # was: '128,256,512' (1.024–4.096 s at 1000 Hz -> resolves 0.10–0.60 Hz without zero-padding)
min_signal_spread: 0.0          # was: 0.1 (required OFF when --resp_cache is attached)
rail_touch_v: 0.0               # was: 9.900 (required OFF when --resp_cache is attached)
amp_dtype: bf16                 # was: none (ADR-016 CUDA autocast bfloat16; WaveformJointLoss stays FP32 via loss_in_fp32=True)
```

*(Note on `ADR-016` Stage-3 `bf16` scope caveat: `ADR-016` parity was previously verified for Stage 2 only. Before launching all 5 folds in `bf16`, Gate `G0` runs a single-fold sanity check on `S1` Fold 0 comparing `bf16` vs. FP32 convergence/loss health; if any instability or `> 0.01` `val` Pearson drift appears, fall back to `--amp_dtype none` uniformly for all Stage-3 arms.)*

- **Key Held-Fixed Stage-3 Parameters (inherited verbatim from `resp_tir_roi_hpc.yaml`)**:
  - Model & head: `model: project_multimae_base`, `streams: tir`, `target: resp`, `head_style: linear`, `head_hidden: 0`, `input_size: 96`, `tubelet: 2,16,16`, `clip_duration: 8.0`, `fps: 25.0`, `clip_stride: 2.0` (`75%` Hann overlap-add density), `physio_norm: zscore`.
  - ROI contract: `roi_padding: 0.10`, `crop_rule: square`, `max_sway_px: 40`, `roi_landmarks: ''`.
  - Loss (`ADR-015` §2.3): `alpha: 1.0`, `beta: 1.0`, `gamma: 1.0`, `huber_beta: 1.0`, `eval_band: '0.1,0.6'`.
  - Optimization & schedule: `epochs: 150`, `batch_size: 16`, `opt: adamw`, `lr: 1e-4`, `min_lr: 1e-6`, `warmup_epochs: 5`, `weight_decay: 0.05`, `clip_grad: 5.0`, `eval_freq: 5`, `val_select: fixed_epoch`, `val_criterion: joint_loss`, `save_preds: true`, `split_seed: 42`, `split_stratify: sex`.

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys.

---

## 3. Data and Split Provenance (`ADR-001` & `ADR-003`)

- **Dataset**: `data_set: tir_roi_resp` (`build_tir_roi_finetune_dataset`), paired with `--roi_cache` and `--resp_cache`.
- **Subjects/Sessions/Windows**: 5-fold subject-disjoint partition over the TIR-ROI universe (`139` subjects → ~`135` usable subjects with valid `ADR-003` respiration runs; exact per-fold counts verified at run time from `entries.json` and `partition.json`). At `clip_stride = 2.0 s`, `SAT_MIN_S = 0.50 s` yields ~`21,000` corpus windows (`~14,700` train / `~2,100` val / `~4,200` test per fold; exact counts logged at startup).
- **Partition**: `<exp_root>/fold<k>/partition.json` (`k ∈ {0, 1, 2, 3, 4}`), materialized once per arm via `run_partition.py --data_set tir_roi --split_seed 42 --split_stratify sex`. Verify **bit-identical `partition.json` digest** across `S1`, `S2-A`, `S2-B` (and `S2-C`) for every fold `k` (Fold-0 digest `dc80d46cf8e7...`).
- **Fold Scope**:
  - **Phase 1 (Fold-0 verification & `bf16` check)**: Fold `0` only — verifies `G0`/`G1`/`G2` contracts and checks Fold-0 `val` trajectories before committing 5-fold compute.
  - **Phase 2 (Full 5-fold gating CV)**: Folds `0, 1, 2, 3, 4`. Held-out test subjects are never loaded during Stage-2 or Stage-3 training; `--eval_role test` runs once per fold after `checkpoint-0149.pth` is frozen (`ADR-001` I5).
- **Cache Dependencies**:
  - Visual ROI cache: `$WORK_SCRATCH/tir_roi_cache` (`tirroi_nose_mouth_pad0.10_square_window-hull_clip8s_src726x480_native_v3_fa9f91bdd5`)
  - Respiration cache: `$WORK_SCRATCH/resp_cache` (`respgrid_src1000_fs1000_sat9.95-0.5s_flat0.3-5s_run8s_v1_3f1f08e91f`)
- **Selection Rule**: `val_select: fixed_epoch` (`checkpoint-0149.pth`, `eval_freq: 5`, `val_criterion: joint_loss`).

---

## 4. Geometry and Modality Contract

- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]` (`clip_duration = 8.0 s`, `fps = 25.0`, `temporal_stride = 4`, `tubelet = (2, 16, 16)` → `(G_t, G_h, G_w) = (25, 6, 6)` = **`900` unmasked visual tokens**).
- **Physiological Target**: `resp`, `[B, 8000]` (`clip_duration = 8.0 s`, `fs = 1000.0 Hz`, per-clip z-scored). No physiological tokens enter the encoder (`streams = tir` only).
- **ROI Contract (`ROI_CONTRACT_KEYS`)**: `roi_landmarks = ''` (12-point `nose_mouth`), `roi_padding = 0.10`, `input_size = 96`, `crop_rule = square`, `max_sway_px = 40`. Verified hard against Stage-2 checkpoint args by `check_stage2_roi_contract`.
- **Time Alignment**:
  - Visual tubelet span: $\text{tubelet}_t \cdot \text{temporal\_stride} / \text{fps} = 2 \cdot 4 / 25 = 0.320\text{ s}$ (`G_t = 25` steps).
  - Waveform segment per tubelet: $\text{samples\_per\_token} = 8000 / 25 = 320\text{ samples} \implies 320 / 1000 = 0.320\text{ s}$ (exact `1:1` temporal alignment between spatially pooled latent `h[:, g_t, :]` and output slice `[320*g_t : 320*(g_t+1)]`).
- **Normalisation**: Dataset-side `physio_norm: zscore`; visual clip z-score (`ADR-013`).
- **Checkpoint Compatibility**: `load_stage2_encoder` copies `adapters.tir.*`, `positions.tir.pos_embed` (`[1, 900, 768]`), `enc_blocks.*`, and `enc_norm.*`. Stage-2 decoders and `align_proj.*` are ignored cleanly; `waveform_head` (`Linear(768, 320)`) starts random (`head_init = none`) for every arm (`S1`, `S2-A`, `S2-B`).

---

## 5. Evaluation Contract (`ADR-009`)

Evaluated strictly offline on held-out `test` dumps (`preds.npy`, `targets.npy`, `entries.json`) via `runners/run_evaluate_kfold.py --exp_root <EXP_ROOT> --waveform resp --fs 1000 --resp_cache "$WORK_SCRATCH/resp_cache" --band 0.1,0.6 --rate_window_s 30 --rate_tol 0.10`:

- **Primary Tier-1 Metrics (Headline)**:
  - **`band_limited_pearson` (`0.10–0.60 Hz`, ↑ higher better)**: Continuous Hann overlap-add session waveform scored against the `ADR-003` `1000 Hz` `resp_cache` reference (valid mask ANDed with coverage; holes excluded, never zero-filled) → per-subject median → pooled 5-fold subject median with **95% subject-level bootstrap CI** (`2,000` resamples, `seed = 0`).
  - Plain `pearson` (unfiltered, drift contrast only) and **`% subjects beating single_tone_template`**.
- **Tier-2 Rate & Spectral Metrics**:
  - Derived vital sign (`30 s` windows): `mae_bpm` (↓), `rmse_bpm` (↓), `% within 10%` (`rate_tol = 0.10`, ↑), bias (bpm).
  - Spectral & artifact health: `dominant_freq_error_hz` / bpm (↓), `psd_mae` (in-band Welch PSD L1, ↓), `hf_power_rel` vs. `target_hf_power_rel` (artifact/seam check).
  - *(Oracle affine-calibrated amplitude metrics `amp_ratio`, `amp_rel_err`, `mae_affine`, `rmse_affine` are excluded from all headlines and gates per `ADR-009` §2.2.)*
- **Tier-3 Physiological Metrics**: Not applicable (HRV metrics apply to `bp` only per `ADR-009` §2.2).
- **Aggregation & Stratification**: Continuous session → per-subject median → pooled 5-fold subject median [95% CI], plus `per_task` (`T1–T10`) and `per_group` (`low` / `moderate` / `high` per `ADR-010`) breakdowns, plus **paired subject-level bootstrap difference** (`S2* − S1` and `S2-A − S2-B`) across identical held-out subjects.
- **Numerical Gates**:

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| `G0` (Stage-3 `bf16` Sanity) | `S1` Fold-0 `bf16` vs. FP32 `val` `band_limited_pearson` & `0` NaN/Inf | `0` NaN/Inf, `|Δ val band_limited_pearson| <= 0.015`, finite `WaveformJointLoss` (FP32) | Fold 0 `val` (`S1` only, before 5-fold launch) |
| `G1` (Contract & Parity) | `partition_digest`, `ROI_CONTRACT_KEYS`, `resp_cache_key`, `reference_source` | Exact fold-digest match across `S1` & `S2-*`; `0` shape mismatches; `reference_source == 'resp_cache'` (`sat9.95-0.5s`); `0` subject overlap across folds 0–4 | All 5 folds × all arms |
| `G2` (Baseline Sanity) | `band_limited_pearson`, `% subj > single_tone` | Strictly `> 0` (95% CI `> 0`) for every arm; beats constant floor on `> 90%` of subjects | Pooled 5-fold `test` (~135 subjects) |
| `G3` (**Value of Stage 2**) | Paired `Δ(S2* − S1)` on `band_limited_pearson` and `mae_bpm` | **Stage 2 validated** if `Δ band_limited_pearson >= +0.020` (95% paired subject CI `> 0`) **or** `Δ mae_bpm <= -0.50 bpm` (CI `< 0`) with non-inferior `band_limited_pearson` | Pooled 5-fold `test` (~135 paired subjects) |
| `G4` (Stage-2 Winner) | Paired `Δ(S2-A − S2-B)` on `band_limited_pearson`, `mae_bpm`, `psd_mae`, `per_group` | Selects the thesis Stage-2 objective of record (`pure_mse_sw1` vs. `adr008_sw1_align05` [vs. `pure_mse_sw1_align05`]) | Pooled 5-fold `test` (~135 paired subjects) |

---

## 6. Resource Envelope

- **Hardware**: Lichtenberg HPC `acc` / `acc_short`, `1 node × 4 × NVIDIA A100-SXM4-40GB`, `ntasks=4`, `cpus-per-task=16` (`--mem-per-cpu=2G` or `4G`). Never run training or `--eval_role test` on a `log*` login node (`AGENTS.md` §2).
- **Peak VRAM Cap**: Provisional estimate `~9–14 GB` allocated per A100 at `batch_size = 16` under `bf16` (`900` unmasked visual tokens vs. `200` masked tokens in Stage 2; well within `40 GB` A100). If `batch_size = 16` exceeds VRAM in FP32 (`G0`), keep `bf16` or set `batch_size = 8, update_freq = 2` (preserving global batch `64`).
- **Batch Size / Workers**: `batch_size = 16` per GPU (`64` global across 4 GPUs); `num_workers = 8` per rank on HPC (`0` in local smoke).
- **Expected Runtime (provisional estimates on `4 × A100` under `bf16`)**:
  - Clean `ADR-001` Stage 2 (per fold, `150` epochs, `4 s` stride): **~25 min** (~`2.1 h` for 5 folds per `S2-*` arm, measured in `EXP-20261203/1204`).
  - Stage 3 fine-tuning (per fold, `150` epochs, `2 s` stride, `900` unmasked tokens): **~1.5–2.5 h** (~`8–12 h` wall-clock for 5 folds per arm; submit on `acc` partition with `--time=04:00:00` per fold, or run folds `0..4` concurrently across separate fold jobs!).
  - Single-process `--eval_role test` (`1 × A100`): **~3–5 min/fold**.
  - Offline `run_evaluate_kfold.py` (CPU-only): **~1–2 min** per arm.
- **Abort Rule**: Any `NaN`/`Inf` in `WaveformJointLoss` or gradients, CUDA OOM, `ROI_CONTRACT_KEYS` or `partition_digest` mismatch, `ADR-019` checkpoint rejection, or `pos_embed` shape mismatch.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (zero-GPU tests on any host; `--dev_smoke` GPU run only on a compute/workstation GPU, never a `log*` host):

```bash
# 7.1 Zero-data Stage-3 contract & evaluation tests (CPU-only, safe on login node)
pytest tests/test_waveform_model.py tests/test_evaluation_subject.py \
  tests/test_resp_eval_reference.py tests/test_protocol.py \
  tests/test_notes_adr_governance.py -q

# 7.2 Stage-3 --dev_smoke plumbing on S1 (videomae:k400 -> tir -> 1000 Hz resp)
EXP_SMOKE=/tmp/exp_20261204_stage3_smoke
python -u runners/run_partition.py --exp_root "$EXP_SMOKE" --fold 0 \
  --data_set tir_roi --raw_root "$RAW_DATA_PATH" --dev_smoke

python -u runners/run_waveform.py \
  -c configs/finetune/resp_tir_roi_hpc.yaml \
  --exp_root "$EXP_SMOKE" --fold 0 --dev_smoke \
  --raw_root "$RAW_DATA_PATH" \
  --roi_cache "$WORK_SCRATCH/tir_roi_cache" --resp_cache "$WORK_SCRATCH/resp_cache" \
  --finetune videomae:k400 \
  --temporal_stride 4 --fs 1000.0 --sig_kernel 32 --head_init none \
  --fft_sizes 1024,2048,4096 --min_signal_spread 0.0 --rail_touch_v 0.0 \
  --amp_dtype bf16 --epochs 1 --warmup_epochs 0 --eval_freq 1 \
  --num_workers 0 --max_entries 8 --batch_size 2 \
  --output_dir "$EXP_SMOKE/fold0/stage3"

python -u runners/run_waveform.py \
  -c configs/finetune/resp_tir_roi_hpc.yaml \
  --exp_root "$EXP_SMOKE" --fold 0 --dev_smoke \
  --raw_root "$RAW_DATA_PATH" \
  --roi_cache "$WORK_SCRATCH/tir_roi_cache" --resp_cache "$WORK_SCRATCH/resp_cache" \
  --finetune videomae:k400 \
  --temporal_stride 4 --fs 1000.0 --sig_kernel 32 --head_init none \
  --fft_sizes 1024,2048,4096 --min_signal_spread 0.0 --rail_touch_v 0.0 \
  --eval_role test --num_workers 0 --max_entries 8 --batch_size 2 \
  --output_dir "$EXP_SMOKE/fold0/stage3"
```

- **Success Condition**: Exit code `0`, `0` NaN/Inf, `output_len=8000 (320 samples/tubelet token)`, `148` encoder tensors loaded (`patch_embed -> adapters.tir`), `[stft] fft_sizes (1024, 2048, 4096)`, `DROPPED ()`, and `fold0/stage3/test/{preds.npy,targets.npy,entries.json}` written cleanly.

---

## 8. HPC and Full Run

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env`.

### Step 8.1 — Clean `ADR-001` Stage-2 Pre-Training for `S2-A` and `S2-B` (Folds `0..4`)

Use the shipped `scripts/hpc/submit_pretrain_sweep.sh` (one independent `acc_short` 30-min job per fold under `bf16`):

```bash
# S2-A: Pure MSE (signal_weight = 1.0, bf16) across Folds 0..4
EXP_ROOT="$WORK_SCRATCH/exp_20261204_stage3_s2_pure_mse_sw1" \
FOLDS="0 1 2 3 4" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
PARTITION="acc_short" TIME="00:30:00" GPU_TYPE="a100" GPUS=4 \
bash scripts/hpc/submit_pretrain_sweep.sh --amp_dtype bf16 --signal_weight 1.0 --grad_balance_freq 50

# S2-B: ADR-008 Full (signal_weight = 1.0, align_weight = 0.5, bf16) across Folds 0..4
EXP_ROOT="$WORK_SCRATCH/exp_20261204_stage3_s2_adr008_sw1_align05" \
FOLDS="0 1 2 3 4" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
PARTITION="acc_short" TIME="00:30:00" GPU_TYPE="a100" GPUS=4 \
bash scripts/hpc/submit_pretrain_sweep.sh --amp_dtype bf16 --signal_weight 1.0 --align_weight 0.5
```

*(For `S1`, materialize identical `fold<0..4>/partition.json` records once on a login node via `run_partition.py` — zero Stage-2 GPU time required:)*

```bash
for k in 0 1 2 3 4; do
  python runners/run_partition.py \
    --exp_root "$WORK_SCRATCH/exp_20261204_stage3_s1_videomae" --fold "$k" \
    --data_set tir_roi --raw_root "$RAW_DATA_PATH" --split_seed 42 --split_stratify sex
done
```

### Step 8.2 — Stage-3 Fine-Tuning & Single-Shot `test` Dump (Per Fold `k ∈ {0..4}`)

Launch each arm's fold `k` via a dedicated 4× A100 Slurm job (`acc`, `--time=04:00:00`) calling `runners/run_waveform.py` with the verified Stage-3 overrides (start with **Fold 0 first** to pass Gate `G0`, then launch Folds `1..4`):

```bash
# Shared Stage-3 flags (matched 1000 Hz / temporal_stride=4 / sat9.95-0.5s contract)
S3_COMMON=(
  -c configs/finetune/resp_tir_roi_hpc.yaml
  --data_set tir_roi_resp
  --raw_root "$RAW_DATA_PATH"
  --roi_cache "$WORK_SCRATCH/tir_roi_cache"
  --resp_cache "$WORK_SCRATCH/resp_cache"
  --temporal_stride 4 --fs 1000.0 --sig_kernel 32 --head_init none
  --fft_sizes 1024,2048,4096 --min_signal_spread 0.0 --rail_touch_v 0.0
  --amp_dtype bf16 --epochs 150 --batch_size 16 --num_workers 8
)

# Train (4x A100 DDP via srun --ntasks=4):
#   S1:   --exp_root $WORK_SCRATCH/exp_20261204_stage3_s1_videomae          --finetune videomae:k400
#   S2-A: --exp_root $WORK_SCRATCH/exp_20261204_stage3_s2_pure_mse_sw1     --finetune <EXP_ROOT>/fold<k>/stage2/checkpoints/checkpoint-0149.pth
#   S2-B: --exp_root $WORK_SCRATCH/exp_20261204_stage3_s2_adr008_sw1_align05 --finetune <EXP_ROOT>/fold<k>/stage2/checkpoints/checkpoint-0149.pth
srun --ntasks=4 --ntasks-per-node=4 python -u runners/run_waveform.py \
  "${S3_COMMON[@]}" --exp_root "$EXP_ROOT" --fold "$k" \
  --finetune "$FINETUNE_CKPT" --output_dir "$EXP_ROOT/fold${k}/stage3"

# Single-shot held-out test dump (1x A100, single process, FP32 eval):
python -u runners/run_waveform.py \
  "${S3_COMMON[@]}" --amp_dtype none --exp_root "$EXP_ROOT" --fold "$k" \
  --finetune "$FINETUNE_CKPT" --output_dir "$EXP_ROOT/fold${k}/stage3" \
  --eval_role test
```

*(Note: `scripts/hpc/submit_sweep.sbatch` runs folds sequentially on `acc_long` with `rtx6000:4` and legacy `CFG2`/`CFG3` defaults. For faster turnaround on `a100:4`, submit per-fold Stage-3 jobs on `acc` or add a small `submit_stage3_fold.sbatch` wrapper that executes the two commands above.)*

### Step 8.3 — Pooled 5-Fold `ADR-009` Evaluation (CPU-Only on Login Node)

```bash
for EXP_ROOT in \
  "$WORK_SCRATCH/exp_20261204_stage3_s1_videomae" \
  "$WORK_SCRATCH/exp_20261204_stage3_s2_pure_mse_sw1" \
  "$WORK_SCRATCH/exp_20261204_stage3_s2_adr008_sw1_align05"; do
  python runners/run_evaluate_kfold.py \
    --exp_root "$EXP_ROOT" \
    --waveform resp \
    --fs 1000 \
    --resp_cache "$WORK_SCRATCH/resp_cache" \
    --band 0.1,0.6 \
    --rate_window_s 30 \
    --rate_tol 0.10 \
    --out "$EXP_ROOT/kfold_adr009_resp.json"
done
```

---

## 9. Decision, Rollback, and Reporting

- **Accept (Stage 2 Validated)**: Any `S2-*` arm clears Gate `G3` (`Δ band_limited_pearson(S2* − S1) >= +0.020` with 95% paired subject CI `> 0`, or `Δ mae_bpm <= -0.50 bpm` with CI `< 0` and non-inferior correlation) across all 5 pooled folds (~135 unique held-out subjects). Promote the winning Stage-2 arm from `G4` as the thesis system of record.
- **Retain for Analysis (Stage 2 Neutral / Narrowed by Fine-Tuning)**: If `|Δ(S2* − S1)| < 0.020` (or CI spans `0`) on full 100% supervised fine-tuning, report the result honestly alongside **low-label / frozen-encoder probes** (e.g., 10–25% labeled training subjects or `freeze_encoder()` linear probing), where self-supervised pre-training value is classically clearest, and check `per_group` (`high` distortion tier `T6–T10`) for robustness gains.
- **Rollback**: None required — zero YAML or code edits; all Stage-3 geometry alignments are explicit CLI flags on top of `configs/finetune/resp_tir_roi_hpc.yaml`.
- **Stop/Retire Rule**: If Fold-0 `G0` shows `bf16` instability (`NaN`/`Inf` or `> 0.015` `val` Pearson gap vs. FP32), stop and re-run Stage 3 in FP32 (`--amp_dtype none`) uniformly across all arms.
- **Reproducibility Artifacts**: `git rev-parse HEAD`, all 5 `fold<k>/partition.json` digests (verified identical across arms), Stage-2 and Stage-3 `checkpoint-0149.pth` SHA-256 digests, `selection.json`, `fold<k>/stage3/test/{preds.npy,targets.npy,entries.json}`, and pooled `kfold_adr009_resp.json` + paired subject-bootstrap contrast JSONs.
- **Outcome Record**: Do **not** populate measured outcomes here. Land verified results under `code/notes/eval/baselines/tir_resp/stage3_value_of_stage2_5fold.md` once complete.
