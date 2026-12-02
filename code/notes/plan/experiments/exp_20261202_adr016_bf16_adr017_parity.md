# EXP-20261202-01: Fold-0 `bf16` Mixed-Precision Throughput & RESP Reconstruction Parity on the 2-Stream ADR-008 + ADR-017 Arm

- **Experiment ID**: `EXP-20261202-01`
- **Author**: LeqiaoP1
- **Status**: **Completed — Accepted (2026-12-02)** — Stage-2 pre-training (`57928166`, `57932769`, `57936209`), matched FP32 + Fix-A benchmark (`57945965`), and Fold-0 `val` 5-condition probes (`57940069`, `57940127`) all finished cleanly; verified outcomes landed in [`code/notes/eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md`](../../eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md) and `ADR-016` promoted to `Accepted`.
- **Associated ADR**: [`code/notes/design/ADR-016-mixed-precision-and-ddp-accumulation.md`](../../design/ADR-016-mixed-precision-and-ddp-accumulation.md) (primary — satisfies Criterion 3 HPC GPU adoption gate), [`ADR-017`](../../design/ADR-017-masked-span-physio-placement.md) (`masked_span` physio placement), [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (composite respiration objective & InfoNCE), [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) (two-stream anatomy-aware constant-budget masking), [`ADR-001`](../../design/ADR-001-subject-disjoint-split-and-selection.md) (subject-disjoint Fold-0 validation-only evaluation)
- **Target Thesis Section**: Chapter 4 (Experiments — compute efficiency & numerical parity of A100 `bf16` mixed precision on Stage-2 multimodal pre-training)

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/notes/GLOSSARY.md`; `code/notes/design/ADR-016-mixed-precision-and-ddp-accumulation.md`; `code/notes/plan/features/ADR-016-mixed-precision-and-ddp-accumulation-plan.md`; `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`; `code/utils/native_scaler.py`; `code/utils/checkpoint.py`; `code/engines/{pretrain.py,finetune.py,au_probe.py}`; `code/core/{blocks.py,criterion.py,multimae.py,resp_composite.py,align_infonce.py,input_adapters.py}`; `code/runners/{_common.py,run_pretrain.py}`; `code/scripts/hpc/{submit_pretrain_chain.sh,submit_pretrain_sweep.sbatch,submit_pretrain_sweep.sh,submit_adr017_probes.sbatch,submit_exp_20261130_val_probes.sbatch}`; `code/notes/eval/baselines/tir_resp/adr017_pretext_fold0.md`; recent 4×A100 FP32 logs `code/logs/adr001_pretrain_57831621.out` and `code/logs/adr001_pretrain_57831624.out`.
> - **Pre-existing HPC `bf16` record**: **zero runs** — across 992 Slurm logs under `code/logs/`, all 195 `[amp]` lines record `amp_dtype=none` (FP32). This experiment is the first GPU execution of ADR-016 on Lichtenberg A100 nodes.
> - **Active stage and runner**: Stage-2 pre-training via `code/runners/run_pretrain.py` using `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` **verbatim** plus one CLI override: `--amp_dtype bf16`. **Zero new YAML files are required.**
> - **Two-stage design**: Stage 1 runs a **single** 25-minute `acc_short` link (~25–35 epochs) as an early stop-gate for throughput, VRAM, and loss/gradient stability. Stage 2 completes the remaining epochs to 150 and runs paired Fold-0 `val` reconstruction/inpainting probes against the existing FP32 anchor `M0` **only if** Stage 1 clears its speedup and stability gates.

---

## 0. Mandatory Pre-Run Code Prerequisites (Completed 2026-12-02 — Gate G0 PASS)

Code audit against ADR-016 surfaced **two mixed-precision defects** in the active Stage-2 path plus a missing `no_sync()` test. All three items are now **implemented and verified** (`compileall` clean; `pytest`: **1,004 passed**, including 24 in `tests/test_amp.py` and 39 in `tests/test_adr008_composite_objective.py`):

1. **Backward & optimizer step scoped outside `autocast_context` (fixed)**:
   - Updated `code/engines/pretrain.py` and `code/engines/au_probe.py` so `with autocast_context(amp_config):` wraps only the forward/loss call inside `model.no_sync()`, exiting before `loss.backward()`, gradient clipping, and `optimizer.step()` (matching `code/engines/finetune.py`).
2. **FP32 loss & InfoNCE matmul guarded with `torch.autocast(..., enabled=False)` (fixed)**:
   - Wrapped `symmetric_infonce` (`code/core/align_infonce.py`) and `MaskedPearsonLoss`, `BandLimitedSpectralLoss`, and `CompositeRespLoss.forward` (`code/core/resp_composite.py`) in `torch.autocast(device_type=..., enabled=False)` so cosine logits at `tau = 0.07`, Pearson correlation, and rFFT/PSD terms cannot be downcast under CUDA/CPU autocast (ADR-008 §2.4 contract 4, ADR-016 R4).
3. **Unit tests added (`code/tests/test_amp.py`, `code/tests/test_adr008_composite_objective.py`)**:
   - Verified `autocast` is enabled during forward and disabled during `loss_scaler(...)` / backward across `pretrain`, `finetune`, and `au_probe`.
   - Verified DDP `no_sync()` is entered on non-final micro-steps under `update_freq > 1` (and never entered under `update_freq == 1`) across all three engines.
   - Verified `symmetric_infonce` computes FP32 logits with autocast disabled (bit-identical to FP32 reference) and `CompositeRespLoss` outputs FP32 scalars under `float16`/`bfloat16` autocast.

Commit these changes and record the commit hash in §9 before submitting Step 8.2.

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**:
  1. **Throughput (compute acceleration bounded by data wait)**: On Lichtenberg A100 (`sm_80`), the 2-stream ViT-Base encoder/decoder (`core/blocks.py` uses `F.scaled_dot_product_attention`, `nn.Linear`, `Conv3d`/`Conv1d`) runs FP32 without Tensor Core `bf16` / FlashAttention kernels when `amp_dtype=none`. Recent 4×A100 FP32 logs for this exact architecture (`code/logs/adr001_pretrain_57831621.out`, `57831624.out`, `batch_size=16`/GPU) measure:
     - median step time `0.656 s/it` (`~75 s/epoch`), split into **`0.464 s/it` compute (71 %)** and **`0.191 s/it` data wait (29 %)** (mean data wait is higher at `0.642 s/it` due to cold-cache first epochs per link);
     - peak device memory **`6.78 GB` allocated / `11.03 GB` reserved** per 40 GB A100.
     Enabling `--amp_dtype bf16` should accelerate the compute portion by `~1.5–2.2×`, yielding a realistic Amdahl-bounded **~1.25–1.60× steady-state epoch speedup** (`~75 s → ~47–60 s/epoch`) and lower activation VRAM, reducing the number of 25-minute `acc_short` chain links and re-run overhead per 150-epoch fold.
  2. **Numerical & waveform parity**: Because `bf16` preserves FP32's 8-bit exponent range (no `GradScaler` needed), keeps FP32 master weights and AdamW states, keeps ADR-017 `masked_span` placement invariant (integer/boolean indices), keeps ADR-008 composite respiration losses (`MaskedMSELoss`, `MaskedPearsonLoss`, `BandLimitedSpectralLoss` rFFT) and `symmetric_infonce` in FP32 (after §0), and runs all validation/probe inference in FP32, `bf16` quantization noise on `pred_masked` (`~0.004–0.015` in z-score units) is `~30–100×` smaller than current respiration reconstruction RMSE (`~0.40–0.48`). Therefore, a 150-epoch `bf16` run should achieve **statistical non-inferiority** against the FP32 anchor `M0` on both Mode-2 `masked_span` respiration inpainting (`respmax`, `mid`) and Mode-1 / remote-sensing reconstruction (`TIR-200`, `TIR-900`).
- **Comparison Baseline (already trained — `0` extra GPU-h)**:
  - **Primary FP32 anchor `M0`**: completed Fold-0 ADR-017 `masked_span` run (`stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`, `amp_dtype=none`, `checkpoint-0149.pth` sha256 `6c80aa4e4327…`, `partition.json` `digest = dc80d46c…`).
    - Recorded Fold-0 **`test`** probe metrics in [`code/notes/eval/baselines/tir_resp/adr017_pretext_fold0.md`](../../eval/baselines/tir_resp/adr017_pretext_fold0.md) (27 held-out subjects / 1,742 clips, 5 repeats, seed 0):
      - `respmax` 100/100 `masked_span`: `r_masked = +0.8595 [+0.8408, +0.8805]`, `mse = 0.2289`, `Var(ŷ) = 0.6919`, `peak_err_bpm = 3.43 [3.20, 3.78]` (vs `np.interp` `r = +0.4408`, `mse = 1.1987`).
      - `mid` 125/75 `masked_span`: `r_masked = +0.8063 [+0.7648, +0.8540]`, `mse = 0.3115`, `Var(ŷ) = 0.6807`, `peak_err_bpm = 3.78` (vs `np.interp` `r = +0.3446`, `mse = 1.3280`).
      - Mode-1 `TIR-200`: `r_masked = +0.3299 [+0.1964, +0.3850]`, `mse = 1.0082`, `Var(ŷ) = 0.4861`, `peak_err_bpm = 4.81 [3.66, 5.72]`.
      - `TIR-900` remote sensing: `r_masked = +0.4601 [+0.3248, +0.5436]`, `mse = 0.8903`, `Var(ŷ) = 0.5217`, `peak_err_bpm = 3.66 [1.83, 3.66]`.
      - `TIR-900-rolled` control: `r_masked = +0.1044 [+0.0459, +0.1285]`, `mse = 1.3829`, `Var(ŷ) = 0.5424`, `peak_err_bpm = 5.49`.
    - Existing Fold-0 **`val`** probe JSONs for `M0` (14 subjects / 1,194 clips, job `57791169`, `COMPLETED`): `output/eval/exp_20261130_adr017_lowsigw_fold0/val/val_M0/` (reused directly for paired `val` comparison in Layer 2 — zero re-scoring needed if present on disk).
    - Reference FP32 4×A100 speed & memory: `~0.656 s/it` median (`~0.464 s` compute + `~0.191 s` data), `~75 s/epoch`, `6.78 GB` peak allocated / `11.03 GB` peak reserved VRAM.
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), offline TIR-ROI cache (`--roi_cache`, ADR-011) + 1000 Hz respiration cache (`--resp_cache`, ADR-003), identical Fold-0 partition (`digest = dc80d46c…`).
- **Expected Delta** *(thresholds marked `⟦proposed⟧` are plan-defined adoption gates)*:
  - **Speedup (Stage 1 gate `⟦proposed⟧`)**: steady-state 4×A100 epoch wall time `≤ 0.83 × FP32` (`≥ 1.20×` end-to-end speedup, i.e. `≤ ~62 s/epoch` steady-state), OR compute-only time `time - data` `≤ 0.71 × FP32` (`≥ 1.40×` compute speedup) if I/O jitter is high; peak allocated VRAM `≤ 5.5 GB` (`≥ ~20%` reduction vs `6.78 GB`).
  - **Waveform parity (Stage 2 gates `⟦proposed⟧`)**: on Fold-0 `val` paired against `M0` (same 1,194 clips, same 5 mask draws, seed 0), `B1 − M0` shows non-inferiority across **both** Mode-2 inpainting (`respmax`, `mid`) and Mode-1 / remote reconstruction (`TIR-200`, `TIR-900`): `Δ r_masked ≥ −0.015`, `Δ peak_err_bpm ≤ +0.50 bpm`, `Var(ŷ)` within `±0.05` of `M0`, `mse_tir` within `±5%` of `M0`, and `model − np.interp` 95% CI strictly `> 0`.

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. No new YAML file is created: `stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` is used verbatim with **one** CLI override.*

- **Stage**: Stage 2 pre-training (Fold 0 only; Stage 3 out of scope — this protocol gates ADR-016 `bf16` adoption for Stage-2 sweeps)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config (verbatim)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261202_adr016_bf16_smoke/`
  - HPC run: `$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017/fold0/stage2/`
  - HPC probe reports: `$PROJ_DIR/output/eval/exp_20261202_adr016_bf16_adr017_fold0/`
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; pre-fetched under `models/initial/`).
- **Explicit Parameter Overrides (complete delta vs. `M0`)**:

```yaml
# ONLY active parameter change vs. stage2_budget_tir_resp_2stream_anatomy_adr017.yaml,
# passed on the command line via submit_pretrain_chain.sh trailing args:
amp_dtype: bf16          # was: none (FP32). Enables CUDA torch.autocast(bfloat16)
                         # with GradScaler OFF (ADR-016).
```

*Held fixed, byte-identical to `M0` (`stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`): `streams: tir,resp`, `model: project_multimae_base` (`103,906,080` params), `physio_placement: masked_span`, `physio_gap_min_tokens: 63`, `physio_gap_max_tokens: 125`, `signal_weight: 5.0`, `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 2.0`, `resp_loss_spectral_weight: 1.0`, `align_weight: 0.5`, `align_proj_dim: 128`, `align_temperature: 0.07`, `align_gather_ddp: true`, `grad_balance_freq: 50`, `n_budget: 200`, `spatial_sampling: anatomy_aware`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10`, `virtual_sensing_warmup_epochs: 20`, `epochs: 150`, `batch_size: 16`, `save_ckpt_freq: 10`, `opt: adamw`, `blr: 1.5e-4`, `warmup_epochs: 10`, `eval_freq: 5`, `val_select: fixed_epoch`, `split_seed: 42`, `split_stratify: sex`.*

| Arm | Status | `amp_dtype` | Exact CLI override vs. `adr017.yaml` | Params | Est. GPU-h (4×A100) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **`M0`** (FP32 anchor) | Done (`checkpoint-0149.pth`, sha256 `6c80aa4e4327…`) | `none` | *(none)* | `103,906,080` | `0` |
| **`B1`** (this arm — Stage 1 probe) | New (Link 1 only, 25 min) | `bf16` | `--amp_dtype bf16` | `103,906,080` | `~1.7` |
| **`B1`** (this arm — Stage 2 completion) | Conditional on Stage 1 PASS | `bf16` | `--amp_dtype bf16` (resume same `EXP_ROOT`) | `103,906,080` | `~12–15` *(est.)* |

*Important (`--epochs 150` from Link 1)*: Stage 1 keeps `--epochs 150` (not `--epochs 10`) so that the LR cosine schedule matches `M0` step-for-step and Link 1 checkpoints can be seamlessly resumed by Stage 2 in the same `EXP_ROOT` without wasting compute. Because `checkpoint.py` records `'amp_dtype': 'bf16'`, never omit `--amp_dtype bf16` on resume links (a mismatch prints `[amp] WARNING: ...` and switches precision mid-run).

---

## 3. Data and Split Provenance

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, raw BP4D+ tree + `--roi_cache` + `--resp_cache`).
- **Subjects/Sessions/Windows** (Fold 0, `split_seed = 42`, `split_stratify = sex`):
  - `97` `train` / **`14` `val`** (1,194 clips) / `28` assigned (`27` scored) `test` subjects (213 sessions, 1,742 clips).
- **Partition**: `$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017/fold0/partition.json` — must match `M0`'s `digest = dc80d46cf8e7…` (verified on Link 1).
- **Split Policy**: Subject-disjoint train/val/test roles (ADR-001). Test subjects are never loaded during Stage-2 training or Stage-2 `val` ranking.
- **Fold Scope**: Fold 0 only (parity & throughput gate). Multi-fold sweeps adopt `--amp_dtype bf16` only after Gate G3 passes.
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` (ADR-011) and `$WORK_SCRATCH/resp_cache` (ADR-003). Both already built and verified on Lichtenberg.
- **Selection Rule**: `val_select: fixed_epoch` (`checkpoint-0149.pth`), `val_criterion: joint_loss`, `eval_freq: 5` (runs `evaluate_pretrain` in FP32 without autocast).

---

## 4. Geometry and Modality Contract

Inherited verbatim from `stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` (ADR-007 §2.2, ADR-017 §2):

- **Visual Stream**: `tir`, `[B, 3, 50, 96, 96]` (false-colour 3-channel thermal ROI, `tubelet = (2, 16, 16)`, `6×6 = 36` spatial tubes × `25` temporal steps = `900` tokens).
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`fs = 1000.0 Hz`, `clip_duration = 8.0 s`, `sig_kernel = 32` → `250` tokens, `32 ms`/token).
- **ROI Contract**: `roi_padding = 0.10`, `crop_rule = square`, `roi_landmarks = ''` (12-point nose+mouth preset), `max_sway_px = 40`.
- **Time Alignment**:
  $$\frac{\text{sig\_kernel}}{fs} = \frac{32}{1000} = 0.032\text{ s}, \qquad \frac{\text{tubelet}_t \cdot \text{temporal\_stride}}{fps} = \frac{2 \times 4}{25} = 0.320\text{ s} = 10 \times 0.032\text{ s}$$
  (`R = 10` respiration tokens per visual tubelet; `N_s = 250`, `G_t = 25`).
- **Normalisation**: Dataset-side `physio_norm: zscore` per clip (`target_norm` pinned to `'none'`); visual `zscore_clip` (ADR-013) runs in FP32 inside `MultiModalMAE.forward`.
- **Checkpoint Compatibility**: `B1` checkpoints store FP32 master weights plus `'amp_dtype': 'bf16'`. They are 100 % shape- and loader-compatible with FP32 `run_eval_recon.py` and Stage-3 `load_stage2_encoder`.

---

## 5. Evaluation Contract

### Layer 1 — Stage 1 Fast Gate (Link 1, 4×A100, 25 min)

Measured directly from Link 1 Slurm stdout (`code/logs/adr001_pretrain_<jobid>.out`) and `metrics.jsonl`, compared against `M0`'s early epochs:
- **Throughput**: steady-state median `s/it` (`time`), data wait (`data`), compute (`time - data`), and steady-state `Total time` per epoch (excluding epoch 0 cold-cache bootstrap).
- **Memory**: peak allocated and reserved VRAM (`[resource]` line if completed, or `nvidia-smi` / `max_memory_allocated` logged per epoch).
- **Numerical stability**: zero NaN/Inf in `loss`, `grad_norm`, `resp_mse`, `resp_pearson`, `resp_spectral`, `loss_align`, and `grad_ratio_resp_to_tir`; epoch-5/10/15 FP32 validation loss (`val_loss`) and `mse_tir`/`mse_resp` tracking `M0`'s FP32 curve without divergence.

### Layer 2 — Stage 2 Full 150-Epoch Parity (`val` Role, 14 Subjects / 1,194 Clips)

Evaluated in **FP32** via `runners/run_eval_recon.py` (`--split corpus --subjects <14 val ids>`, `--repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics --gap_min_tokens 63 --gap_max_tokens 125`) across all five conditions:
1. `respmax_masked_span` (`--kept_tir 0.111 --kept_resp 0.40 --resp_probe masked_span --interp_baseline`) — Mode-2 inpainting
2. `mid_masked_span` (`--kept_tir 0.139 --kept_resp 0.30 --resp_probe masked_span --interp_baseline`) — Mode-2 inpainting
3. `mode1` (`--kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden`) — Mode-1 `TIR-200` reconstruction
4. `remote_sensing` (`--kept_tir 1.0 --resp_probe hidden --exempt_budget`) — `TIR-900` remote reconstruction
5. `remote_sensing_tir_rolled` (`remote_sensing` + `--ablate_stream tir --ablate_mode roll`) — content-destruction control

- **Primary Tier 1 Metrics**: paired clip-aligned subject-median `Δ r_masked (B1 − M0)` (higher is better), `Var(ŷ)` (collapse guard), `mse` (lower is better), and epoch-149 `mse_tir`.
- **Tier 2 Spectral Metrics**: paired subject-median `Δ peak_err_bpm (B1 − M0)` (lower is better; in-band `[0.10, 0.60]` Hz).
- **Tier 3 Physiological Metrics**: Not applicable in Stage 2 (no Stage-3 waveform fine-tuning in this protocol).
- **Aggregation**: Per-clip delta (`B1 − M0`, matched on `subject + session + t_start` via `scripts/project/compare_recon_arms.py`) → per-subject median → median and 95 % bootstrap CI across the 14 `val` subjects (2,000 resamples, seed 0).

### Numerical Gates (`⟦proposed⟧` unless anchored by ADR-016/ADR-017)

| Gate | Stage | Metric | Required Threshold | Measurement Scope |
| :--- | :--- | :--- | ---: | :--- |
| **G0** | Pre-run | Unit tests (`test_amp.py`, `test_adr008_composite_objective.py`) | 100 % pass incl. §0 fixes (backward outside autocast, FP32 InfoNCE matmul, DDP `no_sync`) | CPU test suite |
| **G1a** | Stage 1 | Startup & stability (`[amp]` banner, finiteness) | `[amp] amp_dtype=bf16 ... loss scaler OFF`; **0** NaN/Inf steps; `partition.json` `digest == dc80d46c…` | Link 1 (4×A100, 25 min) |
| **G1b** | Stage 1 | Steady-state speedup `⟦proposed⟧` | Steady-state epoch time `≤ 0.83 × M0` (`≥ 1.20×` speedup) **or** compute-only `(time − data) ≤ 0.71 × M0` (`≥ 1.40×`) | Link 1 steady-state epochs (excl. epoch 0) |
| **G1c** | Stage 1 | Early validation curve parity `⟦proposed⟧` | Epoch-10 `val_loss`, `mse_tir`, `mse_resp` within `±5%` of `M0` FP32 | Link 1 FP32 `evaluate_pretrain` |
| **G2a** | Stage 2 | Mode-2 inpainting parity (`respmax` & `mid`) `⟦proposed⟧` | Paired `Δ r_masked (B1 − M0) ≥ −0.015`, `Δ peak_err_bpm ≤ +0.50 bpm`, `Var(ŷ) ≥ 0.60`, and `model − np.interp` 95 % CI `> 0` (ADR-017 G2) | Fold-0 `val` (14 subjects / 1,194 clips) |
| **G2b** | Stage 2 | Mode-1 & remote reconstruction parity (`TIR-200`, `TIR-900`) `⟦proposed⟧` | Paired `Δ r_masked (B1 − M0) ≥ −0.015`, `Δ peak_err_bpm ≤ +0.50 bpm`, `Var(ŷ) ≥ 0.45`, and `r_masked(TIR-900) − r_masked(TIR-900-rolled) ≥ +0.20` | Fold-0 `val` (14 subjects / 1,194 clips) |
| **G2c** | Stage 2 | Visual & memory check `⟦proposed⟧` | Epoch-149 `mse_tir` within `±5%` of `M0`; peak allocated VRAM `< 6.78 GB` (FP32 baseline) | Fold-0 Stage 2 completion |

---

## 6. Resource Envelope

- **Hardware**: Lichtenberg HPC `acc_short`, `4 × A100` (`--gres=gpu:a100:4 --ntasks=4 --ntasks-per-node=4 --cpus-per-task=16 --mem-per-cpu=1G`). Probes on `1 × A100` (`--cpus-per-task=8 --mem-per-cpu=16G`, `≤ 00:25:00` to avoid LUA promotion to `acc`).
- **Peak VRAM Cap**: `≤ 6.78 GB` allocated / `≤ 11.03 GB` reserved per GPU (FP32 measured ceiling on 40 GB A100; provisional `bf16` expectation `~4.0–5.5 GB` allocated).
- **Batch Size**: `16` per GPU (`64` global — identical to `M0` so LR and batch statistics do not confound precision).
- **Workers**: `8` per rank (default in `run_pretrain.py` / `adr017.yaml`).
- **Expected Runtime**:
  - Stage 1 (Link 1 probe): `1 × 25 min` on 4×A100 (`~1.7 GPU-h`).
  - Stage 2 (completion to epoch 149, conditional): estimated `~8–10` additional 25-min links (`~13–17 GPU-h`, vs `~13–15` links / `~22 GPU-h` for FP32 `M0`), plus `~0.4 GPU-h` for Fold-0 `val` probes (split into two 25-min jobs if needed).
- **Abort Rule**: Abort immediately on any NaN/Inf loss or gradient, CUDA dtype/autocast error, `partition_digest` mismatch, or if Stage 1 measures `< 1.15×` compute speedup (indicating `bf16` brings negligible gain on this geometry).

---

## 7. Local Smoke Verification

Run from `code/` after landing the §0 fixes (CPU-only verifies tests and fail-soft; 1-GPU WSL verifies real CUDA `bf16` autocast kernels):

```bash
# 1. Unit tests (CPU)
../.env/bin/python -m pytest tests/test_amp.py tests/test_adr008_composite_objective.py -v

# 2. Bounded end-to-end smoke of the exact adr017 arm with --amp_dtype bf16
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml \
  --exp_root /tmp/exp_20261202_adr016_bf16_smoke --fold 0 --dev_smoke \
  --amp_dtype bf16 \
  --epochs 1 --warmup_epochs 0 --virtual_sensing_warmup_epochs 0 \
  --max_entries 16 --batch_size 4 --num_workers 0 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261202_adr016_bf16_smoke/out
```

- **Success Condition**: Exit 0; `[amp]` banner matches device (`bf16` on CUDA, fail-soft notice on CPU); finite `loss`, `resp_mse`, `resp_pearson`, `resp_spectral`, `loss_align`, and `grad_ratio_resp_to_tir`; saved checkpoint records `'amp_dtype'`.
- **Recorded Artifacts**: Smoke stdout log, `/tmp/exp_20261202_adr016_bf16_smoke/out/checkpoints/checkpoint-0000.pth`, and `masking.json`.

---

## 8. HPC and Full Run

All commands run from `code/` on a login node after `source scripts/env_hpc.sh && activate_project_env` (never run training/probes directly on `log*`).

### Step 8.1 — Dry-run Stage 1 (login node, zero GPU)

```bash
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=1 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh \
  --amp_dtype bf16
```

### Step 8.2 — Launch Stage 1 (1-link throughput & early stability gate, 4×A100, 25 min)

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=1 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh \
  --amp_dtype bf16
```

Inspect Link 1 stdout (`code/logs/adr001_pretrain_<jobid>.out`) before proceeding:
- Verify `[amp] amp_dtype=bf16 (autocast torch.bfloat16 on cuda, loss scaler OFF)`.
- Verify `partition.json` `digest == dc80d46c…` and no `[amp] WARNING` / NaN / Inf.
- Compute steady-state median `time`, `data`, `time - data`, and `Total time` per epoch vs. `M0`, and check Gate G1b / G1c.

### Step 8.3 — Complete Stage 2 to 150 epochs (ONLY if Gates G1a–G1c pass)

Resume the **same** `EXP_ROOT` (size `LINKS` from Link 1's measured epochs/link, typically `LINKS=9` if `~30` epochs/link):

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=9 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh \
  --amp_dtype bf16
```

### Step 8.4 — Fold-0 `val` probes in FP32 (1×A100, split `≤ 00:25:00` per job)

Reuses `scripts/hpc/submit_exp_20261130_val_probes.sbatch` by overriding `CKPT_N1` and `OUT_DIR` (or passing `ARMS=N1` aliased to `B1`'s checkpoint, keeping `M0`'s existing `val` JSONs from job `57791169` untouched):

```bash
B1_CKPT="$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017/fold0/stage2/checkpoints/checkpoint-0149.pth"
B1_OUT="$PROJ_DIR/output/eval/exp_20261202_adr016_bf16_adr017_fold0/val"

ARMS="N1" CKPT_N1="$B1_CKPT" OUT_DIR="$B1_OUT" \
CONDS="respmax_masked_span mid_masked_span mode1" \
sbatch --partition=acc_short --time=00:25:00 \
  scripts/hpc/submit_exp_20261130_val_probes.sbatch

ARMS="N1" CKPT_N1="$B1_CKPT" OUT_DIR="$B1_OUT" \
CONDS="remote_sensing remote_sensing_tir_rolled" \
sbatch --partition=acc_short --time=00:25:00 \
  scripts/hpc/submit_exp_20261130_val_probes.sbatch
```

*(Note: `submit_exp_20261130_val_probes.sbatch` writes under `$B1_OUT/val_N1/` when `ARMS="N1"` is reused; rename or symlink `val_N1 -> val_B1` after completion so filenames match the arm ID.)*

### Step 8.5 — Paired `val` parity check (CPU-only, login node)

```bash
VAL_B1="../output/eval/exp_20261202_adr016_bf16_adr017_fold0/val/val_B1"
VAL_M0="../output/eval/exp_20261130_adr017_lowsigw_fold0/val/val_M0"

for cond in respmax_masked_span mid_masked_span mode1 remote_sensing remote_sensing_tir_rolled; do
  for metric in r_masked var_hat peak_err_bpm mse; do
    python -m scripts.project.compare_recon_arms \
      --a "$VAL_M0/${cond}_fold0.json" \
      --b "$VAL_B1/${cond}_fold0.json" \
      --metric "$metric" \
      --out "$VAL_B1/b1_vs_m0_${cond}_${metric}.json"
  done
done
```

### Step 8.6 — Optional one-shot Fold-0 `test` confirmation (only if G2a–G2c pass and a thesis table is desired)

```bash
CKPT="$WORK_SCRATCH/exp_20261202_adr016_bf16_adr017/fold0/stage2/checkpoints/checkpoint-0149.pth" \
OUT_DIR="$PROJ_DIR/output/eval/exp_20261202_adr016_bf16_adr017_fold0/test" \
sbatch --partition=acc_short --time=00:25:00 --export=ALL \
  scripts/hpc/submit_adr017_probes.sbatch
```

*(If all 5 `test` conditions exceed 25 min on 1,742 clips — measured 16:10 on `gaoc0002` in job `57574325`, so 25 min should fit — split into two jobs if a slower PCIe A100 times out.)*

---

## 9. Decision, Rollback, and Reporting

- **Accept (`bf16` promoted for future 2-stream Stage-2 sweeps)**: Gates G0, G1a–G1c, and G2a–G2c all pass. Update `ADR-016` status from `Implemented (Pending Eval)` to `Accepted` with measured A100 speedup, VRAM, and Fold-0 parity numbers. Keep CLI default `--amp_dtype none` for backward compatibility, and pass `--amp_dtype bf16` explicitly in new multi-fold sweeps (never mix `none` and `bf16` inside one k-fold experiment without documenting it).
- **Retain for Analysis**: Stage 1 shows real compute speedup (`≥ 1.40×`) but end-to-end speedup is muted (`< 1.20×`) because `data` wait dominates. In that case, `bf16` is numerically validated, and the next efficiency lever is data-loader/cache optimization (or larger `batch_size` with matched LR scaling) rather than precision changes.
- **Rollback**: **No config or model file edits needed** — simply omit `--amp_dtype bf16` (default remains `none`, bit-identical FP32). Never resume a `bf16` `EXP_ROOT` in FP32 or vice versa.
- **Stop/Retire Rule**: Stop after Stage 1 if G1a fails (any numerical instability) or compute speedup is `< 1.15×`. Stop after Stage 2 (do not adopt `bf16`) if either Mode-2 inpainting (`respmax`/`mid`) or Mode-1/remote reconstruction (`TIR-200`/`TIR-900`) regresses beyond G2a/G2b (`Δ r_masked < −0.015` or `Δ peak_err_bpm > +0.50 bpm` with 95 % CI excluding 0).
- **Reproducibility Artifacts**: `git rev-parse HEAD` (including §0 fix commit), exact CLI flags, `partition.json` `digest` (`dc80d46c…`), `checkpoint-0149.pth` `sha256` and `'amp_dtype'` metadata check, Slurm job IDs and logs (with `[amp]`, `[resource]`, and `[val] objective` lines), all 5 Fold-0 `val` JSONs, and all `b1_vs_m0_*` paired comparison JSONs.
- **Outcome Record**: Do **not** populate measured results in this plan. Land verified tables under `code/notes/eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md` and link it from `code/notes/design/ADR-016-mixed-precision-and-ddp-accumulation.md` §5.
