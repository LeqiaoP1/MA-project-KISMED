# ADR-016: Automatic Mixed Precision (`--amp_dtype`) and DDP Gradient Accumulation

- **Status**: Accepted *(promoted 2026-12-02 after Fold-0 4× A100 `bf16` throughput & parity evaluation)*
- **Date**: 2026-10-13 (codified as ADR-016 on 2026-11-26)
- **Author**: KISMED MA research team
- **Related Spec/Plan**: `code/notes/plan/features/ADR-016-mixed-precision-and-ddp-accumulation-plan.md`, `code/notes/spec/03_engine_and_loss.md` (§7)
- **Supersedes**: `hpc_AMP.md` (pre-implementation audit & proposal promoted into ADR contract)

> **Scope.** This ADR governs one research/engineering aspect: **mixed-precision execution
> (`--amp_dtype`), conditional gradient scaling, FP32 protection for numerically sensitive losses,
> checkpoint precision provenance, and DDP `no_sync` micro-step gradient accumulation across all
> training engines**. Model architectures (`ADR-014`, `ADR-015`) and specific loss formulas
> (`ADR-008`, `ADR-015`) are governed separately.

---

## 1. Context & Problem Statement

### 1.1 Objective and Scope
Training ViT-Base multimodal models across 5 subject-disjoint folds on Lichtenberg HPC (A100 / H100 / RTX 6000 Blackwell GPUs) is compute- and activation-memory-intensive. Enabling Tensor Core mixed precision (`bf16` / `fp16`) and eliminating redundant DDP gradient all-reduces during micro-batch accumulation can substantially improve throughput and batch headroom, provided numerical stability of waveform/spectral losses and bit-identical backward compatibility with FP32 baselines are strictly preserved.

### 1.2 Design Pressures (Pre-Implementation Audit, 2026-10-13)
1. **Loss scaling without autocast.** Before this change, runners unconditionally instantiated `NativeScalerWithGradNormCount` (wrapping `GradScaler`), but zero `torch.autocast` calls existed anywhere in `code/`. Consequently, forward passes ran in FP32 with zero Tensor Core acceleration or memory savings.
2. **Numerical fragility of waveform/spectral losses.** Correlation, variance normalization, rFFT/MR-STFT, and InfoNCE reductions suffer precision loss or overflow in FP16 and must remain in FP32.
3. **Silent checkpoint resume mismatches.** Resuming an FP32 checkpoint under `fp16` or `bf16` (or vice versa) changes optimizer/scaler behavior silently unless `amp_dtype` metadata is persisted and checked.
4. **Redundant DDP all-reduces under gradient accumulation.** When `update_freq > 1`, running non-final micro-batches without `model.no_sync()` triggers unnecessary cross-rank gradient synchronization on every micro-step.

### 1.3 Requirements
- **R1 — Opt-in FP32-identical default.** `--amp_dtype` defaults to `'none'`, reproducing FP32 execution with autocast disabled and `GradScaler` bypassed so all pre-existing runs remain valid FP32 baselines.
- **R2 — Single shared AMP policy across all training engines.** One central resolver (`resolve_amp`, `autocast_context`) governs `pretrain`, `finetune`/`waveform`, and `au_probe`; models are never cast with `.half()`.
- **R3 — Mode-appropriate scaling.** Enable `GradScaler` exclusively for `fp16`; disable scaling for `bf16` and `none` while preserving gradient-norm logging and the `clip_grad > 0` guard (`0.0` = no clipping).
- **R4 — FP32 protection for sensitive losses.** Stage-3 waveform training evaluates `WaveformJointLoss` outside autocast in FP32 (`loss_in_fp32=True`), and Stage-2 composite/InfoNCE terms (`ADR-008`) compute reductions and rFFTs in FP32.
- **R5 — CUDA-only fail-soft & checkpoint provenance.** Requesting `fp16`/`bf16` on CPU degrades gracefully to `none` with a printed log; checkpoints persist `'amp_dtype'` and emit a visible warning on resume mismatch.
- **R6 — DDP `no_sync` micro-step accumulation.** Non-final micro-steps under `update_freq > 1` execute inside `model.no_sync()`.

---

## 2. Decision & Parameter Exposure

**Introduce one central opt-in `--amp_dtype {none, fp16, bf16}` policy (default `none`) shared by all training runners and engines, enabling CUDA `torch.autocast` with FP16-only `GradScaler`, FP32 loss casting for waveform criteria, checkpoint `amp_dtype` metadata verification, and DDP `model.no_sync()` during gradient accumulation.**

### 2.1 Mode Matrix

| `amp_dtype` | CUDA `autocast` | `GradScaler` (`scaler_enabled`) | Primary Role |
|---|---|---|---|
| `none` *(default)* | OFF | OFF (bypassed) | Bit-identical FP32 baseline & CPU fallback |
| `fp16` | `torch.float16` | **ON** | Narrow exponent range; requires dynamic loss scaling |
| `bf16` | `torch.bfloat16` | **OFF** | Preferred HPC mixed precision on Ampere+ GPUs (A100/H100/Blackwell) for waveform/STFT stability |

### 2.2 Engine & Checkpoint Invariants
- **I1 (No `.half()` weight casting):** Model parameters remain FP32 master weights; autocast lowers only supported kernels.
- **I2 (Unified optimizer/clipping path):** `NativeScalerWithGradNormCount.__call__(..., scaler_enabled=...)` handles both scaled (`fp16`) and unscaled (`none`, `bf16`) backward/clipping/step paths, strictly honouring `clip_grad > 0` (`0.0` disables clipping).
- **I3 (FP32 waveform criterion):** `run_waveform.py` passes `loss_in_fp32=True` to `engines/finetune.py`, casting `outputs.float()` and evaluating the criterion outside `autocast_context`. Offline evaluation runners (`run_evaluate*.py`) always run FP32 inference and do not expose `--amp_dtype`.
- **I4 (DDP `no_sync`):** When `update_freq > 1` and `(step + 1) % update_freq != 0`, forward and backward execute inside `model.no_sync()` if available (strict no-op when `update_freq == 1`).
- **I5 (Checkpoint metadata):** `save_model` writes `'amp_dtype'`; `load_model` warns visibly if the checkpoint's recorded `amp_dtype` differs from the active run's mode while allowing training to proceed; legacy checkpoints lacking `'amp_dtype'` resume silently.
- **I6 (CPU fail-soft):** When `not torch.cuda.is_available()` or device is non-CUDA, `resolve_amp` logs a notice and returns the `none` policy.

### 2.3 Logical Parameter Surface

| Parameter | Type | Default | Allowed Values | Role |
|---|---|---|---|---|
| `amp_dtype` | str | `'none'` | `'none' \| 'fp16' \| 'bf16'` | Selects training mixed-precision mode (CLI `--amp_dtype` or YAML `amp_dtype`) |
| `update_freq` | int | `1` | `>= 1` | Gradient accumulation micro-steps; triggers DDP `no_sync` when `> 1` |
| `clip_grad` | float | `0.0` | `>= 0.0` (`0.0` = off) | Max gradient L2 norm across all AMP modes |

### 2.4 Rejected Alternatives
- **Global `model.half()`**: Rejected because BatchNorm/LayerNorm, reductions, and STFT/Pearson losses destabilize in pure FP16.
- **Per-engine bespoke AMP conditionals**: Rejected in favor of one central resolver in `code/utils/native_scaler.py` to prevent engine drift.
- **Defaulting to `bf16` without HPC comparison**: Rejected so existing FP32 baselines remain strictly reproducible until measured on cluster GPUs.

### 2.5 Thesis Experimental Precision Policy (Post-Criterion-3)
- **Stage-2 pre-training (new ablations & 5-fold sweeps):** Run all arms with `--amp_dtype bf16` (or `amp_dtype: bf16` in new sweep configs) on Ampere+ GPUs (A100/H100/RTX 6000 Blackwell). Keep precision constant across every arm inside any paired comparison; never mix `none` and `bf16` within one k-fold experiment without explicit documentation.
- **Stage-3 waveform fine-tuning:** Retain FP32 (`--amp_dtype none`, default) until a dedicated Stage-3 `bf16` parity check is run.
- **Evaluation & inference:** Always FP32 (`evaluate_pretrain`, `run_eval_recon.py`, `run_evaluate*.py`).
- **Backward compatibility:** `--amp_dtype` CLI default remains `'none'` so pre-existing FP32 commands and baselines stay reproducible.
- **Thesis citation:** Cite `code/notes/eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md` (`EXP-20261202-01`) for the controlled 2 × 2 A100 justification (`3.30×` pure `bf16` speedup, `7.29×` with Fix A, `−25.2%` allocated VRAM, and Fold-0 `val` parity across all five RESP probes).

---

## 3. Falsifiable Criteria

- **Criterion 1 (Policy & BDD conformance — CPU suite)**: Automated tests verify all five BDD scenarios: (1) default/`none` disables autocast and bypasses scaler; (2) `fp16` enables `float16` autocast + loss scaling; (3) `bf16` enables `bfloat16` autocast without scaling; (4) checkpoint resume logs a warning on `amp_dtype` mismatch and handles legacy checkpoints cleanly; (5) DDP `update_freq > 1` enters `no_sync()` on non-final micro-steps; plus CPU fail-soft and `loss_in_fp32=True` on `run_waveform.py`.
- **Criterion 2 (Smoke execution)**: All training engines (`pretrain`, `finetune`/`waveform`, `au_probe`) complete bounded smoke steps with finite loss and logged `[amp]` startup banner.
- **Criterion 3 (HPC GPU adoption gate — PASS 2026-12-02)**: Executed matched 4× A100 (`gaoc0001`, `batch_size=16`/GPU) comparison on the active 2-stream ADR-008 + ADR-017 arm (`EXP-20261202-01`) with a 2×2 decomposition separating loader I/O (`Fix A`) from `bf16` compute: pure `bf16` achieved **`3.30×`** speedup (`32.5 → 9.8 s/ep`; **`7.29×`** combined vs. pre-Fix-A FP32 `71.4 s/ep`), **−25.2% allocated / −34.5% reserved VRAM** (`6.79/9.15 GB → 5.08/5.99 GB`), zero NaN/Inf across 150 epochs, and full paired Fold-0 `val` parity vs. FP32 anchor `M0` across all 5 RESP inpainting & remote-reconstruction conditions (`respmax` `Δr = −0.0009`, `mid` `−0.0018`, `TIR-200` `−0.0029`, `TIR-900` `+0.0094`, `Δpeak_err ≤ 0.17 bpm`).

- **Acceptance Artifacts**: `code/tests/test_amp.py` (24 BDD tests incl. autocast backward-exit & DDP `no_sync`), `code/tests/test_adr008_composite_objective.py` (FP32 InfoNCE/composite autocast-disabled checks), and `code/notes/eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md`.

---

## 4. Consequences & Trade-offs

- **Positive**: Safe, unified, opt-in mixed precision across every training runner; verified **`3.30×`** pure `bf16` compute speedup on A100 (`7.29×` combined with Fix A zero-copy memmap `.npz` loading) and **25–35% lower VRAM** with statistical parity on RESP waveform inpainting and reconstruction; eliminates wasted DDP communication during gradient accumulation; protects waveform/spectral/InfoNCE losses in FP32 via explicit `torch.autocast(..., enabled=False)`; preserves exact backward compatibility with FP32 runs (`--amp_dtype none` default).
- **Negative / Technical Debt**:
  - `BF16` acceleration requires Ampere-or-newer hardware (satisfied by Lichtenberg A100/H100/RTX 6000 Blackwell nodes) and only translates to wall-clock speedup when data loading is not scratch-I/O-bound (resolved by Fix A in `data/roi_cache.py`, `data/tir_resp_dataset.py`, `runners/_common.py`).
  - `fp16` (`GradScaler`) remains unit-tested but unbenchmarked on A100 because `bf16` is strictly preferred on Ampere+ GPUs; Stage-3 fine-tuning `bf16` parity has not yet been measured separately.
  - Legacy `NativeScalerWithGradNormCount.state_dict_key = 'amp_scaler'` remains unused (`checkpoint.py` stores `'scaler'`) to avoid breaking existing checkpoints.

---

## 5. Reproducibility Record

- **Run / Job IDs**:
  - Initial implementation & CPU verification: 2026-10-13.
  - Pre-run AMP hardening (`engines/{pretrain,au_probe}.py` backward outside autocast; `core/{align_infonce,resp_composite}.py` `autocast(enabled=False)` guards; Fix A loader) & A100 evaluation: 2026-12-02.
  - Slurm jobs (`gaoc0001`, 4× A100): `57928166` (`bf16` pre-Fix A), `57932769` + `57936209` (`bf16` + Fix A, 150 epochs, `checkpoint-0149.pth` sha256 `3c35fa7e9a92…`), `57945965` (matched 5-epoch `FP32` + Fix A bench), `57940069` + `57940127` (Fold-0 `val` 5-condition probes, FP32 inference).
- **Evidence Artifacts**: As-built record in `code/notes/plan/features/ADR-016-mixed-precision-and-ddp-accumulation-plan.md`; experiment protocol in `code/notes/plan/experiments/exp_20261202_adr016_bf16_adr017_parity.md`; measured results in `code/notes/eval/baselines/tir_resp/adr016_bf16_adr017_parity_fold0.md`.
- **Tests / Smoke Checks**: `code/tests/test_amp.py` (24 passed), `code/tests/test_adr008_composite_objective.py` (39 passed), full suite `1,009 passed` on 2026-12-02.
- **Rollback / Rejection Condition**: Omit `--amp_dtype` or pass `--amp_dtype none` to execute the pure FP32 path with zero code changes.
