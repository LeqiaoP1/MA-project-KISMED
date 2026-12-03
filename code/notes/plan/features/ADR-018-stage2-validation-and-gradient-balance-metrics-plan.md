# ADR-018 — Stage-2 Validation Metric Namespaces & Cross-Modal Gradient-Balance Diagnostics: Implementation Plan

**Status:** Implemented and verified on CPU unit tests (2026-12-03); pending HPC evaluation logs (`Implemented (Pending Eval)`).
**Companion ADR:** [`ADR-018-stage2-validation-and-gradient-balance-metrics.md`](../../design/ADR-018-stage2-validation-and-gradient-balance-metrics.md) (amends `ADR-008` §2.7)
**Scope:** `code/core/multimae.py`, `code/engines/pretrain.py`, `code/runners/run_pretrain.py`, `code/utils/logger.py`, `code/scripts/project/write_specs.py`, and CPU test suites.

---

## 1. TL;DR

`ADR-018` codifies the Stage-2 validation sibling-namespace schema atop `ADR-001` I6/I7, takes over `ADR-008` §2.7's gradient-balance probe to add directional cosine similarity `grad_cos_resp_tir` at **zero extra `autograd.grad` cost**, gates the probe on the **global optimizer step** (monotonic under `--update_freq > 1`), and makes `MetricLogger` DDP synchronization deadlock-free across asymmetric diagnostic key sets.

```bash
# Enable both magnitude ratio and directional cosine similarity every 50 optimizer steps
python runners/run_pretrain.py -c configs/pretrain/<config>.yaml --grad_balance_freq 50
```

---

## 2. Module Map (Code as Ground Truth)

| File | Responsibility | Status |
|---|---|---|
| `code/core/multimae.py` | `_dz_slice` extracts detached FP32 `d(term)/dz` over visual rows; `forward()` computes `grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir`, and `grad_cos_resp_tir` inside `out['diagnostics']` (unreferenced `_dz_norm` wrapper removed). | Implemented |
| `code/engines/pretrain.py` | `train_one_epoch` gates the probe on `opt_step` (`start_steps + data_iter_step // update_freq`) on `final_step` micro-batches and feeds every non-`None` diagnostic key into `metric_logger`; `evaluate_pretrain` aggregates orthogonal validation sibling blocks via `all_gather_object`. | Implemented |
| `code/utils/logger.py` | `MetricLogger.synchronize_between_processes()` gathers `{key: (count, total)}` across all DDP ranks in a single `dist.all_gather_object` collective, preventing deadlocks when a rank omits `grad_cos_resp_tir` and averaging strictly over valid entries. | Implemented |
| `code/runners/run_pretrain.py` | Pure helper `epoch_wandb_payload(stats, epoch=..., steps_per_epoch=..., epoch_seconds=...)` maps all epoch `stats` keys to `train_epoch/{k}` at `wb_step = (epoch + 1) * max(1, steps_per_epoch)`; stores `grad_balance_freq` under `run` in `masking.json`. | Implemented |
| `code/scripts/project/write_specs.py` | Regenerates `code/notes/spec/03_engine_and_loss.md` and `code/notes/spec/04_configs_and_execution.md` documenting `ADR-018` (`grad_ratio_resp_to_tir`, `grad_cos_resp_tir`, optimizer-step gating). | Implemented |

---

## 3. Build & Verification Phases

### Phase 1 — Validation Sibling Namespaces & DDP Gather (Pre-existing; Codified by ADR-018)
- Orthogonal sibling validation blocks (`components`, `kept`, `mode`/`resolved`, `single`, `stratification`, `objective`) merged across ranks via `_merge_sums` + `all_gather_object`.
- **Gate:** `pytest tests/test_stage2_protocol.py tests/test_val_gather.py`.

### Phase 2 — Latent Gradient Cosine Similarity & Dead-Code Cleanup
- Replace `_dz_norm` with `_dz_slice` returning detached FP32 `grad[:, o_vis:o_vis + k_vis]`; remove the unreferenced `_dz_norm` wrapper.
- In `MultiModalMAE.forward()`, compute `grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir` (`n_tir > 0`), and `grad_cos_resp_tir = clip((g_resp * g_tir).sum() / (n_resp * n_tir), -1.0, 1.0)` (`n_tir > 0 and n_resp > 0`).
- **Gate:** `pytest tests/test_adr008_composite_objective.py tests/test_adr008_alignment.py`.

### Phase 3 — DDP Safety, Optimizer-Step Gating, Runner Wiring & Spec Sync
- Refactor `MetricLogger.synchronize_between_processes()` in `code/utils/logger.py` to use one `dist.all_gather_object` collective over `{k: (count, total)}` (leaving local `deque` unmutated with `n/a (<global_avg>)` formatting on ranks that did not observe key `k` locally; orphaned `SmoothedValue.synchronize_between_processes()` removed).
- Gate the probe in `code/engines/pretrain.py` on `opt_step` on `final_step` micro-batches so `--update_freq > 1` stays monotonic across epochs and matches optimizer-step cadence, enforcing `update_freq >= 1` in both runner and engine.
- Extract `epoch_wandb_payload()` in `code/runners/run_pretrain.py` and test the real runner helper in `code/tests/test_pretrain_wandb_logging.py` alongside `grad_balance_freq=0` absence, `update_freq=2` cadence, and 2-rank `gloo` asymmetric-key DDP sync tests.
- Amend `ADR-008` §2.7 to point to `ADR-018`, update `code/notes/explanation/adr008_signal_weight_and_gradient_balance.md`, and regenerate `code/notes/spec/`.
- **Gate:** `pytest tests/test_pretrain_wandb_logging.py tests/test_notes_adr_governance.py`.

### Phase 4 — HPC Runtime Verification (Pending)
- Run the next scheduled Stage-2 Slurm job with `--grad_balance_freq 50` and verify:
  1. Finite `grad_cos_resp_tir` and `grad_ratio_resp_to_tir` curves appear together in stdout and W&B (`train_epoch/*`).
  2. Step-time overhead stays `< 2%` and peak VRAM increase stays `< 5%` vs. `grad_balance_freq = 0`.
- Promote `ADR-018` status from `Implemented (Pending Eval)` to `Accepted` once Phase 4 evidence is recorded.

---

## 4. Test Matrix

| Test File | What It Verifies |
|---|---|
| `code/tests/test_adr008_composite_objective.py` | G9 probe cadence, reference `autograd.grad` match for `grad_norm_*` and `grad_cos_resp_tir`, $\lambda_{\text{resp}}$-invariance of `grad_cos_resp_tir`, zero-norm omission without `NaN`, non-destructive `.grad`, and zero-cost `grad_balance_freq=0`. |
| `code/tests/test_adr008_alignment.py` | `grad_balance_freq` recorded under `run` (not resume-guarded `objective`) in `masking.json`. |
| `code/tests/test_stage2_protocol.py` | Bit-identical deterministic FP32 `evaluate_pretrain`, raw-MSE `components` isolation, empty-loader abort. |
| `code/tests/test_val_gather.py` | Sample-weighted DDP `all_gather_object` equivalence and missing-key tolerance. |
| `code/tests/test_pretrain_wandb_logging.py` | End-to-end `train_one_epoch` → `epoch_wandb_payload` → `WandbLogger` propagation of `grad_ratio_resp_to_tir` and `grad_cos_resp_tir`, `grad_balance_freq=0` engine stats absence, `update_freq=2` global optimizer-step cadence, and 2-rank `gloo` asymmetric-key `MetricLogger` DDP synchronization. |
| `code/tests/test_notes_adr_governance.py` | G1–G5 ADR filename, 1-to-1 plan pairing, registry sync, and dangling-link governance. |
