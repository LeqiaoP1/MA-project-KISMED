# ADR-018: Stage-2 Validation Metric Namespaces & Cross-Modal Gradient-Balance Diagnostics

- **Status**: Implemented (Pending Eval)
- **Date**: 2026-12-03
- **Author**: Ne95ocyg
- **Related Spec/Plan**: `code/notes/plan/features/ADR-018-stage2-validation-and-gradient-balance-metrics-plan.md`, `code/notes/spec/03_engine_and_loss.md`, `code/notes/design/ADR-001-subject-disjoint-split-and-selection.md`, `code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`
- **Amends**: `ADR-008` §2.7 (takes over normative ownership of the periodic gradient-balance probe, extending it with `grad_cos_resp_tir`, optimizer-step gating, and rank-safe DDP meter synchronization)
- **Supersedes**: `N/A`

> **Abstraction boundary.** An ADR specifies **what** is decided and **why** — research problem,
> mathematical definitions, invariants, logical parameters, falsifiable criteria, and trade-offs —
> independently of concrete module layouts or runner plumbing so the contract survives code
> refactoring. Implementation phases, target modules, YAML/CLI wiring, and test gates live in the
> paired `code/notes/plan/features/ADR-018-stage2-validation-and-gradient-balance-metrics-plan.md`.

---

## 1. Context & Problem Statement

### 1.1 Objective and Scope

This ADR is the single normative authority for **Stage-2 pre-training diagnostic and validation metric schemas**, covering two tightly coupled observability surfaces:
1. **Stage-2 validation sibling-namespace schema & DDP merge contract** layered atop `ADR-001` I6/I7 (keeping raw MSE `components` isolated from `kept`, `mode`/`resolved`, `single`, `stratification`, and `objective`, and merging sharded validation payloads across ranks).
2. **Cross-modal latent gradient-balance diagnostics** emitted periodically during training on the shared visual encoder representations (`grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir`, and directional cosine similarity `grad_cos_resp_tir`), amending and taking over `ADR-008` §2.7's periodic probe contract.

**Explicitly in scope:**
- Mathematical definitions, units, zero-norm guards, optimizer-step cadence, and rank-safe DDP aggregation for the latent gradient-balance probe.
- Isolation and sample-weighted cross-rank merge rules for Stage-2 validation sibling metric blocks.
- Runner-level epoch payload mapping (`train_epoch/*` on the global optimizer step axis).

**Explicitly out of scope (deferred to owning ADRs):**
- Subject-disjoint 5-fold partitioning, deterministic validation seeding (`val_mask_seed`), FP32 `eval()` replay, and `fixed_epoch`/`best_val` selection rules (normatively owned by `ADR-001` I6/I7; documented in `code/notes/spec/03_engine_and_loss.md`).
- Stage-2 composite respiration loss and InfoNCE objective definitions (owned by `ADR-008`).
- Stage-2 masking budget, regime, and placement policies (owned by `ADR-006`, `ADR-007`, `ADR-017`).
- Stage-3 downstream waveform evaluation and task distortion stratification (owned by `ADR-009`, `ADR-010`).

### 1.2 Motivation / Design Pressures

1. **Measured evidence — gradient magnitude imbalance alone is insufficient (`code/notes/explanation/adr008_signal_weight_and_gradient_balance.md`).**
   - In Fold-0 Stage-2 pre-training under `ADR-008` (`signal_weight = 5.0`), the Phase-II median gradient-norm ratio on shared thermal latents reached `66.5×` (`~13×` natural unweighted ratio at $\lambda_{\text{resp}} = 1.0$, vs. `~1.9×` under pure MSE in `ADR-007`), coinciding with degraded visual reconstruction (`mse_tir` rising from `0.427` in pure-MSE `ADR-007` to `0.769` in `ADR-008`).
   - While `grad_ratio_resp_to_tir` detects **magnitude dominance** (and scales linearly with $\lambda_{\text{resp}}$), magnitude alone cannot distinguish whether respiration supervision **reinforces** visual features ($C \approx +1$), updates **orthogonal** subspaces ($C \approx 0$), or actively **conflicts** with thermal reconstruction ($C \approx -1$). Adding latent gradient cosine similarity $C$ on the identical `z_tir` slice closes this diagnostic blind spot at zero additional autograd cost.

2. **DDP safety for data-dependent diagnostics.**
   - Per-meter `barrier() + all_reduce()` loops deadlock whenever a data-dependent diagnostic (such as `grad_cos_resp_tir`, which must be omitted on zero-norm `resp` batches to avoid `0/0`) is present on one rank and absent on another. Training meter synchronization must therefore gather the meter dict in one collective, matching the safety already established for `evaluate_pretrain`.

3. **Clock alignment under gradient accumulation (`ADR-016`).**
   - Under `--update_freq > 1`, a micro-batch counter mixes units with an optimizer-step `steps_per_epoch` offset and can regress across epoch boundaries. Gating the gradient probe on the **global optimizer step** (firing on `final_step` of each accumulation window) keeps the probe cadence monotonic and aligned with `train/loss` and `train_epoch/*`.

4. **Schema stability across evolving Stage-2 arms.**
   - Across `ADR-006`, `ADR-007`, and `ADR-008`, Stage-2 validation acquired heterogeneous observables with incompatible units (raw MSE, visible tokens, visible tubes, step-class shares, and composite/alignment terms). Keeping them in orthogonal sibling dicts preserves cross-arm MSE comparability in `metrics.jsonl`.

### 1.3 Requirements

- **R1 — Orthogonal Sibling Validation Namespaces.** Building on `ADR-001` I6/I7 deterministic FP32 validation, per-stream raw masked MSE must remain isolated in `components`; token counts (`kept`), spatial tube counts (`stratification`), step-class shares (`mode`, `resolved`, `single`), and composite/alignment terms (`objective`) must live in separate sibling dicts with explicit units. Under neutral objective defaults, `objective` must stay empty.
- **R2 — World-Size-Invariant DDP Aggregation.** Both Stage-2 validation (`evaluate_pretrain`) and training meter synchronization (`MetricLogger`) must aggregate across ranks in a single collective (`all_gather_object`), tolerating rank-local missing keys without hanging or diluting averages with sentinel zeros.
- **R3 — Non-Destructive Latent-Gradient Magnitude & Direction Probe.** On probed optimizer steps (`opt_step % grad_balance_freq == 0` on `final_step`), both magnitude (`grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir`) and directional alignment (`grad_cos_resp_tir`) must be computed from the exact same post-norm visual latent gradient slices using `retain_graph=True, create_graph=False` without touching parameter `.grad` buffers, guarded against zero norms (`0/0` never produces `NaN`).
- **R4 — Global Optimizer-Step Clock & Neutral Defaults.** The probe clock must be the monotonic global optimizer step (even under `--update_freq > 1`), matching the W&B `train/loss` and `train_epoch/*` step axis. `grad_balance_freq == 0` must incur zero extra autograd cost and remain a logging cadence stored under `run` in `masking.json` (not part of the resume-guarded objective tuple).

---

## 2. Decision & Parameter Exposure

**Stage-2 pre-training standardizes (1) orthogonal sibling validation metric namespaces merged corpus-wide via a single DDP `all_gather_object` atop `ADR-001` I6/I7, and (2) an opt-in, non-destructive latent-gradient probe (`grad_balance_freq > 0`, taking over `ADR-008` §2.7) gated on the global optimizer step that emits both magnitude balance (`grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir`) and directional cosine similarity (`grad_cos_resp_tir`) from the same visual-row gradient slices of `z`, synchronized across DDP ranks in a single deadlock-free `all_gather_object` collective.**

### 2.1 Normative Definitions & Mathematical Specification

#### A. Stage-2 Validation Sibling-Namespace Schema & DDP Merge

Deterministic FP32 execution, `val_mask_seed`, empty-loader aborts, and `metrics.jsonl` persistence follow `ADR-001` I6/I7 (`code/notes/spec/03_engine_and_loss.md`). On top of that foundation, every Stage-2 validation pass aggregates scalar batch observables $m_{r,b}$ across ranks $r \in \{0, \dots, W-1\}$ and local batches $b$ (size $B_{r,b}$) via one `all_gather_object` payload:

$$\bar{m} = \frac{\sum_{r=0}^{W-1} \sum_{b} B_{r,b}\, m_{r,b}}{\sum_{r=0}^{W-1} \sum_{b} B_{r,b}}, \qquad N_{\text{val}} = \sum_{r=0}^{W-1} \sum_{b} B_{r,b} > 0,$$

with absent rank-local keys contributing $0$ to the numerator, and returns orthogonal sibling blocks:

| Block | Keys | Units / Meaning | Condition | Persisted / Logged Sinks |
|---|---|---|---|---|
| `val_loss` | scalar | Weighted total masked objective (criterion for `val_criterion=joint_loss`) | Always | `metrics.jsonl` (`criterion_value`), stdout, W&B (`val/loss`) |
| `components` | `mse_<stream>` | Raw unweighted masked MSE per stream | Always | `metrics.jsonl` (`components`), W&B (`val/mse_<stream>`) |
| `kept` | `kept_<stream>` | Mean visible token count per stream | Always | Returned in `val` dict |
| `mode` / `resolved` | `mode1`, `mode2` | Drawn vs. contract-4 resolved Mode-1/Mode-2 sample shares in $[0, 1]$ | Always | Returned in `val` dict |
| `single` | `single`, `<visual_stream>` | Single-carrier regime and per-carrier sample shares (`ADR-006`) | When `regime` emitted | Returned in `val` dict |
| `stratification` | `core_tubes_<vis>`, `periph_tubes_<vis>` | Mean visible anatomical core / periphery tube counts in **tubes** (`ADR-007`) | When stratified visual policy active | stdout (`[val] kept tubes`), W&B (`val/core_tubes_*`, `val/periph_tubes_*`) |
| `objective` | `resp_mse`, `resp_pearson`, `resp_spectral`, `loss_align`, `align_active` | Unweighted composite respiration terms, raw InfoNCE loss, and active fraction (`ADR-008`) | Non-empty iff any `ADR-008` objective term is active | stdout (`[val] objective`), W&B (`val/<k>`) |

#### B. Cross-Modal Latent Gradient-Balance Probe (Training; Amends `ADR-008` §2.7)

Let $z \in \mathbb{R}^{B \times n_{\text{budget}} \times D}$ denote the post-`enc_norm` output of the shared multimodal encoder during training (`model.training == True` and `torch.is_grad_enabled() == True`). Let $\text{vis} = \mathcal{M}_{\text{visual}}[0]$ (e.g. `tir`) and $\text{sig} = \mathcal{M}_{\text{signal}}[0]$ (e.g. `resp`), with visual token row offset $o_{\text{vis}}$ and kept visual token count $k_{\text{vis}}$ inside $z$.

1. **Global optimizer-step clock (decoupled from micro-batch index):**
   Let $u = \text{update\_freq} \ge 1$ and $i = \text{data\_iter\_step}$. Define the local optimizer step $s = \lfloor i / u \rfloor$, accumulation-window boundary $\text{final\_step} \equiv ((i + 1) \bmod u = 0)$, and global optimizer step:
   $$t_{\text{opt}} = \text{start\_steps} + s \qquad (\text{with } \text{start\_steps} = \text{epoch} \cdot \max(1, \text{steps\_per\_epoch})).$$
   The probe receives `step = t_opt` iff `final_step` is `True` (and `None` on non-final accumulation micro-batches). It executes iff `grad_balance_freq > 0`, `step is not None`, and $t_{\text{opt}} \bmod \text{grad\_balance\_freq} = 0$. Note: the masking RNG continues to use the per-micro-batch seed index so existing mask sequences are undisturbed.

2. **Non-destructive full-$z$ differentiation and visual-row slicing (FP32):**
   $$g_{\mathrm{TIR}} = \operatorname{float32}\!\left(\left(\frac{\partial \mathcal{L}_{\text{vis}}}{\partial z}\right)_{:\,,\,o_{\text{vis}}:o_{\text{vis}}+k_{\text{vis}}}\right) \in \mathbb{R}^{B \times k_{\text{vis}} \times D},$$
   $$g_{\mathrm{RESP}} = \operatorname{float32}\!\left(\left(\frac{\partial \mathcal{L}_{\text{sig}}}{\partial z}\right)_{:\,,\,o_{\text{vis}}:o_{\text{vis}}+k_{\text{vis}}}\right) \in \mathbb{R}^{B \times k_{\text{vis}} \times D},$$
   where $\mathcal{L}_{\text{vis}} = \lambda_{\text{vis}} \mathcal{L}_{\text{MSE,vis}}$ and $\mathcal{L}_{\text{sig}} = \lambda_{\text{resp}} \mathcal{L}_{\text{resp}}$ are the **weighted** reconstruction losses (excluding the cross-modal alignment term $\mathcal{L}_{\text{align}}$). Both calls use `torch.autograd.grad(term, z, retain_graph=True, create_graph=False, allow_unused=True)`.

3. **Magnitude norms & ratio:**
   $$n_{\mathrm{TIR}} = \|g_{\mathrm{TIR}}\|_2, \qquad n_{\mathrm{RESP}} = \|g_{\mathrm{RESP}}\|_2,$$
   $$\text{grad\_ratio\_resp\_to\_tir} = \frac{n_{\mathrm{RESP}}}{n_{\mathrm{TIR}}} \qquad (\text{emitted iff } n_{\mathrm{TIR}} > 0).$$
   Here $\|\cdot\|_2$ denotes the global Frobenius / L2 norm over the flattened $[B \cdot k_{\text{vis}} \cdot D]$ gradient slice.

4. **Directional alignment (cosine similarity):**
   $$C = \text{grad\_cos\_resp\_tir} = \operatorname{clip}\!\left(\frac{\langle g_{\mathrm{RESP}},\, g_{\mathrm{TIR}} \rangle}{n_{\mathrm{RESP}}\, n_{\mathrm{TIR}}},\; -1,\; 1\right) \qquad (\text{emitted iff } n_{\mathrm{TIR}} > 0 \land n_{\mathrm{RESP}} > 0),$$
   where $\langle g_{\mathrm{RESP}}, g_{\mathrm{TIR}} \rangle = \sum_{b,j,d} (g_{\mathrm{RESP}})_{b,j,d}\, (g_{\mathrm{TIR}})_{b,j,d}$ over the same $[B, k_{\text{vis}}, D]$ slice.

   | Cosine similarity $C$ | Interpretation |
   |---|---|
   | Near $+1$ | Visual and respiration objectives reinforce each other on $z_{\text{tir}}$ |
   | Near $0$ | Objectives act along approximately orthogonal directions in $z_{\text{tir}}$ |
   | Near $-1$ | Objectives conflict on $z_{\text{tir}}$ (destructive gradient interference) |

   **Scale invariance:** Positive scalar stream weights $\lambda_{\text{resp}} > 0$ and $\lambda_{\text{vis}} > 0$ cancel identically in $C$, decoupling **direction** (`grad_cos_resp_tir`) from **magnitude** (`grad_ratio_resp_to_tir`).

5. **Rank-safe DDP aggregation & epoch W&B payload:**
   At epoch end, `MetricLogger.synchronize_between_processes()` gathers each rank's `{key: (count, total)}` map in **one** `dist.all_gather_object` collective and sums `(count, total)` per key across ranks. Ranks that omitted a data-dependent key (e.g. `grad_cos_resp_tir` on a zero-norm batch) contribute `(0, 0.0)`, preventing collective deadlocks and averaging strictly over valid probed steps. The runner maps every key in the synchronized `stats` dict via `epoch_wandb_payload(...)` to `train_epoch/{k}` at `wb_step = (epoch + 1) * max(1, steps_per_epoch)`.

#### C. Invariants

| ID | Invariant |
|---|---|
| **I1** | `components` contains raw per-stream masked MSE only; tube counts (`stratification`) and composite/alignment terms (`objective`) remain separate siblings, and `objective` is empty under neutral defaults. |
| **I2** | Multi-GPU validation (`evaluate_pretrain`) and training meter reduction (`MetricLogger`) each synchronize in one `all_gather_object` collective, remaining deadlock-free and average-accurate even when per-rank key sets differ. |
| **I3** | The gradient probe differentiates w.r.t. full `z` and slices the resulting gradient; it never mutates any parameter `.grad` and never runs when `grad_balance_freq == 0` or during validation. |
| **I4** | `grad_cos_resp_tir` is strictly bounded in $[-1, 1]$, finite, and omitted (never `NaN`/`Inf`) whenever either gradient slice is `None` or has zero norm. |
| **I5** | Under `--update_freq >= 1`, the gradient probe is gated strictly on the monotonic global optimizer step `t_opt` on `final_step` micro-batches. |

### 2.2 Logical Parameter Surface

| Parameter | Type | Default | Allowed / Constraints | Role |
|---|---|---|---|---|
| `grad_balance_freq` *(owned by `ADR-018`; introduced in `ADR-008`)* | `int` | `0` | `>= 0` (`0` = off, zero extra autograd) | Global optimizer-step cadence for `grad_norm_*`, `grad_ratio_resp_to_tir`, and `grad_cos_resp_tir`. Stored under `run` in `masking.json` (not resume-guarded). |
| `log_wandb` | `bool` | `false` | `true`, `false` | Enables W&B sink for `train/loss`, `train_epoch/*` (via `epoch_wandb_payload`), and `val/*`. |

*(Validation split/cadence/selection knobs `eval_freq`, `val_select`, `val_criterion` remain owned by `ADR-001`.)*

### 2.3 Rejected Alternatives

- **Differentiating w.r.t. a pre-sliced `z[:, o:o+k]`:** Rejected — slicing creates an unused tensor node and raises a PyTorch `RuntimeError`; differentiating w.r.t. full `z` and slicing the gradient yields the exact partial derivatives on visual rows.
- **Per-meter `barrier() + all_reduce()` in `MetricLogger`:** Rejected — deadlocks whenever a data-dependent key (such as `grad_cos_resp_tir` on a zero-norm batch) is absent on a subset of ranks; replaced by one `all_gather_object` collective over `{key: (count, total)}`.
- **Emitting a `0.0` sentinel for `grad_cos_resp_tir` when `n_resp == 0`:** Rejected — silently pulls the epoch mean cosine toward orthogonality; single-collective `all_gather_object` achieves deadlock-freedom while averaging strictly over valid steps.
- **Gating the probe on raw micro-batch index `data_iter_step`:** Rejected — under `update_freq > 1`, mixing `epoch * steps_per_epoch` (optimizer steps) with `data_iter_step` (micro-batches) causes cross-epoch step regression and over-fires the probe by `update_freq×`.
- **Probing parameter gradients via `.backward()` or running probes during validation:** Rejected — mutates `.grad`, breaks AMP/accumulation semantics, and violates `torch.inference_mode()` determinism and cost bounds (`ADR-001` Criterion 4).
- **Flattening `stratification` or `objective` into `components`:** Rejected — breaks raw-MSE comparability in `metrics.jsonl` across neutral and composite arms.

---

## 3. Falsifiable Criteria

- **Criterion 1 (Conformance / Invariants):**
  1. `evaluate_pretrain` preserves raw-MSE `components` isolation and world-size-invariant DDP gather (`code/tests/test_stage2_protocol.py`, `code/tests/test_val_gather.py`).
  2. `grad_norm_tir`, `grad_norm_resp`, `grad_ratio_resp_to_tir`, and `grad_cos_resp_tir` match an explicit reference `torch.autograd.grad` computation on visual rows of `z` within `1e-5` relative tolerance, never mutate any parameter `.grad`, incur zero extra `autograd.grad` calls when `grad_balance_freq == 0`, omit `grad_cos_resp_tir` on zero-norm gradients without `NaN`, and preserve `grad_cos_resp_tir` invariance under positive scaling of `signal_weight` (`code/tests/test_adr008_composite_objective.py`).
  3. A 2-rank `gloo` DDP test where rank 0 logs `grad_cos_resp_tir` and rank 1 omits it completes without deadlock, formats cleanly via `str(metric_logger)` on both ranks, and averages `grad_cos_resp_tir` strictly over valid entries (`code/tests/test_pretrain_wandb_logging.py`).
  4. Under `update_freq=2` across two epochs, the probe fires only on `final_step` micro-batches at monotonic global optimizer steps `0, 1, 2, 3, ...`, and with `grad_balance_freq=0` no `grad_*` key appears in `train_one_epoch` `stats` (`code/tests/test_pretrain_wandb_logging.py`).
- **Criterion 2 (Smoke / Pipeline):**
  1. An end-to-end CPU test exercises `train_one_epoch` → `stats` → `runners.run_pretrain.epoch_wandb_payload` → `WandbLogger`, confirming that both `grad_ratio_resp_to_tir` and `grad_cos_resp_tir` are mapped to `train_epoch/*` at `wb_step = (epoch + 1) * steps_per_epoch` (`code/tests/test_pretrain_wandb_logging.py`).
  2. ADR governance checks pass (`pytest code/tests/test_notes_adr_governance.py`).
- **Criterion 3 (Scientific / Resource Gate):**
  - On the next HPC Stage-2 run with `--grad_balance_freq 50`, `grad_cos_resp_tir` logs finite trajectories in $[-1, 1]$ across Phase I and Phase II alongside `grad_ratio_resp_to_tir`, with `< 2%` training step-time overhead and `< 5%` peak VRAM increase relative to `grad_balance_freq = 0`.
- **Acceptance Artifacts**: CPU unit-test suite results (`test_adr008_composite_objective.py`, `test_adr008_alignment.py`, `test_stage2_protocol.py`, `test_val_gather.py`, `test_pretrain_wandb_logging.py`, `test_notes_adr_governance.py`), updated specs (`code/notes/spec/03_engine_and_loss.md`, `code/notes/spec/04_configs_and_execution.md`), and HPC Stage-2 W&B/Slurm logs from the first post-implementation run.

---

## 4. Consequences & Trade-offs

- **Positive**:
  - Completes the gradient-balance diagnostic pair (**magnitude ratio** + **directional cosine similarity**) at zero additional autograd cost on probed steps.
  - Eliminates a latent DDP collective deadlock risk in `MetricLogger` for any data-dependent diagnostic key.
  - Aligns gradient-probe gating cleanly with the global optimizer-step clock under `--update_freq > 1`.
  - Establishes single-owner ADR authority (amending `ADR-008` §2.7 explicitly rather than duplicating it).
- **Negative / Technical Debt**:
  - Historical pre-2026-12-03 Stage-2 logs contain `grad_ratio_resp_to_tir` and `grad_norm_*` but not `grad_cos_resp_tir`; offline plotting scripts (`generate_stage2_takeaway_figures.py`) must treat `grad_cos_resp_tir` as optional when parsing archival logs.
  - Training diagnostics remain in stdout logs and W&B (`train_epoch/*`), not in `metrics.jsonl` (which remains strictly a validation-record artefact per `ADR-001`).

---

## 5. Reproducibility Record

- **Run / Job IDs**: Pending first post-2026-12-03 HPC Stage-2 run with `--grad_balance_freq 50`.
- **Evidence Artifacts**: Pre-existing Fold-0 gradient-ratio analysis in `code/notes/explanation/adr008_signal_weight_and_gradient_balance.md`; post-implementation `grad_cos_resp_tir` logs pending.
- **Tests / Smoke Checks**:
  - `code/tests/test_adr008_composite_objective.py` (G9 gradient-balance probe & cosine similarity suite)
  - `code/tests/test_adr008_alignment.py` (manifest & logging cadence contract)
  - `code/tests/test_stage2_protocol.py` (validation component isolation & determinism)
  - `code/tests/test_val_gather.py` (DDP sample-weighted validation gather)
  - `code/tests/test_pretrain_wandb_logging.py` (end-to-end engine → `epoch_wandb_payload` → W&B, `freq=0` absence, `update_freq=2` optimizer-step cadence, and 2-rank `gloo` asymmetric-key DDP sync)
  - `code/tests/test_notes_adr_governance.py` (ADR & registry governance)
- **Rollback / Rejection Condition**: Set `--grad_balance_freq 0` (neutral default) to disable all latent gradient probes with zero runtime or memory overhead; revert `_dz_slice` / `grad_cos_resp_tir` in `code/core/multimae.py` if any instability occurs.
