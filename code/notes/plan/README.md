# `notes/plan/` — implementation and run plans

Plans are split by **what they govern**, not by when they were written. Both
subfolders reference [`../design/`](../design/README.md) for intent and `../spec/` for the generated
contract; neither is an authority over the code.

| folder | governs | authority for |
|---|---|---|
| [`experiments/`](experiments/) | **training-run protocols**: what is launched, with which config, how folds/roles/checkpoints are sequenced, and which gates the run must pass | the run procedure of record. Measured outcomes are **not** stored here — they land in [`../eval/`](../eval/). |
| [`features/`](features/) | **code implementation plans**: build order, phases, and acceptance gates for a feature whose intent is fixed by a `../design/ADR-*` record | the build sequence. The design record stays the contract; the plan says how it was (or will be) implemented. |

Rules of thumb:

- A document that names configs, `sbatch`/CLI invocations and fold orchestration
  belongs in `experiments/`.
- A superseded or deferred training-run protocol moves to `experiments/archive/` with a
  `Status: Archived — Superseded / Deferred` banner and a registry line here;
  archived protocols are read-only and never launched.
- Every file directly under `features/` MUST follow `ADR-NNN-<slug>-plan.md` and
  map 1-to-1 to an active `../design/ADR-NNN-<slug>.md` contract (enforced by
  `code/tests/test_notes_adr_governance.py`).
- Results, sweeps and verdicts belong in `../eval/`; rationale/interpretation
  belongs in `../explanation/`.
- When a plan references a document in the other subfolder, use the full
  `code/notes/plan/<subfolder>/<file>.md` path so the link survives a move.

## Experiments (run protocols)

| document | scope |
|---|---|
| [`experiments/kfold_run_checklist.md`](experiments/kfold_run_checklist.md) | retired five-fold runbook for the 96 px / 100 Hz fixed-arm lineage (historical; superseded by `exp_20261127..29`) |
| [`experiments/local_downstream_plan.md`](experiments/local_downstream_plan.md) | local 64 px Stage-3 setup record (BP and RESP branches) |
| [`experiments/exp_20261124_adr006_tir_primary_rgb2d_ablation.md`](experiments/exp_20261124_adr006_tir_primary_rgb2d_ablation.md) | ADR-006 TIR-primary vs. RGB2D ablation run protocol |
| [`experiments/exp_20261127_adr017_tir_resp_masked_span.md`](experiments/exp_20261127_adr017_tir_resp_masked_span.md) | ADR-017 two-stream `tir,resp` Stage-2 pre-training run protocol (`masked_span`) |
| [`experiments/exp_20261203_adr007_tir_resp_pure_mse.md`](experiments/exp_20261203_adr007_tir_resp_pure_mse.md) | ADR-007 two-stream `tir,resp` Stage-2 pure-MSE arm (`signal_weight 1.0`, `scattered`, `bf16`, `ADR-019`) |
| [`experiments/exp_20261129_adr008_weight_sweep.md`](experiments/exp_20261129_adr008_weight_sweep.md) | ADR-008 Fold-0 Stage-2 loss-weight OFAT sweep ($\gamma$, $\lambda_{\text{resp}}$, $\lambda_{\text{align}}$) with `val`-only selection |
| [`experiments/exp_20261129_adr007_curriculum_ablation.md`](experiments/exp_20261129_adr007_curriculum_ablation.md) | ADR-007 Fold-0 Stage-2 two-phase curriculum ablation (`E_warm = 0` & optional flat `p = 0.10` vs. `E_warm = 20`) |
| [`experiments/exp_20261203_adr008_composite_sw1_noalign.md`](experiments/exp_20261203_adr008_composite_sw1_noalign.md) | ADR-008 two-stream `tir,resp` composite-loss arm (`signal_weight 1.0`, `align_weight 0.0`, `scattered`, `bf16`, `ADR-019`) |
| [`experiments/exp_20261204_adr008_composite_sw1_align05.md`](experiments/exp_20261204_adr008_composite_sw1_align05.md) | ADR-008 two-stream `tir,resp` full objective arm (`signal_weight 1.0`, `align_weight 0.5`, `scattered`, `bf16`, `ADR-019`) |
| [`experiments/exp_20261204_adr008_composite_sw5_align05.md`](experiments/exp_20261204_adr008_composite_sw5_align05.md) | ADR-008 two-stream `tir,resp` canonical objective arm (`signal_weight 5.0`, `align_weight 0.5`, `scattered`, `bf16`, `ADR-019`) |
| [`experiments/exp_20261204_pure_mse_sw1_align05.md`](experiments/exp_20261204_pure_mse_sw1_align05.md) | ADR-007/008 two-stream `tir,resp` pure-MSE + InfoNCE arm (`signal_weight 1.0`, `align_weight 0.5`, `scattered`, `bf16`, `ADR-019`) |
| [`experiments/exp_20261204_stage3_value_of_stage2_kfold.md`](experiments/exp_20261204_stage3_value_of_stage2_kfold.md) | Stage-3 downstream supervised TIR→RESP 5-fold CV proving Stage-2 value vs. `videomae:k400` direct (`ADR-001`/`ADR-009`/`ADR-015`) |
| [`experiments/exp_20261204_pure_mse_sw1_fp32_parity.md`](experiments/exp_20261204_pure_mse_sw1_fp32_parity.md) | ADR-007/016 two-stream `tir,resp` pure-MSE FP32 parity control (`signal_weight 1.0`, `amp_dtype none`, `scattered`, `ADR-019`) |
| [`experiments/exp_20261205_adr008_composite_sw1_noalign_fp32.md`](experiments/exp_20261205_adr008_composite_sw1_noalign_fp32.md) | ADR-008/016 two-stream `tir,resp` composite-loss FP32 arm (`signal_weight 1.0`, `align_weight 0.0`, `amp_dtype none`, `scattered`, `ADR-019`) |
| [`experiments/exp_20261205_adr008_composite_sw1_align05_fp32.md`](experiments/exp_20261205_adr008_composite_sw1_align05_fp32.md) | ADR-008/016 two-stream `tir,resp` full objective FP32 arm (`signal_weight 1.0`, `align_weight 0.5`, `amp_dtype none`, `scattered`, `ADR-019`) |
| [`experiments/exp_20261205_pure_mse_sw1_align05_fp32.md`](experiments/exp_20261205_pure_mse_sw1_align05_fp32.md) | ADR-007/008/016 two-stream `tir,resp` pure-MSE + InfoNCE FP32 arm (`signal_weight 1.0`, `align_weight 0.5`, `amp_dtype none`, `scattered`, `ADR-019`) |
| [`experiments/exp_20261130_adr017_low_sigweight_flat_masked_span.md`](experiments/exp_20261130_adr017_low_sigweight_flat_masked_span.md) | ADR-017 Fold-0 `masked_span` compound ablation (`signal_weight 0.2` + `E_warm 0`) with `val`-only selection and optional `D1`/`D2` decomposition |
| [`experiments/exp_template.md`](experiments/exp_template.md) | standard template for new experiment run protocols (`EXP-YYYYMMDD-SEQ`) |

*(Archived experiment plans are preserved read-only in [`experiments/archive/`](experiments/archive/): [`experiments/archive/TirROI_Resp_plan.md`](experiments/archive/TirROI_Resp_plan.md), superseded by `ADR-007`/`ADR-008`/`ADR-009`/`ADR-017` — see the banner in `experiments/archive/TirROI_Resp_plan.md`; [`experiments/archive/RGB_BP_plan.md`](experiments/archive/RGB_BP_plan.md), deferred pre-ADR legacy plan — see the banner in `experiments/archive/RGB_BP_plan.md`; [`experiments/archive/exp_20261121_fourstream_vits_random.md`](experiments/archive/exp_20261121_fourstream_vits_random.md), four-stream ViT-Small Stage-2 protocol retired as out of scope — see the banner in `experiments/archive/exp_20261121_fourstream_vits_random.md`; and [`experiments/archive/exp_20261128_adr007_tir_resp_pure_mse.md`](experiments/archive/exp_20261128_adr007_tir_resp_pure_mse.md), superseded Fold-0 FP32 (`signal_weight = 0.5`) pure-MSE comparator — see the banner in `experiments/archive/exp_20261128_adr007_tir_resp_pure_mse.md`; and [`experiments/archive/exp_20261129_adr008_infonce_ablation.md`](experiments/archive/exp_20261129_adr008_infonce_ablation.md), superseded Fold-0 FP32 (`signal_weight = 5.0`, `align_weight = 0.0`) InfoNCE ablation — see the banner in `experiments/archive/exp_20261129_adr008_infonce_ablation.md`.)*

## Features (implementation plans — 1-to-1 with `design/ADR-*`)

| document | ADR / contract |
|---|---|
| [`features/ADR-001-subject-kfold-plan.md`](features/ADR-001-subject-kfold-plan.md) | `design/ADR-001-subject-disjoint-split-and-selection.md` |
| [`features/ADR-003-resp-session-cache-plan.md`](features/ADR-003-resp-session-cache-plan.md) | `design/ADR-003-resp-session-cache-artefact.md` |
| [`features/ADR-004-bp-session-cache-plan.md`](features/ADR-004-bp-session-cache-plan.md) | `design/ADR-004-bp-session-cache-artefact.md` |
| [`features/ADR-006-three-regime-masking-plan.md`](features/ADR-006-three-regime-masking-plan.md) | `design/ADR-006-three-regime-virtual-sensing-masking.md` |
| [`features/ADR-007-two-stream-anatomy-aware-masking-plan.md`](features/ADR-007-two-stream-anatomy-aware-masking-plan.md) | `design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md` |
| [`features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md`](features/ADR-008-composite-objective-and-cross-modal-alignment-plan.md) | `design/ADR-008-composite-objective-and-cross-modal-alignment.md` |
| [`features/ADR-010-bp4d-task-distortion-tiers-plan.md`](features/ADR-010-bp4d-task-distortion-tiers-plan.md) | `design/ADR-010-bp4d-task-distortion-tiers.md` |
| [`features/ADR-011-landmark-roi-geometry-and-tir-cache-plan.md`](features/ADR-011-landmark-roi-geometry-and-tir-cache-plan.md) | `design/ADR-011-landmark-roi-geometry-and-tir-cache.md` |
| [`features/ADR-012-rgb2d-native-memmap-roi-cache-plan.md`](features/ADR-012-rgb2d-native-memmap-roi-cache-plan.md) | `design/ADR-012-rgb2d-native-memmap-roi-cache.md` |
| [`features/ADR-013-visual-clip-and-masked-cube-normalization-plan.md`](features/ADR-013-visual-clip-and-masked-cube-normalization-plan.md) | `design/ADR-013-visual-clip-and-masked-cube-normalization.md` |
| [`features/ADR-016-mixed-precision-and-ddp-accumulation-plan.md`](features/ADR-016-mixed-precision-and-ddp-accumulation-plan.md) | `design/ADR-016-mixed-precision-and-ddp-accumulation.md` |
| [`features/ADR-017-masked-span-physio-placement-plan.md`](features/ADR-017-masked-span-physio-placement-plan.md) | `design/ADR-017-masked-span-physio-placement.md` |
| [`features/ADR-018-stage2-validation-and-gradient-balance-metrics-plan.md`](features/ADR-018-stage2-validation-and-gradient-balance-metrics-plan.md) | `design/ADR-018-stage2-validation-and-gradient-balance-metrics.md` |
| [`features/ADR-019-repeated-val-ablation-and-tuning-protocol-plan.md`](features/ADR-019-repeated-val-ablation-and-tuning-protocol-plan.md) | `design/ADR-019-repeated-val-ablation-and-tuning-protocol.md` |

*(Foundational baselines `ADR-009`, `ADR-014`, and `ADR-015` were implemented prior to the
feature-plan workflow and map directly to [`../spec/`](../spec/). Superseded feature plans for
`ADR-002` and `ADR-005` are preserved in [`features/archive/`](features/archive/).)*
