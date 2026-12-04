# Stage-2 5-Arm Objective Ablation (`2 × 2` Factorial at `sw = 1.0` + `sw = 5.0` Anchor): Findings & Why Pure MSE Stopped Collapsing

*Plain-English synthesis note (2026-12-04). Summarizes the 5-arm Fold-0 `ADR-019` (`R = 5` repeats, 13–14 validation subjects/repeat, 55 unique subjects, `bf16`, `sat9.95-0.5s`, `scattered`) Stage-2 objective ablation spanning [`EXP-20261203-01`](../plan/experiments/exp_20261203_adr007_tir_resp_pure_mse.md), [`EXP-20261203-02`](../plan/experiments/exp_20261203_adr008_composite_sw1_noalign.md), [`EXP-20261204-01`](../plan/experiments/exp_20261204_adr008_composite_sw1_align05.md), [`EXP-20261204-02`](../plan/experiments/exp_20261204_adr008_composite_sw5_align05.md), and [`EXP-20261204-03`](../plan/experiments/exp_20261204_pure_mse_sw1_align05.md). Authoritative design contracts and code live in [`ADR-007`](../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md), [`ADR-008`](../design/ADR-008-composite-objective-and-cross-modal-alignment.md), [`ADR-016`](../design/ADR-016-mixed-precision-and-ddp-accumulation.md), [`ADR-019`](../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md), `code/core/multimae.py`, `code/core/resp_composite.py`, and `code/core/align_infonce.py`; nothing here overrides them.*

![5-Arm Stage-2 Ablation: Complete 2x2 Factorial at sw=1.0 + sw=5.0 Canonical](figures/exp_20261204_5arm_2x2_comparison.png)

*Figure: `code/notes/explanation/figures/exp_20261204_5arm_2x2_comparison.png`. Official `ADR-019` paired comparison JSONs live under `$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse/fold0/report/` (`repeats_comparison_5arms_2x2.json`, `repeats_comparison_mse_tir_5arms_2x2.json`).*

---

## 1. The `2 × 2` Factorial Grid (`signal_weight = 1.0`) + `sw = 5.0` Extension

All five arms share identical Fold-0 `ADR-019` repeat partitions (`manifest_digest = 85dc1ccd...`, locked outer `test_digest = f1587bf2...`), `bf16` autocast (with FP32-guarded InfoNCE & composite loss), `tirroi_..._v3_fa9f91bdd5`, `respgrid_..._sat9.95-0.5s_..._3f1f08e91f`, and `ADR-007` anatomy-aware `scattered` masking (`n_budget = 200`, `150` epochs).

The four `signal_weight = 1.0` arms form a clean **`2 × 2` factorial** across two binary factors:
- **Rows — Respiration waveform loss (`L_resp`):** Pure MSE (`α=1, β=0, γ=0`) vs. `ADR-008` Composite (`α=1, β=2, γ=1`: `MSE + 2·Pearson + 1·Spectral`).
- **Columns — Cross-modal InfoNCE (`λ_align`):** Off (`0.0`) vs. On (`0.5`).

| Waveform Loss \ InfoNCE | **`align_weight = 0.0`** *(InfoNCE OFF)* | **`align_weight = 0.5`** *(InfoNCE ON)* | **Row Effect (`InfoNCE ON − OFF`)** |
| :--- | :--- | :--- | :--- |
| **Pure MSE** (`1/0/0`, `sw=1.0`) | **`pure_mse_sw1`** (`EXP-20261203-01`)<br>• `TIR-200 r`: **`+0.337 ± 0.090`**<br>• `TIR-900 r`: **`+0.472 ± 0.113`**<br>• `TIR-900 − Rolled`: `+0.399`<br>• `Var(ŷ)`: **`0.620 / 0.666`**<br>• `MSE`: `1.057 / 0.897`<br>• `Peak Err`: `5.05 / 3.39 bpm`<br>• `Val mse_tir / resp`: **`0.722`** / `0.447` | **`pure_mse_sw1_align05`** (`EXP-20261204-03`)<br>• `TIR-200 r`: `+0.203 ± 0.065`<br>• `TIR-900 r`: `+0.228 ± 0.102`<br>• `TIR-900 − Rolled`: `+0.169`<br>• `Var(ŷ)`: `0.513 / 0.341`<br>• `MSE`: `1.194 / 1.043`<br>• `Peak Err`: `5.73 / 5.22 bpm`<br>• `Val mse_tir / resp`: `0.735 / 0.514` | **Severe collapse:**<br>• `TIR-200`: **`−0.133`** (`CI [−0.187, −0.096]`)<br>• `TIR-900`: **`−0.244`** (`CI [−0.298, −0.107]`)<br>• `TIR-900 Var`: **`−0.325`** (`0/5` wins)<br>*(Phase-I flatline stall)* |
| **ADR-008 Composite** (`1/2/1`, `sw=1.0`) | **`adr008_sw1_noalign`** (`EXP-20261203-02`)<br>• `TIR-200 r`: `+0.318 ± 0.042`<br>• `TIR-900 r`: `+0.421 ± 0.069`<br>• `TIR-900 − Rolled`: `+0.372`<br>• `Var(ŷ)`: `0.480 / 0.468`<br>• `MSE`: `1.021 / 0.892`<br>• `Peak Err`: `5.06 / 3.66 bpm`<br>• `Val mse_tir / resp`: `0.731 / 0.434` | **`adr008_sw1_align05`** (`EXP-20261204-01`)<br>• `TIR-200 r`: **`+0.320 ± 0.036`** *(tightest SD)*<br>• `TIR-900 r`: `+0.434 ± 0.071`<br>• `TIR-900 − Rolled`: **`+0.404`** *(cleanest)*<br>• `Var(ŷ)`: `0.451 / 0.501`<br>• `MSE`: **`0.997 / 0.887`** *(best)*<br>• `Peak Err`: **`4.72`** / `3.48 bpm`<br>• `Val mse_tir / resp`: `0.735` / **`0.415`** *(best)* | **Consistent mild gain:**<br>• `TIR-200`: `+0.002`<br>• `TIR-900`: `+0.013` (`Var +0.034`, `CI > 0`)<br>• Best `MSE` (`< 1.00`), rate, `val mse_resp`, & content gap |

### The 5th Arm (`signal_weight = 5.0` Canonical Extension)
Off the bottom-right cell (`adr008_sw1_align05`), raising only `signal_weight: 1.0 → 5.0` yields **`adr008_sw5_align05`** (`EXP-20261204-02`):
- `TIR-200 r = +0.293 ± 0.062`, `TIR-900 r = +0.379 ± 0.062` (**`−0.055`** vs. `adr008_sw1_align05`, 55-subject CI `[−0.084, −0.047]`; **`−0.094`** vs. `pure_mse_sw1`, CI `[−0.171, −0.029]`), `Var(ŷ) = 0.394 / 0.433`, `TIR-900 MSE = 0.927`, `Stage-2 Val mse_tir = 0.803` (`0/5` wins vs. `pure_mse_sw1`, `t_corr = −6.65`), `Phase-II grad_ratio = 18–69×`.

---

## 2. Why Pure MSE Used to Collapse to the Mean — and What Actually Flipped It

Before `ADR-007`, pure MSE suffered flatline collapse under 100% missing sensor (`K_resp = 0`), which motivated `ADR-008` (drafted 2026-11-25, prior to any 2-stream pure-MSE baseline). Tracing the full lineage shows that **neither `bf16` nor `ADR-019` 5-repeat validation caused the flip**:

| Generation | Streams & Masking | `signal_weight` | `resp_cache` | Precision / Split | Mode-1 `r` | `TIR-900 r` | `Var(ŷ)` | Outcome |
| :--- | :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- |
| **4-stream** *(legacy)* | `tir,rgb2d,bp,resp`, uniform, `N=350` | `0.5` | legacy | FP32 / Fold-0 test | `+0.006` | — | `≈ 0` | **Flatline collapse** |
| **3-stream** (`ADR-005`) | `tir,rgb2d,resp`, uniform, `N=350` | `0.5` | `sat1.0s` | FP32 / Fold-0 test | `+0.113` | — | collapsed | **Severe shrinkage** |
| **2-stream `P0`** (`EXP-20261128-01`) | `tir,resp`, **anatomy-aware**, `N=200` | `0.5` | `sat1.0s` | FP32 / Fold-0 test | `+0.227` | `+0.289` | `0.616 / 0.403` | **Collapse already gone** |
| **2-stream `pure_mse_sw1`** (`EXP-20261203-01`) | `tir,resp`, **anatomy-aware**, `N=200` | **`1.0`** | **`sat0.5s`** | `bf16` / 5-rep `val` | **`+0.337`** | **`+0.472`** | **`0.620 / 0.666`** | **Strong sensing** *(bimodal)* |

Four real changes drove this transition:
1. **`ADR-007` (2-stream + anatomy-aware `A_core`) broke the flatline collapse.** Guaranteeing 1–2 nostril/philtrum core tubes on every step without `rgb2d`/`bp` interference lifted thermal conditioning past the $\pm 60^\circ$ phase threshold of `ADR-008 §1.2.1`—even in FP32 at `sw = 0.5` (`P0`).
2. **Reversed gradient-dilution assumption made `sw = 5.0` an overdose.** Because `MaskedMSELoss` uses mean reduction (not sum), averaging over `~135×` more `tir` scalars shrinks `tir`'s gradient L2 norm by `~11.6×` ([`adr008_signal_weight_and_gradient_balance.md`](adr008_signal_weight_and_gradient_balance.md)). Consequently, `pure_mse_sw1` naturally lands at ~`1:1` Phase-II `resp/tir` gradient balance (`0.86–1.48×`, `train mse_tir = 0.502`), whereas `adr008_sw5_align05` hits `18–69×` dominance and starves visual learning (`train mse_tir = 0.797`, `val = 0.803`).
3. **Doubling Pure MSE's weight (`0.5 → 1.0`) + tightening `SAT_MIN_S` (`1.0 s → 0.5 s`, PR #80).** Removing ~192 heavily `-10 V` rail-clipped training clips disproportionately helped squared-error loss, and once away from zero on unit-variance targets, minimizing MSE ($\operatorname{Var}(\hat{y}) + 1 - 2\sqrt{\operatorname{Var}(\hat{y})}\,r$) directly maximizes Pearson `r` with smoother gradients.
4. **5-repeat validation (`ADR-019`) exposed split/basin volatility.** `pure_mse_sw1` is strongly bimodal across splits (`TIR-900` on `R0–R2`: `+0.575, +0.512, +0.570`; on `R3–R4`: `+0.368, +0.336`, where all three composite arms beat it).

---

## 3. Five Key Stage-2 Conclusions

1. **The conditional-mean flatline trap (`ADR-008 §1.2.1`) is real — Pure MSE walks a razor's edge around it.**
   - Alone (`pure_mse_sw1`), Pure MSE escapes collapse under `ADR-007`, but remains bimodal (`SD ±0.090 / ±0.113`).
   - Adding `InfoNCE` (`align_weight = 0.5`) directly to Pure MSE (`pure_mse_sw1_align05`) immediately re-triggers the flatline trap during Phase I: `0.5 · L_align ≈ 1.95` hijacks optimization (`tr_align: 3.90 → 0.117` by ep 10) while trapping the respiration decoder at zero (`tr_resp = 1.004` at ep 10, `0.888` at ep 19 vs. `0.322 / 0.129` without InfoNCE), crashing zero-shot sensing to `TIR-200 = +0.203`, `TIR-900 = +0.228`, `Var = 0.341`.
2. **Strong `2 × 2` synergy: `InfoNCE` requires `Composite L_resp` (`Pearson + Spectral`) to work.**
   - Adding `2·Pearson + 1·Spectral` on top of `align = 0.5` (`pure_mse_sw1_align05 → adr008_sw1_align05`) delivers a massive **`+0.116` (`TIR-200`, `0/5` losses) / `+0.206` (`TIR-900`, `0/5` losses)** rescue (`TIR-200 Peak Err −1.01 bpm`, `t = −9.15`). `MaskedPearsonLoss`'s $1/\|\tilde{p}\|_2$ repulsion breaks the Phase-I flatline saddle point immediately (`tr_resp = 0.290` at ep 10), allowing InfoNCE and waveform decoding to co-adapt.
3. **Visual encoder health (`mse_tir`) governs zero-shot sensing; retire `signal_weight = 5.0` under `scattered`.**
   - Cutting `signal_weight` from `5.0 → 1.0` improved every metric (`TIR-900 r +0.055`, `CI > 0`; `val mse_tir 0.803 → 0.735`; `val mse_resp 0.425 → 0.415`).
4. **`pure_mse_sw1` and `adr008_sw1_align05` sit on a Pareto frontier (statistically tied on `r_masked`).**
   - Paired `adr008_sw1_align05` vs. `pure_mse_sw1` on `r_masked` straddles zero on both `TIR-200` (`Δ = −0.017`, CI `[−0.044, +0.018]`) and `TIR-900` (`Δ = −0.038`, CI `[−0.052, +0.029]`).
   - **`pure_mse_sw1`** leads on mean `r_masked`, `Var(ŷ)` (`0.620 / 0.666`), and visual `mse_tir` (`0.722`), with a simpler objective, at the cost of `2.5×` wider cross-repeat SD (`±0.090`), `TIR-200 MSE = 1.057 > 1.00`, and higher rolled control (`+0.074`).
   - **`adr008_sw1_align05`** leads on pointwise calibration (`TIR-200 MSE = 0.997 < 1.00`, CI strictly better than Pure MSE; `TIR-900 MSE = 0.887`; `val mse_resp = 0.415`), `TIR-200` rate error (`4.72 bpm`), cleanest content separation (`+0.404`), and cross-repeat stability (`SD ±0.036`).
5. **Next gating step (`EXP-20261204-04`):**
   - Under `scattered` placement, Mode-2 inpainting is trivially `r ≈ +0.997` for all 5 arms, so further Stage-2 weight tuning has diminishing returns. Retire `adr008_sw5_align05` and `pure_mse_sw1_align05`, and promote the two finalists (**`pure_mse_sw1`** and **`adr008_sw1_align05`**) alongside Stage-1 **`videomae:k400`** direct into the gating 5-fold Stage-3 `ADR-009` evaluation ([`exp_20261204_stage3_value_of_stage2_kfold.md`](../plan/experiments/exp_20261204_stage3_value_of_stage2_kfold.md)) — or test them under `ADR-017 masked_span` for matched multi-second waveform inpainting.
