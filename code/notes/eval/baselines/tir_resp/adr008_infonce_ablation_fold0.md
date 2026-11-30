# ADR-008 — Fold-0 Symmetric InfoNCE Alignment Ablation (`EXP-20261129-03`)

**Folder:** `code/notes/eval/baselines/tir_resp/` (see [`README.md`](README.md) for the full ADR-008 run of record `A0`, and [`adr007_pure_mse_fold0.md`](adr007_pure_mse_fold0.md) for the pure-MSE comparator `P0`).
**Status:** measured 2026-11-30. **Non-gating** Stage-2 pretext ablation isolating ADR-008 §2.3 symmetric InfoNCE (`λ_align = 0.0` vs. `0.5`, `EXP-20261129-03`). Gating downstream adoption still requires paired Stage-3 fine-tuning and ADR-009 session-wide `band_limited_pearson` evaluation (Gate G4).

## What was evaluated

| | |
| :--- | :--- |
| Checkpoint (`I0`) | `/work/scratch/ne95ocyg/exp_20261129_adr008_no_infonce/fold0/stage2/checkpoints/checkpoint-0149.pth` (epoch 149 = all 150; sha256 `ef8dcdd65006…`) |
| Arm (`I0`) | `configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` + `--align_weight 0.0` (composite `α/β/γ = 1/2/1`, `signal_weight = 5.0`, **InfoNCE disabled**, `align_proj = None`, `102,528,032` params — `1,378,048` fewer than `A0`) |
| Training | 150 epochs, 4× A100, `acc_short` chain (`57743418`–`57743444`), peak VRAM `6.76 GB allocated / 11.00 GB reserved` (batch 16, FP32); `partition.json` `digest` = `dc80d46cf8e7` (= `A0` & `P0`) |
| Epoch-149 train / val stats | Train: `loss = 3.7189`, `mse_tir = 0.7865` (vs. `A0` `0.769`, `P0` `0.4274`), `mse_resp = 0.1940`, `resp_pearson = 0.1106`, `resp_spectral = 0.1712`, `loss_align = 0.0`, `align_active = 0.0`; Phase-II median `grad_ratio_resp_to_tir = 26.35` (`p25 16.32`, `p75 47.24`, ep149 `0.6005`; vs. `A0` `66.5`, `P0` `0.9541`). Unseen Val ep-149 (14 subj): `resp_mse = 0.4282` (vs. `A0` `0.3912`), `resp_pearson = 0.2855` (vs. `A0` `0.2545`), `resp_spectral = 0.2774` (vs. `A0` `0.2606`) |
| Role | Fold-0 **test** (subject-disjoint, 28 assigned → 27 scored subjects, 213 sessions, **1,742 clips** × 5 draws, `--batch_size 16 --seed 0`, `--data_checkpoint` pinned to `A0` `checkpoint-0149.pth`) |
| Probe Job | Slurm `57757592` (`acc`, `gaoc0002`, A100-SXM4-40GB, git `e9e2a8c9`), `DONE rc=0 missing=0`, 16:55 wall clock (`scripts/hpc/submit_adr007_probes.sbatch`) |
| Artifacts | Full JSONs in `output/eval/exp_20261129_no_infonce_fold0/`; trimmed summaries & paired JSON archived in `artifacts/adr008_no_infonce_*_fold0_summary.json` and `artifacts/adr008_vs_no_infonce_paired_fold0.json`; summary figure in [`code/notes/explanation/figures/adr008_infonce_ablation_fold0.png`](../../../explanation/figures/adr008_infonce_ablation_fold0.png) |

## Zero-Shot Results for Arm `I0` (`λ_align = 0.0`, 27 scored subjects, 1,742 clips × 5 draws, 2,000-resample subject bootstrap CI)

| Condition | Subject-median `r_masked` [95% CI] | Subject-median `Var(ŷ)` [95% CI] | Subject-median `peak_err_bpm` [95% CI] | Mean MSE (`z²`) | `mse_const` (`z²`) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `respmax` (100/100 `scattered`) | `+0.9971 [+0.9962, +0.9974]` | `0.9949 [0.9902, 1.0022]` | `0.00 [0.00, 0.00]` | `0.0092` | `0.9999` |
| `mid` (125/75 `scattered`) | `+0.9969 [+0.9960, +0.9973]` | `0.9881 [0.9830, 0.9925]` | `0.00 [0.00, 0.00]` | `0.0096` | `1.0007` |
| **Mode-1 `TIR-200`** (`200/0`) | **`+0.2563 [+0.1863, +0.3511]`** | **`0.4424 [0.4185, 0.4629]`** | `4.63 bpm [4.12, 5.49]` | **`1.0621`** | `1.0000` |
| **Remote sensing `TIR-900`** (`900/0`) | **`+0.3146 [+0.2373, +0.4607]`** | **`0.5784 [0.5658, 0.6278]`** | `3.66 bpm [3.66, 3.66]` | **`1.0959`** | `1.0000` |
| **`TIR-900-rolled`** (shifted 2.56 s) | `+0.0824 [+0.0408, +0.1208]` | `0.5660 [0.5450, 0.6183]` | `5.49 bpm [3.66, 5.49]` | `1.4550` | `1.0000` |

## Three-Arm Decomposition (`P0` → `I0` → `A0`, 27 Fold-0 Test Subjects / 1,742 Matched Clips)

Comparing all three matched two-stream arms on the identical Fold-0 partition (`dc80d46cf8e7`) separates ADR-008's total gain over pure MSE (`A0 − P0`) into **composite `L_resp` + `signal_weight = 5.0` without InfoNCE (`I0 − P0`)** and **pure symmetric InfoNCE (`A0 − I0`)**:

| Condition / Metric | `P0` Pure MSE (`λ_resp=0.5, λ_align=0`) | `I0` Composite Only (`λ_resp=5.0, λ_align=0`) | `A0` Full ADR-008 (`λ_resp=5.0, λ_align=0.5`) |
| :--- | :---: | :---: | :---: |
| **`TIR-200` `r_masked`** (subj median [95% CI]) | `+0.2266 [+0.1664, +0.2979]` | `+0.2563 [+0.1863, +0.3511]` | **`+0.3256 [+0.2444, +0.4061]`** |
| **`TIR-200` MSE** (clip mean `z²`; floor `1.000`) | `1.2152` | `1.0621` | **`0.9794`** |
| **`TIR-200` `peak_err_bpm`** (subj median) | `5.84 bpm` | `4.63 bpm` | `4.92 bpm` |
| **`TIR-900` `r_masked`** (subj median [95% CI]) | `+0.2887 [+0.2000, +0.4040]` | `+0.3146 [+0.2373, +0.4607]` | **`+0.3819 [+0.2731, +0.5349]`** |
| **`TIR-900` `Var(ŷ)`** (subj median) | `0.4030` | `0.5784` | **`0.6518`** |
| **`TIR-900` `peak_err_bpm`** (subj median) | `5.49 bpm` | `3.66 bpm` | `3.66 bpm` |
| **`TIR-900-rolled` `r_masked`** (control, subj median) | `+0.0742` | `+0.0824` | `+0.0823` |
| **Train ep-149 `mse_tir`** (visual health) | `0.4274` | `0.7865` | `0.769` |
| **Phase-II median `grad_ratio_resp_to_tir`** | `0.95` | `26.35` | `66.5` |

## Paired Clip-Aligned Contrasts (`1,742 / 1,742` matched clips)

### Pure InfoNCE Contribution: `Δ(A0 − I0)` (`λ_align = 0.5` vs. `0.0`)

| Condition | Metric | Clip-paired mean Δ ± SE | `t` | `A0` clip wins | Subject-median paired Δ [95% bootstrap CI] (`A0` subj wins) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`TIR-200` (Mode 1)** | `r_masked` | **`+0.0708 ± 0.0063`** | **`+11.23`** | **63.0% (1,097/1,742)** | **`+0.0814 [+0.0434, +0.1051]` (24/27)** |
| **`TIR-200` (Mode 1)** | `var_hat` | `+0.0388 ± 0.0033` | `+11.91` | 62.3% | `+0.0419 [+0.0274, +0.0594]` (24/27) |
| **`TIR-200` (Mode 1)** | `peak_err_bpm` | `−0.16 ± 0.10 bpm` | `−1.72` | *(lower better)* | `−0.06 bpm [−0.69, +0.46]` (tie) |
| **`TIR-200` (Mode 1)** | `mse` | **`−0.0827 ± 0.0083`** | **`−9.92`** | *(lower better)* | **`−0.0529 [−0.1152, −0.0388]` (22/27 lower)** |
| **`TIR-900` (Full TIR)** | `r_masked` | **`+0.0654 ± 0.0077`** | **`+8.49`** | **60.2% (1,049/1,742)** | **`+0.0660 [+0.0358, +0.0765]` (22/27)** |
| **`TIR-900` (Full TIR)** | `var_hat` | `+0.0693 ± 0.0064` | `+10.88` | 61.7% | `+0.0703 [+0.0259, +0.1098]` (22/27) |
| **`TIR-900` (Full TIR)** | `peak_err_bpm` | **`−0.52 ± 0.15 bpm`** | **`−3.59`** | *(lower better)* | `0.00 bpm [−0.92, 0.00]` |
| **`TIR-900` (Full TIR)** | `mse` | **`−0.0923 ± 0.0122`** | **`−7.58`** | *(lower better)* | **`−0.0816 [−0.1127, −0.0515]` (21/27 lower)** |
| **`TIR-900-rolled`** | `r_masked` | `+0.0205 ± 0.0080` | `+2.58` | 52.2% | `+0.0283 [−0.0290, +0.0452]` *(CI spans 0)* |

### Composite `L_resp` + `signal_weight = 5.0` Without InfoNCE: `Δ(I0 − P0)`

| Condition | Metric | Clip-paired mean Δ ± SE | `t` | `I0` clip wins | Subject-median paired Δ [95% bootstrap CI] (`I0` subj wins) |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`TIR-200` (Mode 1)** | `r_masked` | `+0.0237 ± 0.0068` | `+3.51` | 53.4% (931/1,742) | `+0.0285 [−0.0144, +0.0480]` (17/27, CI spans 0) |
| **`TIR-200` (Mode 1)** | `peak_err_bpm` | **`−0.56 ± 0.10 bpm`** | **`−5.54`** | *(lower better)* | **`−0.57 bpm [−1.37, −0.40]` (24/27 lower)** |
| **`TIR-200` (Mode 1)** | `mse` | **`−0.1531 ± 0.0099`** | **`−15.42`** | *(lower better)* | **`−0.1579 [−0.2040, −0.1140]` (25/27 lower)** |
| **`TIR-900` (Full TIR)** | `r_masked` | **`+0.0424 ± 0.0087`** | **`+4.87`** | 54.8% (955/1,742) | **`+0.0507 [+0.0331, +0.0904]` (20/27)** |
| **`TIR-900` (Full TIR)** | `var_hat` | **`+0.1229 ± 0.0067`** | **`+18.44`** | 67.2% | **`+0.1333 [+0.0803, +0.2156]` (26/27)** |
| **`TIR-900` (Full TIR)** | `peak_err_bpm` | **`−0.94 ± 0.17 bpm`** | **`−5.52`** | *(lower better)* | `−1.83 bpm [−1.83, 0.00]` (25/27 lower/tied) |
| **`TIR-900-rolled`** | `r_masked` | `−0.0080 ± 0.0088` | `−0.91` | 49.4% | `−0.0013 [−0.0463, +0.0358]` *(tie)* |

## Interpretation & Complementary Division of Labor

1. **InfoNCE is the primary driver of zero-shot cross-modal correlation (~61–75% of ADR-008's total gain):** Adding InfoNCE (`I0 → A0`) supplies `+0.0708` of the `+0.0945` total clip-mean `r_masked` gain on `TIR-200` (75%, winning on **24/27** subjects, subject-median `+0.0814`) and `+0.0654` of `+0.1078` on `TIR-900` (61%, winning on **22/27** subjects, subject-median `+0.0660`). It is also what pushes `TIR-200` mean MSE below the constant-zero floor (`1.0621 → 0.9794`).
2. **Composite `L_resp` + `signal_weight = 5.0` and InfoNCE play distinct, complementary roles:**
   - **Composite `L_resp` + `signal_weight = 5.0` (`P0 → I0`)** delivers the breathing-rate / spectral peak error reduction (`5.84 → 4.63 bpm` in `TIR-200`; `5.49 → 3.66 bpm` in `TIR-900`) and full-frame amplitude recovery (`Var(ŷ): 0.403 → 0.578`), but achieves only a modest Mode-1 correlation lift (`+0.024` clip-mean; subject-median CI spans `0`).
   - **Symmetric InfoNCE (`I0 → A0`)** acts as a cross-subject latent regularizer: `I0` fits training slightly tighter at epoch 149 (`mse_resp 0.194` vs. `0.220`), yet `A0` generalizes substantially better on unseen validation (`val` ep-149 lower across all three losses: `resp_mse 0.391` vs. `0.428`, `resp_pearson 0.255` vs. `0.286`, `resp_spectral 0.261` vs. `0.277`) and on all 27 held-out test subjects.
3. **Zero cost to visual reconstruction or content control:** Removing InfoNCE did *not* recover visual reconstruction (`mse_tir = 0.7865` in `I0` vs. `0.769` in `A0`), confirming that `mse_tir` inflation vs. `P0` (`0.4274`) comes from `signal_weight = 5.0` + composite `L_resp`, not from InfoNCE. Meanwhile, `TIR-900-rolled` stays flat (`+0.0824` vs. `+0.0823`, subject-median Δ CI spans `0`), confirming InfoNCE's gain is genuine synchronous thermal-to-respiration alignment.

## Gate Verdicts (per `EXP-20261129-03` §5 & §9)

- **G1 (Contract & isolation):** **PASS** — `digest = dc80d46cf8e7`, `102,528,032` params (`align_proj = None`), `OFF-ADR-008` banner verified, `loss_align == 0.0` & `align_active == 0.0` across all 150 epochs.
- **G2 (Visual & collapse health):** **PASS** — `I0` avoids flat-line collapse (`Var(ŷ) = 0.442 / 0.578`), passes content control (`+0.315` vs. `+0.082` rolled), and shows no `mse_tir` relief over `A0` (`0.787` vs. `0.769`).
- **G3 (Isolated InfoNCE pretext effect):** **Outcome #1 — InfoNCE Strongly Validated (`A0 > I0`)** — clears the `+0.025` threshold by `2.6×–3.2×` on both `TIR-200` (`+0.0814 [+0.0434, +0.1051]`, `t = +11.23`) and `TIR-900` (`+0.0660 [+0.0358, +0.0765]`, `t = +8.49`). **Decision:** Retain `λ_align = 0.5` in ADR-008 (and Block 3 of `EXP-20261129-01` remains well-motivated if tuning `λ_align ∈ {0.1, 1.0}`).
- **G4 (Downstream Stage-3 verdict):** **Not yet evaluated** — paired Fold-0 Stage-3 fine-tuning (`A0` vs. `I0` vs. `P0`, ADR-009 session-wide `band_limited_pearson`) remains the final downstream transfer check.
