# ADR-007 — Fold-0 Matched Two-Stream Pure-MSE Pretext Evaluation (`EXP-20261128-01`)

**Folder:** `code/notes/eval/baselines/tir_resp/` (see [`README.md`](README.md) for the ADR-008 run of record).
**Status:** measured 2026-11-29. **Non-gating** Stage-2 pretext baseline comparator for ADR-008 §3.2 (`EXP-20261128-01`). Gating downstream adoption still requires paired Stage-3 fine-tuning and ADR-009 session-wide `band_limited_pearson` evaluation.

## What was evaluated

| | |
| :--- | :--- |
| Checkpoint | `/work/scratch/ne95ocyg/exp_20261128_adr007_tir_resp_pure_mse/fold0/stage2/checkpoints/checkpoint-0149.pth` (epoch 149 = all 150; sha256 `dca99276a239…`) |
| Arm | `configs/pretrain/stage2_budget_tir_resp_2stream_anatomy.yaml` + `--grad_balance_freq 50` (pure masked MSE, `signal_weight = 0.5`, `align_weight = 0.0`, `102,528,032` params) |
| Training | 150 epochs, 4× A100, `acc_short` chain (`57608177`–`57654528`), peak VRAM `6.75 GB allocated / 9.25 GB reserved` (batch 16, FP32); `partition.json` `digest` = `dc80d46cf8e7` (= ADR-008) |
| Epoch-149 / Phase-II stats | `loss = 0.4807`, `mse_tir = 0.4274` (vs. ADR-008 `0.769`), `mse_resp = 0.1066`, `val_loss = 1.0151` (`fixed_epoch` 149); Phase-II median `grad_ratio_resp_to_tir = 0.9541` (`p25 0.6975`, `p75 1.1586`, ep149 `0.0745`) |
| Role | Fold-0 **test** (subject-disjoint, 28 assigned → 27 scored subjects, 213 sessions, **1,742 clips** × 5 draws, `--batch_size 16 --seed 0`, `--data_checkpoint` pinned to ADR-008 `checkpoint-0149.pth`) |
| Probe Job | Slurm `57667607` (`acc_short`, `gaoc0001`, A100-SXM4-40GB, git `881aa6c4`), `DONE rc=0 missing=0`, 18:37 wall clock (`scripts/hpc/submit_adr007_probes.sbatch`) |
| Artifacts | Full JSONs in `output/eval/exp_20261128_adr007_fold0/`; trimmed summaries & paired JSON archived in `artifacts/adr007_*_fold0_summary.json` and `artifacts/adr008_vs_adr007_paired_fold0.json` |

## Zero-Shot Results (27 scored subjects, 1,742 clips × 5 draws, 2,000-resample subject bootstrap CI)

| Condition | Subject-median `r_masked` [95% CI] | Subject-median `Var(ŷ)` [95% CI] | Subject-median `peak_err_bpm` [95% CI] | Mean MSE (`z²`) | `mse_const` (`z²`) |
| :--- | :--- | :--- | :--- | ---: | ---: |
| `respmax` (100/100 `scattered`) | `+0.9960 [+0.9957, +0.9967]` | `0.9869 [0.9812, 0.9891]` | `0.00 [0.00, 0.00]` | `0.0118` | `0.9999` |
| `mid` (125/75 `scattered`) | `+0.9957 [+0.9949, +0.9965]` | `0.9748 [0.9701, 0.9800]` | `0.00 [0.00, 0.00]` | `0.0128` | `1.0007` |
| **Mode-1 `TIR-200`** (`200/0`) | **`+0.2266 [+0.1664, +0.2979]`** | **`0.6157 [0.5681, 0.6612]`** | `5.84 bpm [5.04, 6.64]` | **`1.2152`** | `1.0000` |
| **Remote sensing `TIR-900`** (`900/0`) | **`+0.2887 [+0.2000, +0.4040]`** | **`0.4030 [0.3852, 0.4940]`** | `5.49 bpm [3.66, 5.49]` | **`1.0444`** | `1.0000` |
| **`TIR-900-rolled`** (shifted 2.56 s) | `+0.0742 [+0.0049, +0.1152]` | `0.4380 [0.3876, 0.4640]` | `5.49 bpm [5.49, 7.32]` | `1.3206` | `1.0000` |

## Paired Clip-Aligned Comparison (`ADR-008 − ADR-007`, 1,742 / 1,742 matched clips)

| Condition | Metric | Clip-paired mean Δ ± SE | `t` | ADR-008 clip wins | Subject-median paired Δ [95% bootstrap CI] |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **`TIR-200` (Mode 1)** | `r_masked` | **`+0.0945 ± 0.0066`** | **`+14.23`** | **64.9%** | **`+0.0820 [+0.0524, +0.1093]`** |
| **`TIR-200` (Mode 1)** | `var_hat` | `−0.1398 ± 0.0035` | `−39.65` | 16.6% | `−0.1332 [−0.1525, −0.1049]` |
| **`TIR-200` (Mode 1)** | `peak_err_bpm` | **`−0.73 ± 0.10 bpm`** | **`−6.98`** | 40.0% *(lower better)* | **`−0.69 bpm [−1.03, −0.29]`** |
| **`TIR-200` (Mode 1)** | `mse` | **`−0.2358 ± 0.0098`** | **`−23.95`** | — *(lower better)* | **`−0.1960 [−0.2554, −0.1561]`** |
| **`TIR-900` (Full TIR)** | `r_masked` | **`+0.1078 ± 0.0085`** | **`+12.71`** | **64.7%** | **`+0.0900 [+0.0489, +0.1299]`** |
| **`TIR-900` (Full TIR)** | `var_hat` | `+0.1922 ± 0.0064` | `+29.88` | 75.4% | `+0.1857 [+0.1465, +0.2234]` |
| **`TIR-900` (Full TIR)** | `peak_err_bpm` | **`−1.46 ± 0.16 bpm`** | **`−8.89`** | — *(lower better)* | `0.00 bpm [−1.83, 0.00]` |
| **`TIR-900` (Full TIR)** | `mse` | `−0.0408 ± 0.0128` | `−3.19` | — *(lower better)* | `−0.0236 [−0.1124, +0.0156]` |
| **`TIR-900-rolled`** | `r_masked` | `+0.0125 ± 0.0085` | `+1.47` | 52.1% | `+0.0046 [−0.0164, +0.0417]` *(tie)* |

## Gate Verdicts (per `EXP-20261128-01` §5 & §9)

- **G1 (Contract & neutrality):** **PASS** — `digest = dc80d46cf8e7` matches ADR-008; pure-MSE neutral path verified.
- **G2 (`grad_ratio` calibration):** **PASS (`≲ 2.0` hypothesis confirmed)** — Phase-II median `grad_ratio = 0.9541` (~70× below ADR-008's `66.5`), confirming that the composite + InfoNCE terms amplify respiration gradients ~7× beyond the 10× `signal_weight` multiplier; pure MSE also reached much lower visual MSE (`mse_tir = 0.427` vs. ADR-008 `0.769`).
- **G3 (Stage-2 paired pretext):** **Outcome Regime #3 (Clear ADR-008 Stage-2 Win, Pure MSE non-collapsed in `Var(ŷ)` but fails `mse_const`)** — pure MSE avoids flat-line variance collapse (`Var = 0.62` / `0.40`, `r = +0.227 / +0.289`) yet stays worse than `mse_const = 1.000` (`1.215` / `1.044`), and ADR-008 beats it decisively on `r_masked` (`+0.082 / +0.090`, 95% CI > 0, `t > 12`), `mse`, and `peak_err_bpm`, while tying on the rolled-TIR control (`+0.005`, CI spans `0`).
- **G4 (Downstream Stage-3 Go/No-Go):** **Not yet evaluated** — next required step is paired Stage-3 fine-tuning + ADR-009 session-wide `band_limited_pearson` on both encoders.
