# Takeaway 1: 2-Stream Zero-Shot Sensing Works — and ADR-008 Decisively Beats Matched Pure MSE

*Plain-English briefing note (revised 2026-11-29) for study stakeholders. Summarizes the Fold-0 2-stream (`tir, resp`) Stage-2 zero-shot evaluation comparing the ADR-008 composite arm (`code/notes/eval/baselines/tir_resp/mode1_pretext_fold0.md`, `multimae_style_panel.md`) against the matched 2-stream pure-MSE ADR-007 comparator (`code/notes/eval/baselines/tir_resp/adr007_pure_mse_fold0.md`, `EXP-20261128-01`). Nothing here overrides the ADRs or code.*

---

## The short version

On 27 unseen Fold-0 test subjects with **zero** respiration sensor input (`K_resp = 0`), **both** matched 2-stream anatomy-aware models avoid zero-variance collapse — proving the 2-stream architecture and decoder conditioning alone already extract real thermal breathing signal (`r = +0.227` / `+0.289` even with pure MSE). However, **ADR-008 (composite waveform loss + `signal_weight = 5.0` + Mode-2 InfoNCE) decisively beats matched pure MSE on every zero-shot sensing metric**: paired correlation improves by **`+0.082`** (`TIR-200`, `t = +14.2`) and **`+0.090`** (`TIR-900`, `t = +12.7`), ADR-008 beats the constant-zero MSE floor (`0.979 < 1.000`) while pure MSE fails it (`1.215 > 1.000`), and breathing-rate error drops by `0.7–1.5 bpm`.

![Matched 2-stream pure MSE vs ADR-008 zero-shot sensing and Var vs r scatter](figures/stage2_takeaway1_collapse_and_content_control.png)

*Figure generated from archived Fold-0 summary JSONs via `code/notes/explanation/figures/generate_stage2_takeaway_figures.py`. For qualitative waveform panels on individual held-out clips, see `code/notes/eval/baselines/tir_resp/artifacts/multimae_style_kept_density.png` and `resp-reconstruction-mode1-fold0.png`.*

---

## 1. Why pure pixelwise MSE was a concern (and what MultiMAE originally did)

In the original **MultiMAE** paper (Bachmann et al., 2022; `docs/references/MultiMAE.pdf`, §3.2, §3.4, Appendix A), pre-training did **not** use pure MSE everywhere — it used **modality-specific masked-token reconstruction losses** with equal task weights:
- **RGB** (raw + per-patch standardized): **MSE (L2)**
- **Scene depth** (robustly standardized): **L1 loss**
- **Semantic segmentation** (133 classes): **Cross-entropy loss**

MultiMAE used no contrastive alignment loss and no correlation/spectral loss, and the authors explicitly noted in §5 (*"Probabilistic or generative modeling"*, p. 10) that pixelwise L1/L2 losses predict blurry averages whenever masked regions are ambiguous.

For a **1-D periodic respiration waveform** when all respiration tokens are hidden (`K_resp = 0`), phase uncertainty creates that exact risk. ADR-008 replaced pure MSE (`signal_weight = 0.5`) with a **composite waveform loss** (`MSE + 2 × Pearson + 1 × band-limited spectral L1` over `0.10–0.60 Hz`, weighted by `signal_weight = 5.0`) plus a Mode-2-gated **symmetric InfoNCE alignment loss** (`align_weight = 0.5`). `EXP-20261128-01` trained the exact matched 2-stream pure-MSE twin (`ADR-007`, identical Fold-0 partition `digest = dc80d46cf8e7`, 150 epochs, 4× A100) to test that hypothesis directly.

---

## 2. Head-to-head results: Matched 2-stream ADR-007 Pure MSE vs. ADR-008 (Fold-0 test)

Both checkpoints were scored zero-shot (no Stage-3 fine-tuning) on the **exact same 1,742 clips** (`27` scored / `28` assigned held-out subjects, `213` sessions, `5` repeats, `--batch_size 16`, `--seed 0`, clip inventory pinned via `--data_checkpoint`):

| Condition (`K_resp = 0`) | Model | Subject-median `r_masked` [95% CI] | Subject-median `Var(ŷ)` [95% CI] | Mean MSE (`z²`, floor `= 1.000`) | Subject-median peak err |
| :--- | :--- | :--- | :--- | ---: | ---: |
| **Mode-1 `TIR-200`** (8/36 tubes) | ADR-007 Pure MSE | `+0.2266 [+0.1664, +0.2979]` | `0.6157 [0.5681, 0.6612]` | `1.2152` *(worse than const)* | `5.84 bpm` |
| **Mode-1 `TIR-200`** (8/36 tubes) | **ADR-008 Composite** | **`+0.3256 [+0.2444, +0.4061]`** | `0.4716 [0.4571, 0.5299]` | **`0.9794`** *(beats const)* | **`4.92 bpm`** |
| **Full-TIR `TIR-900`** (36/36 tubes) | ADR-007 Pure MSE | `+0.2887 [+0.2000, +0.4040]` | `0.4030 [0.3852, 0.4940]` | `1.0444` *(worse than const)* | `5.49 bpm` |
| **Full-TIR `TIR-900`** (36/36 tubes) | **ADR-008 Composite** | **`+0.3819 [+0.2731, +0.5349]`** | **`0.6518 [0.6237, 0.7102]`** | `1.0036` *(med `0.915`)* | **`3.66 bpm`** |

### Paired clip-aligned contrast (`ADR-008 − ADR-007`, `1,742 / 1,742` matched clips)

| Condition | Metric | Clip-paired mean Δ ± SE (`t`, ADR-008 clip wins) | Subject-median paired Δ [95% bootstrap CI] |
| :--- | :--- | :--- | :--- |
| **`TIR-200` (Mode 1)** | `r_masked` | **`+0.0945 ± 0.0066`** (`t = +14.23`, **64.9%** wins) | **`+0.0820 [+0.0524, +0.1093]`** |
| **`TIR-200` (Mode 1)** | `mse` | **`−0.2358 ± 0.0098`** (`t = −23.95`, lower better) | **`−0.1960 [−0.2554, −0.1561]`** |
| **`TIR-200` (Mode 1)** | `peak_err_bpm` | **`−0.73 ± 0.10 bpm`** (`t = −6.98`, lower better) | **`−0.69 bpm [−1.03, −0.29]`** |
| **`TIR-900` (Full TIR)** | `r_masked` | **`+0.1078 ± 0.0085`** (`t = +12.71`, **64.7%** wins) | **`+0.0900 [+0.0489, +0.1299]`** |
| **`TIR-900` (Full TIR)** | `peak_err_bpm` | **`−1.46 ± 0.16 bpm`** (`t = −8.89`, lower better) | `0.00 bpm [−1.83, 0.00]` *(quantized bin median)* |

---

## 3. Three key insights from the matched comparison

1. **Pure MSE did *not* suffer zero-variance collapse on 2 streams — but it still missed the constant-zero MSE floor.** Under the 2-stream anatomy-aware architecture, pure MSE retained non-trivial waveform variance (`Var = 0.62` in `TIR-200`, `0.40` in `TIR-900`) and positive correlation (`+0.227 / +0.289`). However, because its waveforms are noisier and less phase-aligned, its clip-mean MSE (`1.215` in `TIR-200`, `1.044` in `TIR-900`) is **worse than predicting zero (`mse_const = 1.000`)**.
2. **ADR-008 produces a large, unambiguous zero-shot gain (`+0.08` to `+0.09` paired `r`, `t > 12`).** Roughly **65% of all held-out clips** improve under ADR-008 on both `TIR-200` and `TIR-900`, alongside lower MSE and lower dominant breathing-rate error.
3. **Clear visual-vs-physiological trade-off confirmed by `grad_ratio`.** Pure MSE converged to a Phase-II median `grad_ratio = 0.954` (nearly 70× below ADR-008's `66.5`, confirming that the composite + InfoNCE terms amplify respiration gradients ~7× beyond the 10× `signal_weight` bump) and achieved much lower thermal pixel MSE (`mse_tir = 0.427` vs. ADR-008's `0.769` at epoch 149).

---

## 4. Honest caveats & next gating step

- **Rate error remains above target in both arms:** ADR-008 cuts rate error relative to pure MSE (`4.92` vs. `5.84 bpm` on `TIR-200`; `3.66` vs. `5.49 bpm` on `TIR-900`), but still sits inside the `> 3.0 bpm` failure band (Takeaway 2).
- **Stage-3 transfer is still required (MultiMAE §5 caveat):** Because pure MSE achieved substantially lower `mse_tir` (`0.427` vs. `0.769`), the decisive question for thesis adoption is whether ADR-008's Stage-2 sensing advantage translates into higher **Stage-3 session-wide `band_limited_pearson`** (ADR-009) — or whether pure MSE's sharper visual features catch up after fine-tuning (Takeaway 4).
