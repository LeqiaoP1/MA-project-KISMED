# EXP-20261130-01 — Fold-0 `masked_span` arm with `λ_resp = 0.2` and `E_warm = 0` (arm `N1`)

**Folder:** `code/notes/eval/baselines/tir_resp/` (see [`README.md`](README.md) for the run of record).
**Status:** measured 2026-12-01. **Gate G3 FAILS on both branches — `N1` is worse than the ADR-017 anchor `M0` on
every sensing metric.** Fold-0 `test` was **not** scored (ADR-001: no `val` gate cleared), `D1`/`D2` were not run,
and no default changes: `masked_span` + `λ_resp = 5.0` + `E_warm = 20` (`M0`) stays the arm of record.
Protocol: [`code/notes/plan/experiments/exp_20261130_adr017_low_sigweight_flat_masked_span.md`](../../../plan/experiments/exp_20261130_adr017_low_sigweight_flat_masked_span.md).

## What was evaluated

| | |
| :--- | :--- |
| Arm `N1` | `configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` verbatim + `--signal_weight 0.2 --virtual_sensing_warmup_epochs 0` (`masked_span 63..125`, `α/β/γ = 1/2/1`, `λ_align = 0.5`, 150 epochs, `fixed_epoch`) |
| Anchor `M0` | same YAML with no overrides (`λ_resp = 5.0`, `E_warm = 20`), `checkpoint-0149.pth` sha256 `6c80aa4e4327…` |
| Checkpoint | `$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth` (epoch 149 = all 150) |
| Training | 13-link `acc_short` chain `57791001`–`57791013` (→ epoch 137) + 2-link top-up `57811303`–`57811304` (→ epoch 149); all links `TIMEOUT` with exit `0:0` (intended hand-off) except the two `COMPLETED` top-up links |
| Role | fold 0 **`val`**, 14 subjects, **1,194 clips** × 5 mask draws — the ADR-001 selection role. `test` (27 subjects / 1,742 clips) untouched |
| Probes | `scripts/hpc/submit_exp_20261130_val_probes.sbatch`: `57791169` (`M0`, COMPLETED 24:10), `57791170` (`C1`, COMPLETED 23:01), `57811305` + `57811306` (`N1`, COMPLETED 6:55 / 6:05) |
| Command shape | `runners/run_eval_recon.py --split corpus --subjects <14 val ids> --repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics`, with `--gap_min_tokens 63 --gap_max_tokens 125` pinned so all arms probe identical `masked_span` masks |
| Reports | `output/eval/exp_20261130_adr017_lowsigw_fold0/val/val_{M0,N1,C1}/*.json` + paired `val_N1/n1_vs_m0_*.json` |

`C1` (`scattered`, `λ_resp = 5.0`, `E_warm = 0`, `EXP-20261129-02`) was scored on `val` for context only: its
`masked_span` probe is **out of placement** for a `scattered` checkpoint, so its low Mode-2 numbers are a
train/probe mismatch and are **not** evidence about `E_warm`.

## Results — subject medians (14 subjects, 1,194 val clips, 5 draws)

| condition | metric | `M0` (`λ=5.0`, `E_warm=20`) | `N1` (`λ=0.2`, `E_warm=0`) |
| :--- | :--- | ---: | ---: |
| `respmax` 100/100 `masked_span` | `r_masked` | **0.8591** | 0.7037 |
| | `peak_err_bpm` | **3.20** | 5.92 |
| | `Var(ŷ)` | 0.6959 | 0.5747 |
| | `mse` (z²) | **0.2262** | 0.4516 |
| `mid` 125/75 `masked_span` | `r_masked` | **0.8210** | 0.6489 |
| | `peak_err_bpm` | **3.95** | 6.12 |
| | `Var(ŷ)` | 0.7013 | 0.5557 |
| | `mse` (z²) | **0.3166** | 0.5263 |
| Mode-1 `TIR-200` | `r_masked` | **0.3127** | 0.2001 |
| | `peak_err_bpm` | **4.58** | 6.07 |
| | `Var(ŷ)` | 0.5070 | 0.5506 |
| | `mse` (z²) | **1.0448** | 1.2278 |
| `TIR-900` remote sensing | `r_masked` | **0.4850** | 0.2497 |
| | `peak_err_bpm` | **3.66** | 4.58 |
| | `Var(ŷ)` | 0.5531 | 0.5791 |
| | `mse` (z²) | **0.8347** | 1.2029 |
| `TIR-900-rolled` control | `r_masked` | −0.0075 | −0.0330 |
| | `peak_err_bpm` | 5.04 | 5.49 |

## Paired, clip-aligned contrast `N1 − M0` (1,194 identical clips; per-subject median delta, 95 % bootstrap CI over 14 subjects, 2,000 resamples, seed 0)

| condition | metric | Δ | 95 % CI | `t` | clips N1 wins / loses |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Mode-1 `TIR-200` | `r_masked` | **−0.1415** | [−0.1697, −0.1014] | −16.02 | 362 / 832 |
| | `peak_err_bpm` | **+1.0872** (worse) | [+0.5150, +1.3733] | 7.95 | 716 / 466 |
| | `Var(ŷ)` | +0.0542 | [+0.0196, +0.0802] | 9.52 | 737 / 457 |
| | `mse` | +0.2274 (worse) | [+0.1838, +0.2904] | 19.45 | 875 / 319 |
| `TIR-900` | `r_masked` | **−0.2139** | [−0.2571, −0.1474] | −17.12 | 358 / 836 |
| | `peak_err_bpm` | **+1.8311** (worse) | [+0.0000, +1.8311] | 7.44 | 616 / 355 |
| | `Var(ŷ)` | −0.0246 | [−0.1082, +0.0107] | −4.07 | 540 / 654 |
| | `mse` | +0.3267 (worse) | [+0.2421, +0.4240] | 19.44 | 875 / 319 |
| `TIR-900-rolled` | `r_masked` | −0.0136 | [−0.0646, −0.0033] | −1.20 | 578 / 616 |
| `respmax` | `r_masked` | **−0.1295** | [−0.1411, −0.1153] | −31.25 | 129 / 1,065 |
| | `peak_err_bpm` | +1.5450 | [+1.4019, +1.9741] | 14.63 | 833 / 338 |
| | `Var(ŷ)` | −0.1013 | [−0.1191, −0.0793] | −24.19 | 287 / 907 |
| `mid` | `r_masked` | **−0.1433** | [−0.1587, −0.1257] | −30.53 | 146 / 1,048 |
| | `peak_err_bpm` | +1.4305 | [+1.2589, +1.8311] | 13.85 | 811 / 363 |

Content control: `TIR-900 − TIR-900-rolled` gap = `0.4850 − (−0.0075) = 0.4925` (`M0`) vs
`0.2497 − (−0.0330) = 0.2827` (`N1`) — the residual content dependence is still well above zero, but it is
**halved**, i.e. the readout moved toward a weaker, noisier signal rather than toward a prior artefact.

## Gate verdicts

| Gate | Requirement | Measured | Verdict |
| :--- | :--- | :--- | :--- |
| **G1** | banners / manifest / digest | `lambda_resp=0.2`, `E_warm=0`, `placement=masked_span gaps 63..125`, `N(M)={225:[2,3],200:[2,3],175:[2],150:[2]}`, `params 103,906,080`, no `OFF-ADR-008`; `masking.json` `objective.signal_weight 0.2`, `policy.virtual_sensing_warmup_epochs 0`; `digest dc80d46cf8e7…` | **PASS** |
| **G2** (visual & collapse) | `Var(ŷ) ≥ 0.45`; content gap `≥ +0.20`; `mse_tir ≤ 1.10 × M0` | `Var(ŷ) = 0.5506`; gap `+0.2827`; `mse_tir = 0.7771` at epoch 149 (`M0`'s own val `mse_tir` not recorded — comparable order to `A0`'s `0.769`) — the visual term **did not** improve | **PASS** (weakly) |
| **G2b** (intended balance) | `λ_resp·L_resp/mse_tir ∈ [0.30, 1.00]`, target ≈ 0.48 | `resp_mse 0.8735`, `resp_pearson 0.5663`, `resp_spectral 0.5843` ⇒ `L_resp = 2.5904`; `λ·L_resp = 0.5181`; **ratio 0.667**; respiration share of `val_loss 1.3044` = **39.7 %** (vs ≈ 92 % at `M0`, `joint_loss 10.16`) | **PASS** |
| **G3** (decision) | rate win `Δpeak_err_bpm ≤ −1.0` **or** correlation win `Δ r_masked ≥ +0.03` (CI > 0) | `Δ r_masked = −0.1415` (`TIR-200`) / `−0.2139` (`TIR-900`); `Δ peak_err_bpm = +1.09` / `+1.83` (both **worse**) | **FAIL — both branches, opposite sign** |
| **G3′** (not starved) | `respmax r_masked ≥ +0.60` and paired `model − np.interp` CI > 0 | `0.7037` (subject median) and `+0.1543 [+0.0948, +0.2851]` — passes, but the margin over the interpolator fell from `M0`'s `+0.3118 [+0.2357, +0.4427]` | **PASS** (margin halved) |
| G4 / G5 | one-shot `test`, Stage-3 adoption | **not run** — G3 failed, and ADR-001 forbids scoring `test` on a losing arm | not evaluated |

## Honest reading

- **The rebalance worked exactly as designed; the design's premise did not.** G2b landed at `0.667`
  (respiration 39.7 % of the objective instead of ~92 %), i.e. `λ_resp = 0.2` did what §1.1 of the plan
  predicted it would do to the *loss magnitudes*. Cross-modal sensing nevertheless collapsed:
  `r_masked` fell by `0.13–0.21` on every condition with tight CIs, and breathing-rate error grew by
  `1.09–1.83 bpm` instead of shrinking.
- **What this falsifies.** The plan's premise 1 predicted that a `12 : 1` respiration-dominated objective was
  over-constraining waveform shape, so rebalancing toward parity would improve `peak_err_bpm` and return
  `mse_tir` toward the pure-MSE `0.4274`. Measured: `peak_err_bpm` got worse, and `mse_tir` stayed at `0.7771`
  (`≈ A0`'s `0.769`). **Neither benefit appeared.** The visual-reconstruction tax is therefore not caused by
  `λ_resp` at these magnitudes, and the large respiration weight is doing useful work rather than over-constraining.
- **What remains ambiguous.** `N1` changed two factors (`λ_resp`, `E_warm`), so this arm alone cannot say which
  produced the loss. The per-step *difficulty* argument favours `λ_resp`: `E_warm` only shifts the Mode-1/Mode-2
  mix, whereas both regimes degraded (`respmax 0.859→0.704`, `mid 0.821→0.649`, Mode-1 `0.313→0.200`), which is
  the signature of a weaker gradient rather than of a different step mix. `D1` (`λ_resp = 0.2`, `E_warm = 20`)
  would settle it; per the plan's stop rule it is **not** run, because the compound arm already shows that this
  direction loses.
- **Practical consequence.** The ADR-008 `λ_resp = 5.0` default is **not** a magnitude artefact of the
  `scattered` placement — it is also required under `masked_span`, where the respiration task is harder and
  intra-modal shortcuts are unavailable. "RESP loss ≫ TIR loss" is, on this evidence, the *intended* operating
  point rather than an imbalance to be corrected.

## Phase B — `D1` attribution (`λ_resp = 5.0`, `E_warm = 0`; only `E_warm` differs from `M0`)

Submitted on operator instruction as the tie-breaker for `N1`'s two-factor confound. `D1` = the shipped
`adr017.yaml` with the single override `--virtual_sensing_warmup_epochs 0`. Verified identical objective in the
banner (`lambda_resp=5`) and in the final validation decomposition: epoch 149 `mse_tir 0.8198`, `resp_mse 0.6837`,
`resp_pearson 0.4226`, `resp_spectral 0.4756` (`loss_align 0.0075`) ⇒ `L_resp = 2.0045`, `λ_resp·L_resp = 10.02`,
**ratio 12.2** (the `M0` regime, not the `N1` `0.667`); `val_loss 10.8456` reproduces as
`0.8198 + 10.02 + 0.5×0.0075 = 10.844`. Chain `57831613`–`57831624` (link 12 `COMPLETED` at epoch 149; links
13–15 then exited `1` with the benign "already at epoch 149"), probes `57831628`/`57831629`.

| condition | metric | `M0` | `D1` | Δ (paired, subj-median) | 95 % CI | `t` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Mode-1 `TIR-200` | `r_masked` | 0.3127 | **0.3738** | **+0.0162** | [+0.004, +0.038] | 3.30 |
| | `peak_err_bpm` | 4.58 | 4.46 | −0.057 | [−0.343, +0.114] | 1.30 |
| | `Var(ŷ)` | 0.5070 | **0.6164** | +0.0980 | [+0.078, +0.103] | 29.97 |
| `TIR-900` | `r_masked` | 0.4850 | **0.5176** | **+0.0252** | [+0.005, +0.049] | 3.52 |
| | `peak_err_bpm` | 3.66 | 3.66 | 0.000 | [0.000, 0.000] | 1.24 |
| | `Var(ŷ)` | 0.5531 | **0.7605** | +0.1739 | [+0.159, +0.194] | 25.05 |
| `TIR-900-rolled` | `r_masked` | −0.0075 | +0.0065 | +0.0170 | [−0.032, +0.035] | 0.48 |
| | `Var(ŷ)` | 0.5125 | 0.7571 | +0.1633 | [+0.147, +0.240] | 27.26 |
| `respmax` 100/100 | `r_masked` | **0.8591** | 0.8250 | −0.0351 | [−0.064, −0.026] | −14.75 |
| | `peak_err_bpm` | **3.20** | 4.12 | +0.6294 | [+0.257, +0.858] | 7.88 |
| `mid` 125/75 | `r_masked` | **0.8210** | 0.7716 | −0.0408 | [−0.052, −0.024] | −11.37 |
| | `peak_err_bpm` | **3.95** | 4.26 | +0.5436 | [+0.286, +0.744] | 5.90 |

G3′ for `D1`: `respmax` `r_masked = 0.8250`, paired `model − np.interp = +0.2630 [+0.1835, +0.3990]` (PASS;
`M0 = +0.3118`, `N1 = +0.1543`).

**Attribution verdict — the schedule is exonerated; the weight is responsible.** Holding `λ_resp = 5.0`, removing
the warm-up moves Mode-1 `r_masked` by **+0.016** and `TIR-900` by **+0.025** (both CIs `> 0`) and costs the
`masked_span` pretext **−0.035 / −0.041** with `+0.54…+0.63 bpm` worse rate error. Those effects are an order of
magnitude smaller than `N1`'s collapse (`−0.1415` / `−0.2139`), so **`λ_resp = 0.2` — not `E_warm = 0` — is the
cause of `N1`'s failure**. Corollary: "warm-up is unnecessary" is only *half* right — the curriculum buys nothing
in the deployment regime (its `+0.016…+0.025` is below the pre-registered `+0.03` promotion bar) but it does buy
Mode-2 inpainting quality, so `E_warm = 20` remains cheap insurance and is retained.

*Reading caveat*: `D1`'s `Var(ŷ)` gains (+0.098 Mode-1, +0.174 `TIR-900`) appear **equally** in the content-destroyed
rolled control (+0.163), so they are amplitude de-shrinkage (less regression toward zero), not better sensing. The
`r_masked` gain is the content-linked part, and the control's `r` did not move (`+0.017`, CI spans 0).

**The validation pretext and the deployment probe move in opposite directions.** Epoch-149 `val` decompositions
(`[val] objective` lines, `M0` recovered from its chain log `logs/adr001_pretrain_*`):

| arm | `val_loss` | `mse_tir` | `resp_mse` | `resp_pearson` | `resp_spectral` | `L_resp` | Mode-1 `r_masked` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M0` (`E_warm = 20`) | 10.1550 | ≈0.822 (derived) | 0.6226 | 0.3963 | 0.4505 | **1.8657** | 0.3127 |
| `D1` (`E_warm = 0`) | 10.8456 | 0.8198 | 0.6837 | 0.4226 | 0.4756 | **2.0045** | **0.3738** |
| `N1` (`λ=0.2`, `E=0`) | 1.3044 | 0.7771 | 0.8735 | 0.5663 | 0.5843 | 2.5904 | 0.2001 |

`D1` has the **worse** respiration pretext (all three terms worse than `M0`) yet the **better** deployment readout.
That is the expected consequence of the curriculum: `E_warm = 0` shifts the step mix from 44.60 %/55.40 %
(Mode 1/Mode 2) to 49.67 %/50.33 %, so fewer inpainting steps (worse `L_resp`, which is Mode-2-dominated) and more
sensor-free steps (better `K_resp = 0` readout). It also confirms empirically that `val_loss` must never be used to
rank these arms (plan §3), and that `mse_tir` is insensitive to both knobs (`≈0.82` for `M0`/`D1`) — the
"respiration dominates 12 : 1 and starves the visual term" premise was wrong in both directions.

**No promotion**: `D1` fails G3's pre-registered bars (`Δ r_masked ≥ +0.03` or `Δ peak_err_bpm ≤ −1.0`), so `test`
is still not scored and `M0` remains the arm of record.

## Phase C — Fold-0 `test` diagnostics for `M0` / `N1` / `D1` (recorded protocol deviation)

> **Deviation from ADR-001, recorded before the numbers were read.** The protocol reserves the `test` role for a
> **single** read of the `val`-selected winner. No arm won (`N1` rejected, `D1` below the promotion bar), so scoring
> `test` for all three is *not* a selection step — but it does mean the `test` role is no longer pristine: it has now
> been read for three arms (and `M0` twice, since its 2026-11-28 `test` reports already exist in
> `output/eval/exp_20261127_adr017_fold0/`). Consequences, accepted deliberately by the operator on 2026-12-01:
> - these numbers are **diagnostics**, not a selection criterion, and must be reported as such;
> - any future "best arm" claim can no longer be described as a single-shot `test` confirmation for this fold;
> - the archived `M0` `test` reports give an independent reproducibility check on the new `M0` run (same
>   `--batch_size 16 --seed 0` ⇒ the two must agree to Monte-Carlo noise).
>
> Wrapper: `ROLE=test` in [`scripts/hpc/submit_exp_20261130_val_probes.sbatch`](../../../scripts/hpc/submit_exp_20261130_val_probes.sbatch)
> (`--split test`, no `--subjects` filter, `--gap_min/max_tokens 63/125` pinned). Jobs `57861752`–`57861757`
> (part 1 = `respmax`/`mid`/`mode1`, part 2 = remote-sensing pair, one pair per arm). Reports:
> `output/eval/exp_20261130_adr017_lowsigw_fold0/test/test_<ARM>/`.

### Phase C results — fold-0 `test`, 27 subjects / 1,742 clips (diagnostic)

Subject medians (clip → per-subject median → median over 27 subjects):

| condition | metric | `M0` | `N1` | `D1` |
| :--- | :--- | ---: | ---: | ---: |
| Mode-1 `TIR-200` | `r_masked` | **0.3299** | 0.1658 | 0.3489 |
| | `peak_err_bpm` | 4.81 | 5.61 | 4.81 |
| | `Var(ŷ)` | 0.4861 | 0.5435 | 0.5905 |
| `TIR-900` | `r_masked` | 0.4601 | 0.1836 | 0.4632 |
| | `peak_err_bpm` | 3.66 | 5.49 | 3.66 |
| | `Var(ŷ)` | 0.5217 | 0.5437 | 0.7675 |
| `TIR-900-rolled` | `r_masked` | 0.1044 | 0.0354 | 0.0680 |
| `respmax` 100/100 | `r_masked` | **0.8595** | 0.6929 | 0.8110 |
| | `peak_err_bpm` | **3.43** | 5.44 | 4.23 |
| `mid` 125/75 | `r_masked` | **0.8063** | 0.6301 | 0.7446 |
| | `peak_err_bpm` | **3.78** | 6.41 | 4.81 |

Paired deltas vs `M0` (per-clip → per-subject median, 95 % CI over 27 subjects):

| arm | condition / metric | Δ | 95 % CI | `t` | verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| `N1` | Mode-1 `r_masked` | **−0.1413** | [−0.157, −0.094] | −19.44 | worse (confirmed) |
| | `TIR-900` `r_masked` | **−0.1985** | [−0.244, −0.154] | −21.71 | worse |
| | `respmax` `r_masked` | **−0.1269** | [−0.137, −0.104] | −37.30 | worse |
| | `mid` `r_masked` | **−0.1374** | [−0.155, −0.125] | −35.39 | worse |
| | Mode-1 `peak_err_bpm` | +0.5722 | [+0.458, +0.801] | 7.26 | worse |
| `D1` | Mode-1 `r_masked` | +0.0206 | **[−0.010, +0.041]** | 2.62 | **not significant** |
| | `TIR-900` `r_masked` | +0.0201 | **[−0.005, +0.044]** | 2.19 | **not significant** |
| | Mode-1 `peak_err_bpm` | 0.0000 | [−0.229, +0.172] | −0.04 | no change |
| | Mode-1 `Var(ŷ)` | +0.0995 | [+0.092, +0.119] | 34.94 | amplitude (see rolled) |
| | `TIR-900` `Var(ŷ)` | +0.2239 | [+0.192, +0.269] | 35.59 | amplitude (see rolled) |
| | `TIR-900-rolled` `Var(ŷ)` | +0.1943 | [+0.167, +0.230] | 33.63 | **control moves too ⇒ not sensing** |
| | `respmax` `r_masked` | **−0.0378** | [−0.044, −0.020] | −18.28 | worse |
| | `mid` `r_masked` | **−0.0320** | [−0.052, −0.026] | −15.03 | worse |
| | `respmax` `peak_err_bpm` | +0.4578 | [+0.229, +0.687] | 6.57 | worse |

**Reproducibility check**: the new `M0` test run reproduces the archived 2026-11-28 report **exactly** — `r_masked` / `peak_err_bpm` / `mse` agree to `0.0000` on all four conditions compared, over the same 1,742-clip inventory.

**Reading the test role (27 subjects, ~2× the val power).**

- **`N1` is confirmed rejected, not a val artefact.** Every degradation reproduces at nearly the same magnitude as on `val`
  (`Δ r_masked −0.141` test vs `−0.1415` val on Mode-1; `−0.199` vs `−0.214` on `TIR-900`), each with `|t| ≈ 19–37`.
- **`D1`'s only positive signal does not survive.** The Mode-1 `+0.0162 [+0.004, +0.038]` seen on 14 `val` subjects is
  `+0.0206 [−0.010, +0.041]` on 27 test subjects — the point estimate is similar but the subject-level CI now spans zero,
  and `peak_err_bpm` is identical to `M0` (`Δ = 0.0000`). Its `Var(ŷ)` gains are matched by the content-destroyed rolled
  control (`+0.194`), so they are amplitude de-shrinkage, not sensing.
- **What `D1` *does* cost is real and precise**: `respmax −0.0378 [−0.044, −0.020]`, `mid −0.0320 [−0.052, −0.026]`, with
  `+0.46 / +0.40 bpm` worse rate error. So dropping the warm-up buys nothing measurable in the deployment regime and
  degrades the `masked_span` pretext.
- **Decision unchanged and now better supported**: retain `E_warm = 20` and `λ_resp = 5.0` (`M0`). The earlier val-only
  "`D1` slightly better on Mode-1" reading is downgraded to *no detectable difference* on test.

## Reproducibility

- Chain `57791001`–`57791013`, top-up `57811303`–`57811304`; probes `57791169`, `57791170`, `57811305`, `57811306`,
  smoke `57791167`; logs `code/logs/{adr001_pretrain_5781130*,e1130_val_*}.{out,err}`.
- `masking.json`: `objective.signal_weight 0.2`, `policy.{physio_placement masked_span, physio_gap_min/max_tokens 63/125, virtual_sensing_warmup_epochs 0}`, `run.role_digest dc80d46cf8e7…`.
- Objective decomposition comes from the `[val]   objective  …` stdout lines (the block is **not** persisted in
  `metrics.jsonl`, which carries only `components`); verified self-consistent: `0.7771 + 0.5181 + 0.5×0.0182 = 1.3043`
  vs recorded `val_loss 1.3044`.
- Determinism: `--seed 0` fixes the clip subset and the per-repeat mask placement; `--gap_min/max_tokens 63/125`
  were passed explicitly so all arms probed identical masks.
- The `val` role is expressed as `--split corpus --subjects <14 ids>` because `run_eval_recon.py --split` has no
  `'val'` choice; `--subjects` refuses ids outside the evaluated role.

**Not covered here (deliberately):** fold-0 `test`, folds 1–4, Stage-3 fine-tuning, `band_limited_pearson`,
`D1`/`D2` decomposition arms.
