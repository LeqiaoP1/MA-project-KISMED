# EXP-20261130-01: Fold-0 ADR-017 `masked_span` Arm with Low Physiological Weight (`signal_weight = 0.2`) and Flat Mode-1 Schedule (`E_warm = 0`)

- **Experiment ID**: `EXP-20261130-01`
- **Author**: LeqiaoP1
- **Status**: **Phase A complete 2026-12-01 — Gate G3 FAILS, arm `N1` rejected, `M0` retained.** Training finished all 150 epochs (chain `57791001`–`57791013` → epoch 137, top-up `57811303`–`57811304` → `checkpoint-0149.pth`); the Fold-0 **`val`** decision (jobs `57791169`/`57791170`/`57811305`/`57811306`) shows `λ_resp = 0.2` + `E_warm = 0` **degrades every sensing metric** — `r_masked −0.14 (TIR-200) / −0.21 (TIR-900)`, `peak_err_bpm +1.09 / +1.83 bpm` (worse), Mode-2 `respmax 0.8591 → 0.7037` — while G2b's balance target *was* met (`0.667`). Outcome record: [`adr017_low_sigweight_ewarm0_fold0.md`](../../eval/baselines/tir_resp/adr017_low_sigweight_ewarm0_fold0.md).
- **Phase C (operator-requested `test` diagnostics, 2026-12-01) — conclusions unchanged, one val-only hint withdrawn.** All three arms were scored on the Fold-0 **`test`** role (27 subjects / 1,742 clips; jobs `57861752`–`57861757`), a **recorded ADR-001 deviation** (the `test` role is no longer pristine; `M0` has now been read twice). Results: `N1` reproduces its `val` collapse almost exactly (`Δ r_masked −0.1413` Mode-1, `−0.1985` `TIR-900`, `t = −19…−37`); `D1`'s `val`-only Mode-1 gain does **not** survive (`+0.0206 [−0.010, +0.041]`, CI spans 0; `Δ peak_err_bpm = 0.0000`), while its Mode-2 cost does (`respmax −0.0378`, `mid −0.0320`, `+0.46/+0.40 bpm`), and its `Var(ŷ)` gains are matched by the rolled control (`+0.194`) ⇒ amplitude, not sensing. The new `M0` test run reproduces the archived 2026-11-28 report **exactly** (`0.0000` on all compared metrics, same 1,742 clips). **Retain `M0` (`λ_resp = 5.0`, `E_warm = 20`).** Chain `57831613`–`57831624` (link 12 `COMPLETED` at epoch 149; links 13–15 exited `1` with the benign "already at epoch 149"), probes `57831628`/`57831629`. With `λ_resp = 5.0` held fixed, `E_warm = 0` gives Mode-1 `Δ r_masked +0.0162 [+0.004, +0.038]` / `TIR-900 +0.0252 [+0.005, +0.049]` (small content-linked gains, both below the `+0.03` promotion bar) and costs the `masked_span` pretext `−0.035 / −0.041` with `+0.54…+0.63 bpm` worse rate error; its `Var(ŷ)` gains also appear in the rolled control, so they are amplitude, not sensing. **`D2` is therefore unnecessary** — the 2×2 is answered without it: `λ_resp = 0.2` causes `N1`'s collapse, and `E_warm = 20` is retained as cheap insurance for Mode-2 quality. `M0` stays the arm of record; `test` still not scored. Recorded in [`adr017_low_sigweight_ewarm0_fold0.md`](../../eval/baselines/tir_resp/adr017_low_sigweight_ewarm0_fold0.md).
- **Associated ADR**: [`code/notes/design/ADR-017-masked-span-physio-placement.md`](../../design/ADR-017-masked-span-physio-placement.md) (placement unchanged: `masked_span`, `63..125` tokens = `2.016..4.000 s`), [`ADR-008`](../../design/ADR-008-composite-objective-and-cross-modal-alignment.md) (composite objective & `λ_align` unchanged; this arm rescales `λ_resp` only), [`ADR-007`](../../design/ADR-007-two-stream-anatomy-aware-constant-budget-masking.md) §2.7 (curriculum `E_warm` set to `0`, i.e. the neutral "curriculum disabled" value the code documents), and [`ADR-001`](../../design/ADR-001-subject-disjoint-split-and-selection.md) (validation-only selection)
- **Target Thesis Section**: Chapter 4 (Experiments — compound sensitivity of the `masked_span` Stage-2 arm to a 25× lighter physiological objective and a flat Mode-1 exposure schedule)

> **Protocol Audit Summary**
> - **Files and configs inspected**: `code/notes/GLOSSARY.md`; `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` (base, read in full); `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml` (documented deltas only); `code/core/multimae.py` (`self.loss_weights` at L507–L515, `composite_active` / `objective_active` at L594–L602, `_validate_objective` rules 1–5 at L618–L710, `[objective]` + `[objective] OFF-ADR-008` banner at L1595–L1620); `code/runners/run_pretrain.py` (`--signal_weight` L492–L497, `--virtual_sensing_warmup_epochs` L333–L338, `E_warm <= epochs` guard L1102–L1108, `[mask]` banner L1116–L1128, `write_masking_manifest` / `_stable()` resume guard L718–L935); `code/runners/run_eval_recon.py` (`--split` choices L85, `--subjects` L193, `--resp_probe masked_span` + recorded-gap replay L397–L430); `code/scripts/hpc/{submit_pretrain_chain.sh,submit_adr017_probes.sbatch}`; `code/notes/eval/baselines/tir_resp/{README.md,adr017_floor_probe_fold0_val.md,adr017_pretext_fold0.md,mode1_pretext_fold0.md}`; `code/notes/plan/experiments/{exp_20261127_adr017_tir_resp_masked_span.md,exp_20261129_adr008_weight_sweep.md,exp_20261129_adr007_curriculum_ablation.md,exp_20261129_adr008_infonce_ablation.md}`; existing probe report directories `output/eval/exp_20261127_adr017_fold0/` and `output/eval/exp_20261129_curric_c1_fold0/`.
> - **Active stage and runner**: Stage 2 pre-training via `code/runners/run_pretrain.py` using `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` **verbatim** plus exactly **two** CLI overrides — `--signal_weight 0.2` and `--virtual_sensing_warmup_epochs 0`. **Zero new YAML files and zero code changes are required.**
> - **Verified neutrality of the overrides**: `--virtual_sensing_warmup_epochs 0` is the argparse-documented "DISABLES the curriculum" value (`p(e)` stays the constant `p_virtual_sensing = 0.50` for all 150 epochs) and passes the `E_warm <= epochs` admissibility guard (`run_pretrain.py` L1102–L1108). `--signal_weight 0.2` is accepted without any validation bound (`multimae.py` L507–L515 stores it unclamped) and **does not** fire `[objective] OFF-ADR-008`, because that banner tests only `alpha == 0 ∨ beta == 0 ∨ gamma == 0 ∨ align_weight == 0` (`multimae.py` L1611–L1620) — all four stay `1.0 / 2.0 / 1.0 / 0.5`. Model size therefore stays `103,906,080` parameters (`λ_align = 0.5` keeps both InfoNCE projection MLPs).
> - **Falsifiable hypothesis (three measured premises, one prediction each)**: the three overrides are not exploratory — each is derived from an earlier result in this repository (§1 "Empirical basis"):
>   1. **RESP loss magnitude ≫ TIR loss magnitude** — `P0`'s recorded total reproduces exactly as `mse_tir + 0.5·mse_resp = 0.4274 + 0.0533 = 0.4807`, and the two registries that report `mse_resp` (`P0 = 0.1066`, `I0 = 0.1940`) show a *small* respiration MSE because `scattered` gaps are interpolatable. Under `masked_span` that changes: `M0` records epoch-149 validation `joint_loss = 10.16` with a visual term of order `0.77` (`A0 = 0.769`, `I0 = 0.7865`), so `λ_resp·L_resp ≈ 9.3` of `10.16` (≈ 92 %) and `L_resp ≈ 1.86` — because the composite is `1.0·mse_resp + 2.0·(1−r) + 1.0·L_spectral` and the Pearson penalty alone is ≈ `2 × 0.86` at `M0`. **`signal_weight` was calibrated against an `mse_resp` an order of magnitude smaller than the composite `L_resp` that `masked_span` produces**, so `λ_resp = 0.2` targets resp:visual ≈ `0.37 : 0.77 ≈ 0.48` instead of the anchor's ≈ `12 : 1`.
>   2. **`masked_span` removes the interpolation shortcut** — the fold-0 `val` floor probe measured `np.interp` at `mse 1.09–1.24` vs. `mse_const ≈ 0.98` (`r = +0.38..+0.48`) for every `K_resp` (interpolator **worse than predicting zero**), against `0.0021–0.1161` under `scattered` ([`adr017_floor_probe_fold0_val.md`](../../eval/baselines/tir_resp/adr017_floor_probe_fold0_val.md)). The trained `M0` then beats `np.interp` by `+0.3571` on identical masks, and rolling the TIR content collapses it `+0.4601 → +0.1044`. So Mode 2 can only be solved cross-modally, and the physiological gradient is its only teacher.
>   3. **No warm-up phase is needed** — `E_warm = 20` is a `scattered`-era rule: it protects an early phase in which Mode 2 was *trivially* solvable by interpolation, and `masked_span` has no such easy phase (premise 2). Its only remaining effect is to spend `5.07` pp of the run outside the deployment regime (`44.60 % → 49.67 %` Mode-1 share).
> - **Prediction and falsifier**: if premise 1 is right, `λ_resp = 0.2` should hold or improve the deployment readout while returning visual reconstruction toward the pure-MSE end (`mse_tir ∈ [0.4274, 0.769]`), because the cross-modal term stays the only teacher but no longer dominates the objective ~12:1. The falsifier is the opposite signature: a collapse of the matched Mode-2 `respmax` readout (`M0 = +0.8595`) with a simultaneous `mse_tir` gain, i.e. the teacher has been starved rather than rebalanced.
> - **Declared confound (read before interpreting any result)**: this is a **compound** arm. Relative to the matched `masked_span` anchor `M0` it changes **two** factors (`λ_resp: 5.0 → 0.2` **and** `E_warm: 20 → 0`); relative to `C1` (`scattered`, `λ_resp = 5.0`, `E_warm = 0`) it changes **two** factors (placement **and** `λ_resp`). **No single-factor attribution is possible from `N1` alone.** §2 therefore registers two optional decomposition arms (`D1`, `D2`) that close the `masked_span × λ_resp × E_warm` factorial at `+2` runs (~43.4 GPU-h) — if, and only if, `N1` clears the `val` gates.
> - **Exact parameter delta**: two keys only (below). Everything else byte-identical to `stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`.
> - **Baseline and metric contract**: primary comparator `M0` = the completed ADR-017 fold-0 `masked_span` arm (`checkpoint-0149.pth`, sha256 `6c80aa4e4327…`, `partition.json` `digest = dc80d46c…`, 27 held-out test subjects / 213 sessions / 1,742 clips, 5 repeats, `--batch_size 16`, `--seed 0`) with verified numbers in [`adr017_pretext_fold0.md`](../../eval/baselines/tir_resp/adr017_pretext_fold0.md). Metrics: subject-median `r_masked`, `Var(ŷ)`, `mse`, spectral `peak_err_bpm` on `TIR-200` / `TIR-900` / `TIR-900-rolled`, plus the matched `masked_span` Mode-2 probe with its `np.interp` / constant-zero floor.
> - **Decision and rollback rule**: rank `N1` against `M0` **on Fold-0 `val` only** (14 subjects / 1,194 clips, ADR-001), promote on a rate win (`≥ 1.0 bpm` lower `peak_err_bpm`) or a correlation win (paired `Δ r_masked ≥ +0.03`, 95% CI `> 0`) subject to non-inferiority on `r_masked`, `Var(ŷ)` and `mse_tir`; score `test` **once** on the promoted arm only. Retain `M0` (`5.0` / `E_warm = 20`) if no gate clears. **Rollback requires no file edit** — every change is a CLI flag, so restoring the shipped `adr017.yaml` verbatim restores `M0`.
> - **Local smoke and HPC commands**: §7 (`pytest` + a one-epoch `--max_entries 16 --batch_size 4` smoke) and §8 (`submit_pretrain_chain.sh` with `CFG2=…adr017.yaml` + the two trailing flags; probes via `submit_adr017_probes.sbatch` on `test`, and an inline `sbatch` heredoc for the `val` role).

---

## 1. Scientific Hypothesis and Baseline

- **Core Hypothesis**: The ADR-017 arm established that forcing `masked_span` respiration gaps makes the Mode-2 pretext genuinely cross-modal, and on Fold 0 it **matched** the ADR-008 `scattered` arm on deployment sensing (Mode-1 `TIR-200` `r_masked = +0.3299` vs. `+0.3256`, paired `Δ = −0.0283 [−0.0501, −0.0113]`; `TIR-900` paired `Δ = +0.0078 [−0.0219, +0.0511]`, a tie) while remaining far above the no-video interpolator on the matched `masked_span` probe (`+0.8595` vs. `+0.4408` per-clip `r`). What it inherited unchanged, however, is an objective and a schedule that were **tuned on the `scattered` placement**, where the respiration task is a different problem. Three premises drive the delta; each is measured, not assumed (§1.1):

### 1.1 Empirical basis of the three overrides

1. **The respiration term is much larger than the visual term, and `masked_span` made it larger still.** `λ_resp` (`signal_weight`) is a *relative-magnitude* knob: it was set to `5.0` when the respiration loss was small. The registry shows what "small" meant under `scattered`: `P0` (pure MSE) reached `mse_resp = 0.1066` and `I0` reached `0.1940`, and `P0`'s recorded total reproduces the identity exactly — `loss = mse_tir + λ_resp·mse_resp = 0.4274 + 0.5 × 0.1066 = 0.4807`. Under `masked_span` the objective is no longer that small, for two compounding reasons: (i) it is a *sum of three* O(1) terms — `L_resp = 1.0·mse_resp + 2.0·(1−r) + 1.0·L_spectral` — each individually bounded below by the flat-prediction cost `1.0` on the Pearson and spectral terms (ADR-008 §2.2), so `mse_resp = 0.11` can never again be the whole story; (ii) `masked_span` specifically inflates the MSE term, because the masked gaps are not interpolatable (ADR-017 §4 states this expectation, and the floor probe prices the interpolation shortcut at `mse 1.09–1.24` — *worse than a constant*). `M0`'s recorded epoch-149 validation `joint_loss = 10.16` (minimum `9.60` at epoch 75) shows the resulting split: with a visual term of order `0.77` (`A0 = 0.769`, `I0 = 0.7865` — same visual stream, same mask-count sequence) and `L_align` negligible (`A0` train `0.015`), `λ_resp·L_resp ≈ 9.3`, i.e. **respiration carries ≈ 92 % of the objective at ≈ `12 : 1` against the visual term**, and `L_resp ≈ 1.86` as an all-step average (on Mode-2-only steps it is higher, since Mode-1 steps contribute zero resp terms). That `≈ 1.86` decomposes consistently with the recorded correlation: `1 − resp_pearson = 0.858`, i.e. a penalty of `0.142`, contributes only ≈ `2 × 0.142 ≈ 0.28`, and the spectral term is ≈ `0.2` (`A0 = 0.213`); **the MSE term therefore dominates `L_resp` at ≈ `1.4`** — exactly the term that `masked_span` makes un-interpolatable. `λ_resp = 0.2` puts the respiration term at ≈ `0.37`, i.e. **resp:visual ≈ `0.48 : 1`, near parity**. The value is derived, not guessed: to move `12 : 1` to ≈ `0.5 : 1` you need `λ* = 5.0 × 0.5 / 12 ≈ 0.21`, which is why the arm is `0.2` and not a round `0.5`.
   *Derivation caveat*: `M0`'s per-epoch decomposition is **not** in its eval record, and it is also **not** in `metrics.jsonl` — that file persists only `components` (`mse_tir`, `mse_resp`) and `criterion_value` (`= val_loss`); the ADR-008 `objective` block (`resp_mse`, `resp_pearson`, `resp_spectral`, `loss_align`, `align_active`) is emitted by `multimae.py` L1319–L1325 and only reaches **stdout** (`[val]   objective  resp_mse=… resp_pearson=… resp_spectral=…`) and **W&B** (`val/resp_mse`, …). Recompute the ratio from those two sources before quoting it. The `10.16` total and the `0.858` correlation are recorded ([`adr017_pretext_fold0.md`](../../eval/baselines/tir_resp/adr017_pretext_fold0.md)); the split between MSE / Pearson / spectral is an inference until the log or W&B run is read.
2. **`masked_span` is what makes a lighter respiration weight admissible at all.** Under `scattered`, a no-video `np.interp` reaches `r = +0.999` at `K_resp = 100` (`mse 0.0021`, three orders below `mse_const`), so the extra `λ_resp` mostly bought a task the decoder could already solve intra-modally. Under `masked_span` the same interpolator is **worse than the constant predictor** at every `K_resp` (`mse 1.09–1.24` vs. `0.98`; `r = +0.38..+0.48`), the trained `M0` beats it by `+0.3571 [+0.3010, +0.4223]` on identical masks, and the rolled-TIR control collapses `+0.4601 → +0.1044`. Keeping the placement and lowering the weight therefore tests the objective on the task where the gradient has no cheap alternative — it cannot be "shortcut-free" *and* "unlearned" at the same time.
3. **The two-phase warm-up has no function left under `masked_span`.** `E_warm = 20` (`p: 0.10 → 0.50`) exists to protect the early epochs while Mode-2 anchoring is still informative; that argument assumes an *easy* early Mode 2, which is exactly what `scattered` provided and what `masked_span` removed. Nothing about non-interpolatable gaps argues for a lighter Mode-1 start: Mode 1 (`K_resp = 0`) never touches the respiration placement at all, and the pooler consumes no placement RNG draw (ADR-017 R4/I4), so the two regimes are decoupled by construction. Removing the phase start also stops spending `5.07` pp of the run outside the deployment regime (`44.60 % → 49.67 %` realized Mode-1 share, replayed in `EXP-20261129-02`). `--virtual_sensing_warmup_epochs 0` is the code's documented *neutral* value for this ("DISABLES the curriculum"), so the change is a simplification rather than a new mechanism — and it is the same override already exercised on `scattered` as arm `C1` of [`EXP-20261129-02`](exp_20261129_adr007_curriculum_ablation.md) (Stage-2 complete; probe JSONs at `output/eval/exp_20261129_curric_c1_fold0/`, **no verified eval record yet** — read those JSONs rather than quoting a direction).

**Consequence for reading the result**: premise 1 predicts that `peak_err_bpm` (stuck at `3.43–4.81 bpm` on `M0`, above ADR-008's `< 3.0 bpm` band) is the quantity most likely to move, because at ≈ `12 : 1` the three waveform terms collectively outvote visual reconstruction and can over-constrain the waveform's shape at the expense of its phase; premise 1 also predicts `mse_tir` recovers toward `0.4274`. The falsifier is a Mode-2 readout collapse with a simultaneous `mse_tir` gain — a starved teacher, not a rebalanced objective.
- **Comparison Baselines (all previously trained; `0` extra GPU-hours to *cite*, `~0.2` GPU-h to *score on `val`*, §5)**:
  - **Primary `M0` — ADR-017 `masked_span` anchor** (`physio_placement: masked_span`, `gaps 63..125`, `λ_resp = 5.0`, `α/β/γ = 1/2/1`, `λ_align = 0.5`, `E_warm = 20`) — [`adr017_pretext_fold0.md`](../../eval/baselines/tir_resp/adr017_pretext_fold0.md), Fold-0 **`test`** role (27 subjects / 1,742 clips, subject median with 95 % bootstrap CI over 27 subjects):
    - `respmax` 100/100 `masked_span`: `r_masked = +0.8595 [+0.8408, +0.8805]`, `mse = 0.2289`, `Var(ŷ) = 0.6919`, `peak_err_bpm = 3.43 [3.20, 3.78]`; no-video `np.interp` on the same masks `r = +0.4408`, `mse = 1.1987` (vs. `mse_const 0.9927`).
    - `mid` 125/75 `masked_span`: `r_masked = +0.8063 [+0.7648, +0.8540]`, `mse = 0.3115`, `Var(ŷ) = 0.6807`, `peak_err_bpm = 3.78`; `np.interp` `r = +0.3446`, `mse = 1.3280`.
    - Mode-1 `TIR-200` (`200/0`): `r_masked = +0.3299 [+0.1964, +0.3850]`, `mse = 1.0082`, `Var(ŷ) = 0.4861`, `peak_err_bpm = 4.81 [3.66, 5.72]`.
    - Remote sensing `TIR-900` (`900/0`, budget-exempt): `r_masked = +0.4601 [+0.3248, +0.5436]`, `mse = 0.8903`, `Var(ŷ) = 0.5217`, `peak_err_bpm = 3.66 [1.83, 3.66]`.
    - Content control `TIR-900-rolled`: `r_masked = +0.1044 [+0.0459, +0.1285]`, `mse = 1.3829`, `Var(ŷ) = 0.5424`, `peak_err_bpm = 5.49`.
    - Within-arm training diagnostics (epoch 149): train masked-token correlation `1 − resp_pearson ≈ 0.858`, Phase-II `grad_ratio_resp_to_tir` median `45.5` (p25 `33.9`, p75 `59.5`), validation `joint_loss` minimum `9.60` at epoch 75 drifting to `10.16` at epoch 149 (checkpoint still `fixed_epoch` 149).
  - **Secondary `C1` — flat `E_warm = 0` on `scattered`** ([`EXP-20261129-02`](exp_20261129_adr007_curriculum_ablation.md), `λ_resp = 5.0`, `λ_align = 0.5`): Fold-0 Stage-2 complete (`checkpoint-0149.pth`), 5-condition probe suite present at `output/eval/exp_20261129_curric_c1_fold0/{mode1,remote_sensing,remote_sensing_tir_rolled,respmax,mid}_fold0.json` plus paired `c0_vs_c1_*` contrasts. **Status caveat**: the `G3` verdict for that arm is not yet recorded under `code/notes/eval/`; read the JSONs, do not assume a direction.
  - **Tertiary `A0` — ADR-008 `scattered` anchor** ([`README.md`](../../eval/baselines/tir_resp/README.md)): `mse_tir = 0.769` at epoch 149, `TIR-200` `r_masked = +0.3256 [+0.2444, +0.4061]`, `Var(ŷ) = 0.4716`, `peak_err_bpm = 4.92`; `TIR-900` `+0.3819`, `Var(ŷ) = 0.6518`; `TIR-900-rolled` `+0.0823`. Used only for the absolute `mse_tir` guard (§5 G2) and as the 5-fold Stage-3 comparator (Layer 3).
  - **Pure-MSE reference `P0`** ([`adr007_pure_mse_fold0.md`](../../eval/baselines/tir_resp/adr007_pure_mse_fold0.md)): `mse_tir = 0.4274`, `TIR-200` `r_masked = +0.2266`, `Var(ŷ) = 0.6157`. Used only to state the visual-starvation window (`0.4274 → 0.769` under the ADR-008 objective).
- **Data Lineage**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`), reusing the existing offline TIR-ROI pixel cache (`--roi_cache`, ADR-011) and the 1000 Hz respiration session cache (`--resp_cache`, ADR-003). No dataset key changes, so both caches stay valid and the Fold-0 clip inventory is identical to `M0` / `A0` (`digest = dc80d46c…`).
- **Expected Delta (pre-registered; thresholds marked ⟦proposed⟧ are this plan's, not repo-measured)**:
  - **Intended loss balance is achieved (design check ⟦proposed⟧)**: epoch-149 `λ_resp · L_resp / mse_tir ∈ [0.30, 1.00]` (target ≈ `0.48` from §1.1), where `L_resp = 1.0·resp_mse + 2.0·resp_pearson + 1.0·resp_spectral` from the `[val] objective` logging line (`multimae.py` L1319–L1325; these raw terms are *not* written to `metrics.jsonl`) divided by `components['mse_tir']` from `metrics.jsonl`. Outside that window the sweep point missed its purpose: `> 1.0` means `0.2` is still too heavy, `< 0.30` means the respiration term has become negligible and the next point is `0.5` (the pure-MSE default) or `1.0`, not `0.2`.
  - **`λ_resp = 0.2` is sufficient (promotion)**: on Fold-0 **`val`**, either
    - *(rate win ⟦proposed⟧)* subject-median `peak_err_bpm` drops by `≥ 1.0 bpm` vs. `M0` on `TIR-200` and/or `TIR-900` (i.e. `TIR-200 ≤ 3.81 bpm` if `M0`'s `val` value equals its `test` value `4.81`), **or**
    - *(correlation win ⟦proposed⟧)* paired `Δ r_masked (N1 − M0) ≥ +0.03` on `TIR-200` and/or `TIR-900` with a 14-subject 95 % bootstrap CI `> 0`;
    - **and** in both cases `Δ r_masked ≥ −0.02`, `Var(ŷ) ≥ 0.45` ⟦proposed⟧, `mse < mse_const`, and `mse_tir ≤ 1.10 × M0` ⟦proposed⟧ (§5 G2).
  - **`λ_resp = 0.2` starves respiration (retain `M0`)**: `Δ r_masked (N1 − M0) ≤ −0.02` with CI `< 0`, **or** Mode-2 `respmax` subject-median `r_masked < +0.60` (⟦proposed⟧: `M0 = +0.8595`, so `−0.26`) **or** its paired `model − np.interp` CI stops excluding `0` (the ADR-017 G2 requirement). A simultaneous `mse_tir` improvement makes the starvation reading *stronger*, not weaker.
  - **`E_warm = 0` costs cross-modality**: `TIR-200` improves while Mode-2 `respmax` degrades (the flat schedule buys deployment exposure at the price of the inpainting teacher). This specific split is only attributable to `E_warm` once `D1`/`D2` exist (§2).
  - **Content control must survive**: `r_masked(TIR-900) − r_masked(TIR-900-rolled) ≥ +0.20` ⟦proposed⟧ (`M0` gap = `+0.3557`). A shrinking gap means the readout is drifting toward a prior/length artefact rather than content.

---

## 2. Configuration and Parameter Delta

*Hierarchy: explicit CLI flags > YAML config > built-in defaults. No new YAML file is created: `stage2_budget_tir_resp_2stream_anatomy_adr017.yaml` is used verbatim and **two** keys are overridden on the command line.*

- **Stage**: Stage 2 pre-training (Fold 0 only; 5-fold expansion and Stage 3 only after a `val`+`test` decision, §5 Layer 3)
- **Runner**: `code/runners/run_pretrain.py`
- **Base Config (used verbatim)**: `code/configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml`
- **Output Artifacts Directory**:
  - Local smoke: `/tmp/exp_20261130_lowsigw_smoke/`
  - HPC run: `$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0/fold0/stage2/`
  - HPC probe reports: `$PROJ_DIR/output/eval/exp_20261130_adr017_lowsigw_fold0/`
- **Initial Checkpoint**: `pretrained_encoder: videomae:k400` (`patch_stream: tir`; already fetched through `scripts/hpc/download_weights.sh`).
- **Exact Overrides (the complete delta)**:

```yaml
# ONLY active parameter changes vs. stage2_budget_tir_resp_2stream_anatomy_adr017.yaml,
# passed as CLI flags (both are recorded in masking.json and guarded on resume):
signal_weight: 0.2                  # was: 5.0. lambda_resp is a RELATIVE-MAGNITUDE knob and
                                    #   the respiration task got bigger: at masked_span the
                                    #   composite L_resp is O(1.9) against mse_tir 0.77, so
                                    #   5.0 bought a ~12:1 resp:visual split (see 1.1 above).
                                    #   Scaling by 5.0 * 0.5/12 ~= 0.21 targets near-parity,
                                    #   i.e. resp:visual ~ 0.48:1.
virtual_sensing_warmup_epochs: 0    # was: 20. No Phase-I function survives masked_span: the
                                    #   0.10 -> 0.50 ramp only protected an easy early Mode 2,
                                    #   which scattered provided and masked gaps removed (1.1
                                    #   premise 3); 0 is the documented "curriculum DISABLED"
                                    #   value => p(e) = p_virtual_sensing = 0.50 for e = 0..149
                                    #   (realized Mode-1 share 49.67% vs. 44.60%)
```

*Held fixed, byte-identical to `adr017.yaml` (selected keys, all verified in the file): `physio_placement: masked_span`, `physio_gap_min_tokens: 63`, `physio_gap_max_tokens: 125`, `physio_span_tokens: 0`, `p_virtual_sensing: 0.50`, `virtual_sensing_warmup_p: 0.10` (inert at `E_warm = 0`, retained so the manifest differs from `M0` in exactly one curriculum field), `resp_loss_mse_weight: 1.0`, `resp_loss_pearson_weight: 2.0`, `resp_loss_spectral_weight: 1.0`, `spectral_f_min/f_max: 0.10/0.60`, `spectral_n_fft: 0`, `align_weight: 0.5`, `align_proj_dim: 128`, `align_temperature: 0.07`, `align_core_weight: 1.0`, `align_gather_ddp: true`, `grad_balance_freq: 50`, `n_budget: 200`, `video_cap_ratio: 0.25`, `physio_cap_ratio: 0.40`, `video_min_tubes: 4`, `physio_draw_min: 1`, `spatial_sampling: anatomy_aware`, `core_row_bounds/core_col_bounds: 2,3`, `core_tubes_min/max: 1/2`, `periph_min_tubes: 1`, `spatial_patches: 36`, `physio_tokens: 250`, `epochs: 150`, `batch_size: 16`, `save_ckpt_freq: 10`, `opt: adamw`, `blr: 1.5e-4`, `min_lr: 0.0`, `warmup_epochs: 10`, `split_seed: 42`, `split_stratify: sex`, `val_select: fixed_epoch`, `val_criterion: joint_loss`, `eval_freq: 5`, `fs: 1000.0`, `sig_kernel: 32`, `seq_len: 0`, `temporal_stride: 4`, `tubelet: 2,16,16`, `input_size: 96`, `clip_duration: 8.0`, `clip_stride: 4.0`, `fps: 25.0`, `roi_padding: 0.10`, `crop_rule: square`, `roi_landmarks: ''`, `max_sway_px: 40`, `min_signal_spread: 0.0`, `rail_touch_v: 0.0`, `physio_norm: zscore`.*

Do not use `temporal_window`, `mask_ratio_visual`, `mask_ratio_signal`, or `loss_weight_waveform`; these are not active repo keys. Do **not** pass `--loss_weights` (it would override the whole per-stream policy and destroy the `λ_resp` isolation).

- **Arm Matrix (Fold 0)**

| Arm | Status | Placement | `λ_resp` (`signal_weight`) | `E_warm` | Exact CLI overrides | Params | GPU-h |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | ---: |
| **`M0`** (anchor) | Done (`adr017`, sha256 `6c80aa4e4327…`) | `masked_span 63..125` | `5.0` | `20` | *(none — shipped `adr017.yaml`)* | `103,906,080` | `0` |
| **`N1`** (this arm) | **New run** | `masked_span 63..125` | **`0.2`** | **`0`** | `--signal_weight 0.2 --virtual_sensing_warmup_epochs 0` | `103,906,080` | ~21.7 |
| `D1` *(optional)* | Deferred | `masked_span 63..125` | `5.0` | `0` | `--virtual_sensing_warmup_epochs 0` | `103,906,080` | ~21.7 |
| `D2` *(optional)* | Deferred | `masked_span 63..125` | `0.2` | `20` | `--signal_weight 0.2` | `103,906,080` | ~21.7 |
| `C1` *(context)* | Done (`EXP-20261129-02`) | `scattered` | `5.0` | `0` | *(on `adr008.yaml`)* | `103,906,080` | `0` |
| `A0` *(context)* | Done | `scattered` | `5.0` | `20` | *(shipped `adr008.yaml`)* | `103,906,080` | `0` |

- **Why `D1` / `D2` exist (and why they are deferred)**: `N1`, `M0`, `D1`, `D2` form a complete `2 × 2` factorial at fixed placement `masked_span` — `λ_resp ∈ {0.2, 5.0}` × `E_warm ∈ {0, 20}`. `N1` alone cannot attribute an effect to either factor. `D1` isolates `E_warm` (differs from `M0` in `E_warm` only; from `N1` in `λ_resp` only) and `D2` isolates `λ_resp` (differs from `M0` in `λ_resp` only; from `N1` in `E_warm` only). Run them **only if** `N1` clears the `val` gates (§5 G3) — otherwise the compound arm has already answered the only question that matters (the light objective does not help) and `~43.4` GPU-h are better spent elsewhere. The full `2 × 2 × 2` including the `scattered` half is **out of scope**: `scattered × 5.0 × E_warm 0` already exists as `C1`; `scattered × 0.2 × {0, 20}` does not and is not proposed here.
- **Resume guard (why a new `EXP_ROOT` is mandatory)**: `signal_weight` and `virtual_sensing_warmup_epochs` are both serialized into `masking.json` (the former under `objective`, the latter under `policy`), and `write_masking_manifest` refuses to resume an `output_dir` whose stable fields differ (`run_pretrain.py` L913–L935). `N1` must therefore own `$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0/`; pointing it at `M0`'s root aborts rather than silently replaying a different mask/objective.

---

## 3. Data and Split Provenance

- **Dataset**: `data_set: tir_roi` (`TirRoiRespPretrainDataset`, raw BP4D+ tree + `--roi_cache` + `--resp_cache`).
- **Subjects/Sessions/Windows**:
  - Fold-0 partition (`split_seed = 42`, `split_stratify = sex`): `97` `train` / **`14` `val`** / `28` assigned `test` subjects; `digest = dc80d46cf8e7…` (mirrored as `masking.json` → `run.role_digest` and `metrics.jsonl` → `role_digest`).
  - Verified Fold-0 `val` corpus: **14 subjects / 1,194 clips** (`--repeats 5`, `--seed 0`, `0` clips skipped as flat) — measured in [`adr017_floor_probe_fold0_val.md`](../../eval/baselines/tir_resp/adr017_floor_probe_fold0_val.md).
  - Verified Fold-0 `test` corpus: `28` assigned → **27 scored test subjects / 213 sessions / 1,742 clips** (one assigned subject yields no valid clip).
  - Train clips: `M0`'s own `metrics.jsonl` / Slurm log records the count; do not infer it here.
- **Partition**: `<exp_root>/fold0/partition.json` (write-once via `runners/run_partition.py`; **assert `digest == dc80d46c…`** on Link 1, otherwise all paired contrasts are void).
- **Split Policy & Leakage Firewall (ADR-001)**:
  - `train` (97 subjects): gradient updates only.
  - `val` (14 subjects): **the only role used to decide `N1` vs. `M0`** (§5 Layer 1).
  - `test` (27 scored subjects): **never loaded during training or during the `val` decision**; scored **once**, only if a `val` gate clears (Layer 2).
- **Cache Dependencies**: `$WORK_SCRATCH/tir_roi_cache` (ADR-011) and `$WORK_SCRATCH/resp_cache` (ADR-003), already built and reused verbatim (`min_signal_spread: 0.0`, `rail_touch_v: 0.0` are pinned `0.0` because validity comes from the cache; a non-zero legacy raw filter is refused when `--resp_cache` is attached).
- **Selection Rule**: within the arm, `val_select: fixed_epoch` (`checkpoint-0149.pth`, epoch 149 = all 150, `eval_freq: 5`, `val_criterion: joint_loss`). Across arms, selection uses **only** the `val` zero-shot probes (§5 Layer 1) — never total `val_loss`/`joint_loss`, which is not comparable across objectives or placements (ADR-008 §4, ADR-017 §4). Note that with `E_warm = 0` the validation curve has no epoch-20 step, so it is stationary across epochs 0–149 (cf. `EXP-20261129-02` §3).

---

## 4. Geometry and Modality Contract

Byte-identical to `M0` (ADR-007 §2.2, ADR-017 §2):

- **Visual Stream**: `tir` (3-channel false-colour thermal ROI), `[B, 3, 50, 96, 96]` (200 source frames at `fps = 25.0` decimated by `temporal_stride = 4` → `T = 50`); `tubelet = (2, 16, 16)` → `(G_t, G_h, G_w) = (25, 6, 6)` = `36` spatial tubes × `25` tokens = `900` visual tokens.
- **Physiological Stream**: `resp`, `[B, 1, 8000]` (`8.0 s × 1000 Hz`, `seq_len = 0`); `sig_kernel = 32` → `N_s = 250` tokens of `32 ms`.
- **ROI Contract**: `roi_padding = 0.10`, `crop_rule = square`, `roi_landmarks = ''` (12-point TIR `nose_mouth`), `max_sway_px = 40`.
- **Time Alignment**: $\text{sig\_kernel}/fs = 32/1000 = 0.032$ s and $\text{tubelet}_t \cdot \text{temporal\_stride}/fps = 2\cdot4/25 = 0.320$ s, giving the exact integer ratio $R = N_s/G_t = 250/25 = 10$ (`MultiModalMAE._check_space_time_alignment`).
- **Masking Geometry**: constant encoder input `[B, 200, 768]` on every step; `n_budget = 200`; anatomy-aware core `r ∈ {2,3}`, `c ∈ {2,3}` → tubes `{14,15,20,21}`, `S_core ∈ {1,2}`, `periph_min_tubes = 1`; Mode 1 = `(K_tir, K_resp) = (200, 0)`; Mode 2 = `K_resp ∈ {25, 50, 75, 100}` with `M = 250 − K_resp ∈ {225, 200, 175, 150}` masked tokens. Under `masked_span (63, 125)`: $\mathcal{N}(150) = \mathcal{N}(175) = \{2\}$ and $\mathcal{N}(200) = \mathcal{N}(225) = \{2,3\}$ — every masked run is `2.016..4.000 s` (0.2–2.4 cycles of the `0.10–0.60 Hz` passband), separated by ≥ 1 kept token. **Gate G0 already passed at exactly these bounds** ([`adr017_floor_probe_fold0_val.md`](../../eval/baselines/tir_resp/adr017_floor_probe_fold0_val.md)), so it is not re-run.
- **Schedule change**: `E_warm = 0` → `p(e) = 0.50 ∀e`, i.e. no Phase-I/Phase-II boundary. Counts are unchanged (`counts_generator(42, epoch, step)` is untouched), and placement consumes a separate RNG stream that Mode 1 does not draw from (ADR-017 R4/I4), so Mode-1 and remote-sensing masks remain **identical** to `M0` for the same `--seed 0` — which is what makes the Mode-1 / `TIR-900` contrasts paired.
- **Normalisation**: dataset-side per-clip z-score (`physio_norm: zscore`, `ddof = 0`, `ZSCORE_EPS = 1e-6`); model-side `target_norm` pinned to `'none'` by `pin_roi_target_norm`.
- **Checkpoint Compatibility**: `103,906,080` parameters (identical parameter set to `M0`, including the `1,378,048` Stage-2-only InfoNCE projection parameters dropped cleanly on Stage-3 transfer). Compatible with the 1000 Hz / 96 px Stage-3 lineage; incompatible with `64 px` or `tir_channels = 1` checkpoints.

---

## 5. Evaluation Contract

Three layers. Layer 1 decides (ADR-001), Layer 2 confirms once, Layer 3 gates adoption (ADR-009).

1. **Layer 1 — Fold-0 `val` decision (`14` subjects, `1,194` clips, 1× A100 via Slurm)**:
   - **Tooling constraint (verified)**: `run_eval_recon.py` declares `--split` with `choices=('test', 'corpus')` — there is no `'val'` choice. Run `val`-role probes as `--split corpus --subjects "$VAL_SUBJECTS"`, with `VAL_SUBJECTS` read from `fold0/partition.json['roles']['val']`. `--subjects` refuses ids outside the evaluated role, so naming the 14 `val` ids under `corpus` cannot leak a `train`/`test` subject (§8.4).
   - **Conditions per arm** (identical to the `M0` protocol, so the pairing is exact): `respmax` (`--resp_probe masked_span --interp_baseline --kept_tir 0.111 --kept_resp 0.40`), `mid` (`--kept_tir 0.139 --kept_resp 0.30`), `mode1`/`TIR-200` (`--resp_probe hidden --kept_tir 1.0 --kept_resp 0.0`), `remote_sensing`/`TIR-900` (`--resp_probe hidden --kept_tir 1.0 --exempt_budget`), `remote_sensing_tir_rolled` (`… --ablate_stream tir --ablate_mode roll`); all with `--repeats 5 --batch_size 16 --seed 0 --preload --device cuda --pretext_metrics`.
   - **Both arms must be scored on `val` with the same command**: `N1` (new) **and** `M0` (never scored on `val` — its record is `test`-only), because the gate is a *paired* `val` comparison. `C1` should be scored on `val` too if its `scattered` context is to appear in the ablation table.
   - **Mask identity**: `--batch_size 16`, `--seed 0` pin clip order and per-batch placement draws; `run_eval_recon.py --resp_probe masked_span` replays the checkpoint's recorded `(63, 125)` bounds (`gap_min/max_tokens = −1` default), so `N1` and `M0` probe the same gaps without any override.
   - **Paired comparison**: `python -m scripts.project.compare_recon_arms --a <M0 val json> --b <N1 val json> --metric {r_masked,var_hat,peak_err_bpm,mse}`, which reports per-clip paired `mean_delta ± se_delta`, `t`, win/loss/tie, and `per_subject_median_delta` (no built-in bootstrap). Post-hoc 14-subject 95 % bootstrap CIs (2,000 resamples, seed 0) are computed from `per_subject_median_delta`.
   - **Training-side observables** (epoch 149, within-arm unless noted): `mse_tir` (**comparable across placements** — the mode/count sequence is bit-identical and only `resp` placement moves), `mse_resp` / `resp_pearson` / `resp_spectral` / `grad_ratio_resp_to_tir` (**not** comparable across a `λ_resp` change: the diagnostic measures `‖∇(λ_resp · L_resp)‖`, so `N1`'s `grad_ratio` is expected to be roughly `0.2/5.0 = 1/25` of `M0`'s median `45.5` **purely from the weight rescaling** — never report that as degradation).
   - **Do not reconstruct a composite total by multiplying printed components.** The identity is exact only when every objective term is active on every step — verified on `P0`: `0.4274 + 0.5 × 0.1066 = 0.4807`, the recorded `loss`. For an ADR-008 run it is not: `A0`'s recorded epoch-149 components (`mse_tir 0.769`, `mse_resp 0.220`, `resp_pearson 0.127`, `resp_spectral 0.213`, `loss_align 0.015`) evaluate to `0.769 + 5×(0.220 + 2×0.127 + 0.213) + 0.5×0.015 = 4.21`, while its recorded `loss` is `3.529` — because the respiration terms accrue only on Mode-2 steps while the total averages all steps. Use the logged `val_loss` total and the logged objective terms as two independent numbers; never derive one from the other.
   - **The design check of §1.1 needs two sources, and one of them must be archived by hand**: `make_eval_record(...)` (`run_pretrain.py` L1172–L1185) persists only `components` (`mse_tir`, `mse_resp`) and `criterion_value` (`= val_loss`) into `metrics.jsonl`; the ADR-008 `objective` block (`resp_mse`, `resp_pearson`, `resp_spectral`, `loss_align`, `align_active`) is emitted by `multimae.py` L1319–L1325 and consumed only by the stdout line `[val]   objective  resp_mse=… resp_pearson=… resp_spectral=…` (`run_pretrain.py` L1197–L1199) and by W&B (`val/resp_mse`, …). Therefore: (i) keep the Slurm stdout (`logs/*.out`); (ii) compute `L_resp = 1.0·resp_mse + 2.0·resp_pearson + 1.0·resp_spectral` from that line and `mse_tir` from `metrics.jsonl`; (iii) do the same for `M0`. Note the `val` component means are averages over *resp-active* steps while `val_loss` averages all steps, so form the ratio consistently for both arms.
   - Also verify the realized Mode-1 share (`49.67%` expected; replay with `scripts/project/figure_token_allocation.py`).
2. **Layer 2 — One-shot Fold-0 `test` confirmation (`27` scored subjects / `1,742` clips, promoted arm only)**:
   - Only if a Layer-1 gate clears: score `N1` **once** with `--split test --repeats 5 --batch_size 16 --seed 0 --preload --pretext_metrics --interp_baseline` on all five conditions and pair against `M0`'s archived `test` reports in `output/eval/exp_20261127_adr017_fold0/`. Required outcome: the Layer-1 direction reproduces without rolled-control inflation.
3. **Layer 3 — Downstream Stage-3 go/no-go (ADR-009, follow-up, gating for any default change)**:
   - Tier 1: session-assembled `band_limited_pearson` (`0.10–0.60 Hz`, Hann overlap-add against `resp_cache`), `pearson`, `mae_bpm`.
   - Tier 2: `psd_mae`, `dominant_freq_error_hz`, `hf_power_rel`, single-tone-template win fraction (`> 50 %` of subjects).
   - Tier 3 (HRV): **not applicable** (8 s `resp` clips; the repo does not estimate systolic/diastolic BP).
   - Adoption gate: pooled 5-fold Stage-3 `Δ band_limited_pearson ≥ +0.02` with 95 % CI `> 0` against a **matched** `masked_span` Stage-3 arm. **Caveat (verified)**: no 1000 Hz `resp_cache` Stage-3 five-fold baseline exists yet for `masked_span`, and `code/configs/finetune/resp_tir_roi_hpc.yaml` still ships the legacy `100 Hz / temporal_stride 2 / sig_kernel 16 / min_signal_spread 0.1 / rail_touch_v 9.900` parameters — a matched Stage-3 pair must first be built, or Layer 3 is not evaluable.

- **Numerical Gates** (⟦proposed⟧ = this plan's threshold; all others are repo-measured references)

| Gate | Metric | Required Threshold | Measurement Scope |
|---|---|---|---|
| G1 (Contract & wiring) | Startup banners, manifest, role digest | `0` NaN/Inf; `[B, 200, 768]` every step; `[mask]` prints `E_warm=0`, `p_target=0.5`, `placement=masked_span gaps=63..125 tokens = [2.016, 4.0] s`, `N(M)={150:[2],175:[2],200:[2,3],225:[2,3]}`; `[objective]` prints `lambda_resp=0.2` and **`[objective] OFF-ADR-008` does NOT fire**; `masking.json` → `objective.signal_weight == 0.2`, `policy.virtual_sensing_warmup_epochs == 0`, `policy.physio_gap_min/max_tokens == 63/125`; `partition.json` `digest` & `masking.json` `run.role_digest` == `dc80d46c…`; param count `103,906,080` | Local smoke + HPC Link 1 |
| G2 (Visual & collapse health) | Epoch-149 `mse_tir`; `Var(ŷ)`; content control | `mse_tir ≤ 1.10 × M0` ⟦proposed⟧ (read `M0`'s epoch-149 value from its `metrics.jsonl`; the absolute `1.15` reject line follows ADR-008 §4, and `0.846` = `1.10 × A0`'s `0.769` is the secondary cross-check); `Var(ŷ) ≥ 0.45` ⟦proposed⟧ with a hard collapse abort at `< 0.25`; `r_masked(TIR-900) − r_masked(TIR-900-rolled) ≥ +0.20` ⟦proposed⟧ | Fold-0 stage-2 log + `val` probes |
| G2b (Intended loss balance) | `λ_resp·L_resp / mse_tir` at epoch 149 | `∈ [0.30, 1.00]` ⟦proposed⟧, target ≈ `0.48` (`M0` ⇒ ≈ `12 : 1`, §1.1). `L_resp` from the `[val] objective` stdout line + W&B, `mse_tir` from `metrics.jsonl` `components` (the objective block is **not** persisted). Outside the window the weight missed its purpose regardless of the probe result: `< 0.30` ⇒ respiration term negligible, next point `0.5`/`1.0`; `> 1.00` ⇒ `0.2` still too heavy | Fold-0 Stage-2 `metrics.jsonl` + archived `logs/*.out` (both arms) |
| G3 (Decision on `val`) | Paired `N1 − M0` on `TIR-200` / `TIR-900`: `peak_err_bpm`, `r_masked`, `var_hat`, `mse` | **Promote** iff (a) `Δ peak_err_bpm ≤ −1.0 bpm` ⟦proposed⟧ with `Δ r_masked ≥ −0.02` and `Var(ŷ) ≥ 0.45`, **or** (b) paired `Δ r_masked ≥ +0.03` ⟦proposed⟧ (14-subject 95 % CI `> 0`) with `Δ peak_err_bpm ≤ +0.5 bpm` and `Var(ŷ) ≥ 0.45`; and `mse < mse_const` in both cases | Fold-0 **`val`** (14 subjects, 1,194 clips, 5 draws) |
| G3′ (Objective-not-starved diagnostic) | `respmax` 100/100 `masked_span`: subject-median `r_masked` and paired `model − np.interp` | `r_masked ≥ +0.60` ⟦proposed⟧ **and** paired `model − np.interp` 95 % CI `> 0` (this second half is ADR-017's G2 requirement, `M0` = `+0.3571 [+0.3010, +0.4223]` on `test`) | Fold-0 `val` |
| G4 (One-shot `test`) | Paired `Δ (N1 − M0)` on `TIR-200`, `TIR-900`, `TIR-900-rolled` | Reproduces the G3 direction on `test`, with the `TIR-900 − TIR-900-rolled` gap `≥ +0.20` ⟦proposed⟧ | Fold-0 **`test`** (27 scored subjects, 1,742 clips; promoted arm only) |
| G5 (Downstream adoption, follow-up) | Pooled 5-fold Stage-3 `Δ band_limited_pearson` | `≥ +0.02` (95 % CI `> 0`) vs. a matched `masked_span` Stage-3 arm, and `> 50 %` of subjects beat the single-tone template — **currently not evaluable** (no matched Stage-3 baseline exists, §5 Layer 3) | All 5 folds Stage-3 `test` (ADR-009) |

---

## 6. Resource Envelope

- **Hardware**:
  - Stage 2 (`N1`): Lichtenberg HPC `acc_short` 13-link chain via `scripts/hpc/submit_pretrain_chain.sh` — 1 node, `gpu:a100:4`, `ntasks = 4`, `cpus-per-task = 16`, `--mem-per-cpu = 1G`, `TIME = 00:25:00` (identical to `M0`, `A0`, `C1`).
  - Probes: 1× A100 via Slurm (`acc_short`, `cpus-per-task = 8`, `--mem-per-cpu = 16G`, `--time = 02:00:00`). **Never on a login node** (`AGENTS.md` §2; `notes/spec/04_configs_and_execution.md` §4.2.1 — a login-node probe chain was `SIGKILL`ed after preloading 1,742 clips).
- **Peak VRAM Cap**: unchanged from the matched arms — scalar loss-weight and placement changes add `0` parameters and `0` activation memory (placement runs on CPU). Measured references: **3.80 GB allocated / 4.82 GB reserved** at batch 8 on a 15 GB T4 with `103,906,080` params (ADR-008 plan, 2026-11-25), and **~6.8–7.0 GB allocated / ~9.5 GB reserved** at batch 16 FP32 on a 40 GB A100 (`EXP-20261129-02` §6). Record actual Link-1 numbers rather than assuming.
- **Batch Size**: `16` per GPU (`64` global across 4 GPUs; peak `lr = blr · 64/256 = 3.75e-5` after a 10-epoch linear warmup).
- **Workers**: `8` per rank on HPC (`env_hpc.sh`); `0` in local smoke.
- **Expected Runtime & Budget**:
  - `N1` Stage-2 (150 epochs, 4× A100): **~5.4 wall-clock hours (~21.7 GPU-hours)** across 13 links (measured on the identical `A0`/`M0` geometry).
  - `val` probe set: 5 conditions × 3 arms (`N1`, `M0`, optional `C1`) at 1,194 clips ≈ **~2.5 min/condition** (scaled from `M0`'s 2:45–3:53 per condition on 1,742 `test` clips), i.e. **≲ 0.4 GPU-h** in total.
  - One-shot `test` set (`N1` only): **~18 min** (~0.3 GPU-h).
  - Optional `D1` + `D2`: **~43.4 GPU-h** (+ ~0.25 GPU-h probes).
  - **Total if only `N1` proceeds: ~22.4 GPU-h.** Total with the decomposition: **~66 GPU-h**.
- **Abort Rule**:
  - Any `NaN`/`Inf` loss, CUDA OOM, or `digest` / `run.role_digest` mismatch vs. `dc80d46c…`.
  - `[objective] OFF-ADR-008` fires (would mean a weight was accidentally zeroed, not rescaled).
  - `lambda_resp != 0.2` or `E_warm != 0` in the Link-1 `[objective]` / `[mask]` banner, or a `masking.json` field mismatch.
  - `mse_tir > 1.15` at epoch 149 (visual starvation, ADR-008 §4) — stop chaining the remaining links for this arm.
  - `Var(ŷ) < 0.25` on the first `val` probe set (collapse) — do not spend the `test` pass.

---

## 7. Local Smoke Verification

Run from `code/` with the active virtual environment (`source scripts/env_local.sh`; on HPC only the `pytest` block is login-safe).

**Step 7.1 — Zero-data contract tests (CPU, no GPU)**

```bash
pytest tests/test_adr017_masked_span_placement.py tests/test_mask_placement.py \
  tests/test_two_stream_anatomy_masking.py tests/test_budget_masking.py \
  tests/test_adr008_composite_objective.py -q
```

**Step 7.2 — One-epoch smoke (verifies both overrides, the `[mask]` banner and `masking.json`)**

```bash
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml \
  --signal_weight 0.2 \
  --virtual_sensing_warmup_epochs 0 \
  --exp_root /tmp/exp_20261130_lowsigw_smoke --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --num_workers 0 \
  --max_entries 16 --batch_size 4 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261130_lowsigw_smoke/out
```

*(Add `--roi_cache <LOCAL_ROI_CACHE> --resp_cache <LOCAL_RESP_CACHE>` when running against local caches; the cache keys must match `roi_padding 0.10 / crop_rule square / clip_seconds 8 / fps 25` and `fs 1000`.)*

**Step 7.3 — Multi-step Mode-1/Mode-2 smoke (exercises both regimes within one short epoch)**

```bash
python -u runners/run_pretrain.py \
  -c configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml \
  --signal_weight 0.2 --virtual_sensing_warmup_epochs 0 \
  --exp_root /tmp/exp_20261130_lowsigw_c2 --fold 0 --dev_smoke \
  --epochs 1 --warmup_epochs 0 --num_workers 0 \
  --max_entries 100 --batch_size 8 --grad_balance_freq 2 \
  --output_dir /tmp/exp_20261130_lowsigw_c2/out
```

- **Success Condition**: exit code `0`; `0` NaN/Inf; encoder input `[B, 200, 768]` on every step; both `single_visual` (Mode 1) and `inpainting` (Mode 2) observed in Step 7.3; `[mask]` prints `p_target=0.5  E_warm=0 … placement=masked_span gaps=63..125 tokens = [2.016, 4.0] s  N(M)=…`; `[objective]` prints `alpha=1 beta=2 gamma=1  lambda_resp=0.2 …lambda_align=0.5` and **no** `[objective] OFF-ADR-008` line; `masking.json` records `objective.signal_weight: 0.2` and `policy.virtual_sensing_warmup_epochs: 0`; `partition.dev.json` written cleanly.
- **Recorded Artifacts**: smoke stdout/stderr, `<out>/masking.json`, `<out>/selection.json`, `<exp_root>/fold0/partition.dev.json`, `<out>/checkpoints/`.

---

## 8. HPC and Full Run *(submitted 2026-11-30 — see the submission record below)*

**Submission record (2026-11-30, login node `logc0003`)**

| What | Command of record | Job IDs |
|---|---|---|
| `N1` Stage-2 chain (150 epochs, 4×A100, 13 × 25 min) | `submit_pretrain_chain.sh` with `CFG2=…adr017.yaml` + `--signal_weight 0.2 --virtual_sensing_warmup_epochs 0` (`SAVE_FREQ=10`) | `57791001` … `57791013` (`afterany` chain) → reached epoch 137 |
| `N1` Stage-2 top-up (epochs 138–149) | same command, `LINKS=2` | `57811303`–`57811304` |
| `val` probes, arm `M0` | `ARMS=M0 sbatch --partition=acc_short --time=00:25:00 scripts/hpc/submit_exp_20261130_val_probes.sbatch` | `57791169` (COMPLETED, 24:10) |
| `val` probes, arm `C1` | `ARMS=C1 …` (same) | `57791170` (COMPLETED, 23:01) |
| `val` probes, arm `N1` | `ARMS=N1 CONDS="respmax_masked_span mid_masked_span mode1"` and `ARMS=N1 CONDS="remote_sensing remote_sensing_tir_rolled"`, both `--dependency=afterany:57811304` | `57811305`, `57811306` (COMPLETED) |
| **`D1` Stage-2 chain** (attribution, `λ_resp = 5.0`, `E_warm = 0`) | same chain, `EXP_ROOT=…/exp_20261130_adr017_d1_ewarm0`, trailing flag only `--virtual_sensing_warmup_epochs 0`, `LINKS=15` | `57831613`–`57831627` |
| `val` probes, arm `D1` | `ARMS=D1` with the same two `CONDS` splits, `--dependency=afterany:57831627` | `57831628`, `57831629` |
| plumbing smoke (8 clips, 5 conditions, `M0`) | `SMOKE=1 SMOKE_ARMS=M0 …` | `57791167` (COMPLETED) |
| *(superseded)* first probe attempt | cancelled after the `PARTITION` env collision (§ below) | `57791029`, `57791037`, `57791038`, `57791039` |

**Partition rule learned on submit**: the LUA `job_submit` plugin *promotes* any `acc_short` job whose `--time` exceeds the 30-minute slot to `acc` (observed: a 02:00:00 request came back as `Partition changed from acc_short to acc`). `acc` carries `PriorityJobFactor=10` versus `100` for `acc_short`, so such a probe pends behind other tenants' jobs for hours. **Probe jobs must therefore stay `≤ 00:25:00`**; the 5-condition matrix was split into one 25-minute job per arm instead of a single 2-hour job.

All commands run from `code/` after `source scripts/env_hpc.sh && activate_project_env` (and after the `videomae:k400` weights were fetched once via `bash scripts/hpc/download_weights.sh` and both caches verified).

### Step 8.1 — Dry-run the chain (login node, zero GPU)

```bash
DRY_RUN=1 \
EXP_ROOT="$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh \
  --signal_weight 0.2 --virtual_sensing_warmup_epochs 0
```

### Step 8.2 — Launch Arm `N1` (150 epochs)

```bash
EXP_ROOT="$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0" \
FOLDS="0" \
CFG2="configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr017.yaml" \
DATA_SET2="tir_roi" \
ROI_CACHE="$WORK_SCRATCH/tir_roi_cache" \
RESP_CACHE="$WORK_SCRATCH/resp_cache" \
LINKS=13 TIME="00:25:00" PARTITION="acc_short" GPU_TYPE="a100" GPUS=4 SAVE_FREQ=10 \
bash scripts/hpc/submit_pretrain_chain.sh \
  --signal_weight 0.2 --virtual_sensing_warmup_epochs 0
```

Confirm on Link 1: `partition.json` `digest == dc80d46c…`, `masking.json` `objective.signal_weight == 0.2`, `policy.virtual_sensing_warmup_epochs == 0`, `policy.physio_gap_min/max_tokens == 63/125`, no `OFF-ADR-008` banner.

*(Optional `D1`: same command with `EXP_ROOT=…/exp_20261130_adr017_d1_ewarm0` and only `--virtual_sensing_warmup_epochs 0`. Optional `D2`: `EXP_ROOT=…/exp_20261130_adr017_d2_lam02` and only `--signal_weight 0.2`.)*

### Step 8.3 — Fold-0 `test` probes (1× A100) — only after a `val` win

```bash
CKPT="$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth" \
OUT_DIR="$PROJ_DIR/output/eval/exp_20261130_adr017_lowsigw_fold0" \
sbatch --export=ALL scripts/hpc/submit_adr017_probes.sbatch
```

*(This wrapper hardcodes `--split test`, `--repeats 5 --batch_size 16 --preload --seed 0 --device cuda --pretext_metrics` and the five conditions, and replays the arm's own `(63, 125)` bounds for `masked_span`.)*

### Step 8.4 — Fold-0 `val` probes (1× A100) for `N1`, `M0` **and** `C1`

`run_eval_recon.py --split` has no `'val'` choice, and `submit_adr017_probes.sbatch` hardcodes `--split test`, so the `val` role is expressed as `--split corpus --subjects <14 val ids>` (the only admissible workaround: `--subjects` refuses ids outside the evaluated role). The committed wrapper is [`scripts/hpc/submit_exp_20261130_val_probes.sbatch`](../../../scripts/hpc/submit_exp_20261130_val_probes.sbatch); it reads the 14 ids from the fold-0 partition (asserting exactly 14), pins `--gap_min_tokens 63 --gap_max_tokens 125` **explicitly** so all three arms probe identical masked_span masks (a `scattered` checkpoint refuses the probe without them), and runs the five conditions per arm:

```bash
# one 25-minute job per arm (a longer --time gets promoted to the slow `acc` partition)
ARMS="M0" sbatch --partition=acc_short --time=00:25:00 scripts/hpc/submit_exp_20261130_val_probes.sbatch
ARMS="C1" sbatch --partition=acc_short --time=00:25:00 scripts/hpc/submit_exp_20261130_val_probes.sbatch
ARMS="N1" sbatch --partition=acc_short --time=00:25:00 \
  --dependency=afterany:57791013 scripts/hpc/submit_exp_20261130_val_probes.sbatch

# plumbing check on an existing checkpoint (8 clips, 5 conditions, ~2 min)
SMOKE=1 SMOKE_ARMS=M0 OUT_DIR="$WORK_SCRATCH/tmp_e1130_val_smoke" \
  sbatch --partition=acc_short --time=00:20:00 scripts/hpc/submit_exp_20261130_val_probes.sbatch
```

Output layout: `<OUT_DIR>/val_<ARM>/{respmax_masked_span,mid_masked_span,mode1,remote_sensing,remote_sensing_tir_rolled}_fold0.json` plus a per-condition `.log` and `checkpoint.sha256`. The `N1` job exits `3` with a clear message if `checkpoint-0149.pth` does not exist yet (chain killed before epoch 149) — resubmit it in that case.

### Step 8.5 — Paired `val` ranking (CPU-only, login node)

```bash
VAL_N1="../output/eval/exp_20261130_adr017_lowsigw_fold0/val_N1"
VAL_M0="../output/eval/exp_20261130_adr017_lowsigw_fold0/val_M0"

for cond in mode1 remote_sensing remote_sensing_tir_rolled respmax_masked_span mid_masked_span; do
  for metric in r_masked var_hat peak_err_bpm mse; do
    python -m scripts.project.compare_recon_arms \
      --a "$VAL_M0/${cond}_fold0.json" \
      --b "$VAL_N1/${cond}_fold0.json" \
      --metric "$metric" \
      --out "$VAL_N1/n1_vs_m0_${cond}_${metric}.json"
  done
done
```

Then compute the 14-subject 95 % bootstrap CIs (2,000 resamples, seed 0) from each report's `per_subject_median_delta`, and assemble Gate G2b from its two sources (see §5 Layer 1 — `metrics.jsonl` carries only the MSE components; the ADR-008 objective terms exist only on stdout / W&B):

```bash
N1_RUN="$WORK_SCRATCH/exp_20261130_adr017_lowsigw_ewarm0"
M0_RUN="/work/scratch/ne95ocyg/exp_20261127_adr017_tir_resp"

# (a) mse_tir / mse_resp / val_loss: the last persisted evaluation record
for M in "$N1_RUN/fold0/stage2/metrics.jsonl" "$M0_RUN/fold0/stage2/metrics.jsonl"; do
  echo "== $M"; tail -n 1 "$M" | python -c "import json,sys;print(json.dumps(json.load(sys.stdin),indent=2))"
done

# (b) resp_mse / resp_pearson / resp_spectral: the last '[val]   objective' line per arm
grep -h '\[val\]   objective' code/logs/*.out | tail -n 4
```

Then, per arm: `L_resp = 1.0*resp_mse + 2.0*resp_pearson + 1.0*resp_spectral` and `ratio = lambda_resp * L_resp / mse_tir` with `lambda_resp = 5.0` (`M0`) and `0.2` (`N1`). **Archive those stdout lines with the reports** — they are the only record of the objective decomposition. If `M0`'s stdout is no longer on disk, read the equivalent `val/resp_mse` etc. from its W&B run and state that the source was W&B.

---

## 9. Decision, Rollback, and Reporting

- **Accept (promote `N1` into the Stage-3 comparison)**: `N1` clears G1, G2, G3 (and G3′), and G4. Report the `val`+`test` deltas against `M0`, then run the matched 5-fold Stage-3 pair required by G5 (note: that baseline does not exist yet and the shipped Stage-3 config is still the legacy 100 Hz geometry — building it is a prerequisite, not part of this plan).
- **Retain `M0` (`masked_span`, `λ_resp = 5.0`, `E_warm = 20`)**: no `val` gate clears (all deltas inside the paired CI, or rate traded against `r_masked` / `mse_tir`). Stop after Layer 1; do not spend the `test` pass or the `D1`/`D2` runs.
- **Diagnose a `λ_resp`-starvation signature before drawing any conclusion**: if `N1` shows Mode-2 `respmax` collapse (G3′ fails, `M0 = +0.8595`) **together with** better `mse_tir`, the compound arm has demonstrated only that 0.2 is too light *for this placement* — it has **not** shown which of the two changed factors caused it. In that case run `D1` (`λ_resp = 0.2`, `E_warm = 20`) to separate them, or abandon the light-weight direction as `EXP-20261129-01` Block 2's `λ_resp = 2.0` arm would already have signalled.
- **If G2b lands outside `[0.30, 1.00]`, the sweep point is wrong, not the hypothesis**: `L_resp` at `masked_span` is larger than `scattered`'s, and the exact factor is now measurable. Re-derive the next `λ_resp` from the observed ratio — `λ* = λ_used × (target ratio ÷ observed ratio)` with `target ≈ 0.5` — which for a measured ratio of `0.30` gives `≈ 0.33` and for `1.0` gives `≈ 0.10`. Record that arithmetic; do not re-run a guessed grid.
- **If premise 1's phase prediction fails** (`peak_err_bpm` does not move while `r_masked` and `Var(ŷ)` are unchanged across a correct balance), the 8 s single-clip FFT peak error is bounded by window length / encoder temporal resolution rather than by loss weighting — the same stop-rule conclusion as [`EXP-20261129-01`](exp_20261129_adr008_weight_sweep.md) §9, and an argument for session-level (ADR-009, 30 s) evaluation instead of more Stage-2 weight search.
- **Rollback**: **none required** — no file is edited; both changes are CLI flags on top of the shipped `adr017.yaml`. To restore the anchor, launch with no trailing overrides (that *is* `M0`). Never resume `N1`'s `EXP_ROOT` without its two flags: the `masking.json` guard rejects the mismatch.
- **Stop/Retire Rule**: stop at Layer 1 if `Var(ŷ) < 0.25`, `mse_tir > 1.15` at epoch 149, or `TIR-900 − TIR-900-rolled < +0.20`; do not run `D1`/`D2` on a losing `N1`; do not expand to folds 1–4 without a Layer-3 Stage-3 win.
- **Reproducibility Artifacts**: `git rev-parse HEAD`; the exact CLI string per arm; `partition.json` `digest` (`dc80d46c…`); `masking.json` (`objective.*` incl. `signal_weight: 0.2`, `policy.virtual_sensing_warmup_epochs: 0`, `policy.physio_gap_min/max_tokens: 63/125`, `run.role_digest`); `metrics.jsonl` `role_digest` **plus the epoch-149 `[val]   objective  resp_mse=… resp_pearson=… resp_spectral=…` stdout lines for both arms** (the objective decomposition exists nowhere else on disk — Gate G2b depends on them); `sha256sum checkpoint-0149.pth`; Slurm job IDs and logs; the 5 `val` JSONs per arm; all paired `n1_vs_m0_*` reports; the token-allocation replay from `scripts/project/figure_token_allocation.py` (expected Mode-1 share `49.67%`); and, if promoted, the one-shot `test` JSONs.
- **Outcome Record**: do **not** record measured results here. Land verified tables under `code/notes/eval/baselines/tir_resp/adr017_low_sigweight_ewarm0_fold0.md` and, if the anchor moves, update ADR-008 §5 / ADR-017 accordingly.
