# Which Metrics Best Describe Reconstructed Missing Respiration Waveform Quality?

*Plain-English technical note (2026-12-04). Explains why no single scalar metric suffices to evaluate reconstructed missing respiration (`resp`) waveforms—across both sensor-free virtual sensing (`Mode 1`, `TIR-200` / `TIR-900`) and missing-segment inpainting (`Mode 2`, `masked_span`)—and organizes the complementary metric suite implemented in this repository alongside optional morphology/phase diagnostics. Authoritative protocol and code live in [`code/notes/design/ADR-009-resp-waveform-evaluation-protocol.md`](../design/ADR-009-resp-waveform-evaluation-protocol.md), `code/evaluation/metrics.py`, `code/evaluation/assemble.py`, and `code/runners/run_eval_recon.py`; nothing here overrides them.*

---

## The short version

No single metric can fully characterize reconstructed physiological waveform quality because every individual scalar has a well-known blind spot:

- **`MSE` alone** rewards overly damped or near-flat predictions whenever exact phase is uncertain (the conditional-mean shrinkage trap).
- **Pearson `r` alone** is blind to amplitude scaling and out-of-band jaggedness, and can be inflated by a pure single-tone sinusoid at the right breathing rate.
- **Breathing-rate error (`BPM`) alone** ignores phase alignment and breath-to-breath waveform shape.

Evaluating missing-`resp` waveform reconstruction therefore requires **five complementary dimensions**—(1) rhythm & phase fidelity, (2) frequency & clinical rate accuracy, (3) pointwise calibration & collapse health, (4) smoothness & seam continuity, and (5) true morphology & causal shortcut controls—aggregated at the **held-out subject level** per `ADR-009`.

---

## 1. Rhythm & Phase Fidelity *(Headline)*

- **Band-limited Pearson $r$ (`0.10–0.60 Hz`)** — Stage-3 headline metric ([`ADR-009` §2.2](../design/ADR-009-resp-waveform-evaluation-protocol.md), `band_limited_pearson` in `code/evaluation/metrics.py`), alongside **`r_masked`** (computed strictly over masked samples) for Stage-2 zero-shot probes (`run_eval_recon.py`).
  - **Why it is the best single primary metric:** It is invariant to per-clip z-score scaling, offset, and low-frequency baseline drift, while remaining sensitive to **both** breathing frequency and exact inhalation/exhalation phase alignment.
  - **Plain Pearson $r$** (unfiltered) is reported alongside it strictly as a drift contrast.
- **Optional diagnostic (not yet in `metrics.py`): lag-tolerant max cross-correlation ($r_{\max}$) and optimal lag ($\tau^*$)** within a small physiological window (e.g., $\pm 1.0\text{ s}$). Because nostril thermal airflow and thoracic contact-belt expansion can exhibit a subject-dependent phase offset, comparing zero-lag $r$ against $r_{\max}$ separates *"wrong waveform"* from *"right waveform shifted by a constant physiological lag."*

---

## 2. Frequency & Clinical Rate Accuracy

- **Dominant-frequency error (`peak_err_bpm` / `dominant_freq_error_hz`)** on 8 s Stage-2 clips, and **derived breathing-rate metrics (`mae_bpm`, `RMSE_bpm`, bias, and `% within 10%` at `rate_tol = 0.10`)** over continuous 30 s assembled windows (`estimate_rate_bpm`, `rate_metrics` in `code/evaluation/metrics.py`).
- **In-band spectral distribution error (`psd_mae`)** (`spectral_metrics` in `code/evaluation/metrics.py`): L1 distance between unit-sum Welch PSDs inside `[0.10, 0.60] Hz`. Unlike single-peak BPM error, `psd_mae` captures irregular, non-stationary, or multi-modal breathing spectra.

---

## 3. Pointwise Accuracy & Collapse Health

- **Masked `MSE` vs. the constant-zero floor (`mse_const = 1.0` in z-score space):** Tests directly whether the reconstructed waveform is pointwise more accurate than predicting a flat mean line. Reading `MSE` together with `r_masked` catches over-amplified noise—for example, in the Fold-0 `ADR-019` Stage-2 comparison (`signal_weight = 1.0`), `pure_mse_sw1` achieved slightly higher `TIR-200` `r_masked` (`+0.337`) than `adr008_sw1_align05` (`+0.320`), yet paid a worse `MSE` (`1.057 > 1.00` vs. `0.997 < 1.00`).
- **Variance retention (`Var(ŷ)`):** Diagnoses conditional-mean shrinkage (`Var(ŷ) → 0`) vs. healthy dynamic range (`Var(ŷ) ≥ 0.60` target under `ADR-008`), and must always be read jointly with `r_masked` and `MSE` (high variance with low `r` is just loud noise).
- **Why raw/affine amplitude metrics are retired from headlines (`ADR-009` §2.2):** Because training targets are per-clip z-scored (`physio_norm: zscore`), model outputs carry no physical voltage scale. Oracle-calibrated fields (`amp_ratio`, `amp_rel_err`, `mae_affine`, `rmse_affine` from `amplitude_metrics`) leak per-session ground-truth scale and are retained only as non-gating diagnostics.

---

## 4. Smoothness, Continuity & Artifact Control

- **Out-of-band / high-frequency power ratio (`hf_power_rel` vs. `target_hf_power_rel`)** (`spectral_metrics` in `code/evaluation/metrics.py`): Quantifies energy above the respiratory passband, flagging choppy `32 ms` token-boundary steps, high-frequency ripples, or overlap-add seams.
- **Specifically for missing-segment inpainting (`ADR-017` `masked_span`):**
  - **Paired gain over linear interpolation (`model − np.interp`)** on `r_masked` and `MSE` (logged via `--interp_baseline` in `run_eval_recon.py`), verifying the model beats trivial boundary bridging across multi-second gaps (`63–125` tokens = `2.0–4.0 s`).
  - **Gap-boundary continuity** *(optional diagnostic)*: jump magnitude at the left/right edges of the masked span if seamless visual continuity across reconstructed holes is part of the claim.

---

## 5. True Morphology & Causal Shortcut Controls

- **Single-tone sinusoid template (`single_tone_template` in `code/evaluation/metrics.py`):** Least-squares $\cos/\sin$ fit at the reference's own dominant frequency—the theoretical ceiling of a pure rate-only model (`ADR-009` §2.3). Beating this template on a majority of held-out subjects—or adding **template-subtracted residual correlation** and **breath-cycle shape features** (inhale/exhale duration asymmetry, inter-breath pauses; noted as an open requirement in `ADR-009` §2.2 & §4)—is what justifies claiming *inter-breath waveform morphology* reconstruction rather than rate/phase tracking alone.
- **Content-destruction control (`TIR-900-rolled` in Stage-2 probes; off-face / global-motion controls in Stage-3):** Confirms that correlation and amplitude come from synchronized facial thermal physiology rather than a learned breathing prior or global head-motion confound.

---

## 6. Aggregation Rule (`ADR-009` & `ADR-019`)

Metric choice is only as reliable as its statistical unit of evaluation:

1. **Assemble continuous sessions first (Stage 3):** Combine overlapping sliding-window clips onto the session timeline via Hann overlap-add (`code/evaluation/assemble.py`), ANDing coverage with the `ADR-003` validity mask so invalid/rail-clipped stretches are excluded rather than scored as zero.
2. **Aggregate by subject, not by clip:** Compute the **per-subject median** across each subject's scored sessions, then report the **across-subject median (IQR) and 95% subject-level bootstrap CI** (`bootstrap_ci`, 2,000 resamples). Clips from the same subject are correlated and must not be treated as independent observations.
3. **Stratify by distortion tier (`ADR-010`):** Report `per_group` (`low` / `moderate` / `high` facial distortion) alongside overall subject medians so quiet-face performance does not mask robustness under expression/speech/motion.

---

## 7. Recommended Compact Thesis Table (5-Column Set)

For concise, defensible cross-arm comparisons (both Stage-2 non-gating diagnostics and Stage-3 gating `ADR-009` evaluations):

| Column | Metric(s) | Quality dimension captured |
| :--- | :--- | :--- |
| **1. Headline Waveform** | Band-limited Pearson `r` (`0.10–0.60 Hz`) [95% subj CI] *(Stage-2: `r_masked`)* | Rhythm + instantaneous phase fidelity |
| **2. Pointwise Calibration** | `MSE` vs. `1.00` constant floor *(z-score space)* | Pointwise accuracy & over-amplification penalty |
| **3. Clinical Rate** | `MAE_bpm` & `% within 10%` *(Stage-2: `peak_err_bpm`)* + `psd_mae` | Dominant breathing rate & spectral fidelity |
| **4. Signal Health** | `Var(ŷ)` & `hf_power_rel` (vs. target) | Collapse resistance & waveform cleanliness |
| **5. Control Margins** | `r(model) − r(rolled)` *(virtual sensing)*; `r(model) − r(np.interp)` & `% subjects > single_tone` *(inpainting / morphology)* | Causal thermal coupling & beyond-shortcut reconstruction |
