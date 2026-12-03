# Signal Weight (`λ_resp`) & Cross-Modal Gradient Balance: Why `L_resp` Outscales `L_tir` Even at `λ = 1.0`

*Plain-English technical note (2026-11-30). Explains why the respiration objective (`L_resp`) produces much larger gradient norms at the shared thermal encoder latents (`z_tir`) than visual pixel reconstruction (`L_tir`) even at equal outer weight (`signal_weight = 1.0`), whether modality gradients should ideally be matched in magnitude, and what the Fold-0 ADR-007 vs. ADR-008 measurements imply for tuning `signal_weight`. Authoritative design and code live in `code/notes/design/ADR-008-composite-objective-and-cross-modal-alignment.md`, `code/core/multimae.py`, `code/core/criterion.py`, and `code/core/resp_composite.py`; nothing here overrides them.*

---

## The short version

1. **Why `||∇ L_resp||_2 >> ||∇ L_tir||_2` even at `signal_weight = 1.0`:**
   - **Mean-reduction dilution works against `tir`, not `resp`.** `MaskedMSELoss` averages over `~1.1M` masked `tir` pixel scalars vs. `4.8K–8.0K` masked `resp` samples — dividing `tir`'s per-scalar gradient by ~135× more elements and shrinking its L2 norm by `~11.6×` (further attenuated by the wider `768 -> 1536` linear head and per-cube z-scoring). Even under **pure MSE** (`ADR-007`), `L_resp` already has a `~1.8×` larger Phase-II median gradient norm at `λ = 1.0` (`~3.4×` on Mode-1 steps).
   - **At `λ_resp = 1.0`, `L_resp` is still a 3-term composite sum (`1.0*MSE + 2.0*Pearson + 1.0*Spectral`)**, whereas `L_tir` is a single `MaskedMSELoss`. Adding Pearson + Spectral amplifies `L_resp` gradients by another `~6–7×` on top of pure MSE, producing the measured **~13× Phase-II** (and **~37× Phase-I**) natural gap at `λ_resp = 1.0`.
   - **Scale-invariant (`1 / amplitude`) and L1 terms are inherently steeper than MSE.** Both `MaskedPearsonLoss` and `BandLimitedSpectralLoss` normalize by prediction norm/energy, so their gradients scale inversely with predicted amplitude (`1 / ||p_centered||_2`), and the spectral term uses an L1 sum across 16 passband bins whose subgradients stay `±1` rather than shrinking with error.
2. **Should modality gradient magnitudes ideally be close?**
   - **Same order of magnitude (`~0.1×` to `10×`), yes — exact `1.0×` match, no.** AdamW rescales the combined step `g_tir + λ_resp * g_resp`, so it cannot correct a `60×` intra-step dominance; extreme ratios starve whichever modality is quieter.
   - In Fold-0 ADR-008 (`signal_weight = 5.0`), the resulting `66.5×` Phase-II dominance visibly starved visual reconstruction (`mse_tir` degraded from `0.427` in pure-MSE ADR-007 to `0.769` in ADR-008, while removing InfoNCE alone left `mse_tir = 0.787`). Lowering `signal_weight` into `~0.1–1.0` is therefore a well-motivated ablation to retain composite anti-collapse benefits while letting `tir` representation learning recover.

![Natural unweighted vs. weighted gradient magnitudes of L_tir vs. L_resp (ADR-008 Fold-0)](figures/adr008_natural_loss_grad_scales.png)

*Figure generated from executed Fold-0 ADR-008 logs via `code/notes/explanation/figures/generate_stage2_takeaway_figures.py` (`make_natural_loss_scales`). Companion training-trajectory ratio plot: `figures/adr008_idea_b_grad_balance_fold0.png`.*

---

## 1. What the gradient-balance probe actually measures

Every `grad_balance_freq = 50` global optimizer steps (`code/core/multimae.py`, `forward()` probe block and `_dz_slice`; amended by `ADR-018` to also emit directional cosine similarity `grad_cos_resp_tir`), the model computes two non-destructive L2 norms with respect to the **visible thermal rows `z_tir`** of the post-norm shared encoder output `z`:

$$g_{\text{tir}} = \left\|\frac{\partial \mathcal{L}_{\text{tir}}}{\partial z_{\text{tir}}}\right\|_2, \qquad g_{\text{resp}}^{(\lambda)} = \left\|\frac{\partial (\lambda_{\text{resp}}\,\mathcal{L}_{\text{resp}})}{\partial z_{\text{tir}}}\right\|_2 = \lambda_{\text{resp}}\left\|\frac{\partial \mathcal{L}_{\text{resp}}}{\partial z_{\text{tir}}}\right\|_2.$$

Because differentiation is linear in the scalar multiplier `signal_weight` ($\lambda_{\text{resp}}$), dividing the logged `grad_norm_resp` by `5.0` recovers the exact natural unweighted norm $\|\nabla_{z_{\text{tir}}} \mathcal{L}_{\text{resp}}\|_2$ at $\lambda_{\text{resp}} = 1.0$:

| Phase (ADR-008 Fold 0) | Median $\|\nabla_{z_{\text{tir}}} \mathcal{L}_{\text{tir}}\|_2$ | Median $\|\nabla_{z_{\text{tir}}} \mathcal{L}_{\text{resp}}\|_2$ ($\lambda=1$) | Median $\|\nabla_{z_{\text{tir}}} (5\mathcal{L}_{\text{resp}})\|_2$ ($\lambda=5$) | Median natural ratio ($\lambda=1$) | Median applied ratio ($\lambda=5$) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Phase I** (epochs 0–19, 90% Mode 2) | `1.1e-04` | `3.7e-03` | `0.018` | **~37×** | ~185× |
| **Phase II** (epochs 20–149, 50% Mode 1) | `4.3e-03` | `5.1e-02` | `0.253` | **~13×** | **66.5×** |

---

## 2. Four mechanisms behind the `~13×` (Phase II) and `~37×` (Phase I) gap at `λ = 1.0`

### 2.1 Mean-reduction dilution hurts the larger output stream (`tir`) — even for pure MSE
`ADR-008 §1.2.2` originally hypothesized that `tir`'s `~1.1M` decoded scalars per step (`700–800` masked tubelets × `3 × 2 × 16 × 16 = 1536` scalars) would drown out `resp`'s `4.8K–8.0K` scalars (`150–250` tokens × `32` samples). Under **sum** reduction that intuition holds, but `MaskedMSELoss` (`code/core/criterion.py:30-35`) uses **mean** reduction over both patch dimension $F_s$ and masked token count $B \cdot n_{\text{masked},s}$:

$$\frac{\partial \mathcal{L}_{\text{MSE},s}}{\partial \hat{y}_{b,n,j}} = \frac{2}{B \cdot n_{\text{masked},s} \cdot F_s}(\hat{y}_{b,n,j} - y_{b,n,j}) \;\implies\; \left\|\frac{\partial \mathcal{L}_{\text{MSE},s}}{\partial \hat{y}}\right\|_2 = \frac{2\sqrt{\mathcal{L}_{\text{MSE},s}}}{\sqrt{B \cdot n_{\text{masked},s} \cdot F_s}}.$$

- Averaging over **~135× more scalars** in Mode 1 (`700 × 1536` vs. `250 × 32`) makes `tir`'s raw gradient L2 norm at the head output **$\sqrt{135} \approx 11.6\times$ smaller** than `resp`'s for equal RMS error.
- **Head geometry & target coherence reinforce the gap:**
  - `self.heads['tir']` (`nn.Linear(768, 1536)`) vs. `self.heads['resp']` (`nn.Linear(768, 32)`), both Xavier-initialized (`code/core/multimae.py:557-566, 607-611`), further attenuate uncorrelated `tir` errors relative to `resp`.
  - Masked `tir` targets are **per-cube z-scored** (`_targets`, `multimae.py:983-988`), removing local DC/contrast per `2×16×16×3` tubelet so high-frequency pixel residuals partially cancel when backpropagated into `z_tir`. Masked `resp` targets are **per-clip z-scored** smooth `0.10–0.60 Hz` waves (`target_norm='none'`), so all 32 samples within a 32 ms token (and adjacent tokens) share coherent residuals that sum constructively into `z_tir`.

**Empirical check (pure MSE alone):** In the matched 2-stream pure-MSE ADR-007 Fold-0 run (`EXP-20261128-01`, `signal_weight = 0.5`, `code/notes/eval/baselines/tir_resp/adr007_pure_mse_fold0.md`), the Phase-II median ratio was `0.954` at `λ = 0.5` — i.e., **~1.8–1.9×** in favor of `resp` at `λ = 1.0` (and ~3.4× on Mode-1 steps) with zero Pearson or Spectral terms.

### 2.2 At `λ_resp = 1.0`, `L_resp` is still a 3-term composite sum (`1.0 + 2.0 + 1.0`)
Setting outer `signal_weight = 1.0` removes only the outer `5.0` multiplier; it leaves the full `CompositeRespLoss` (`code/core/resp_composite.py:347-349`, `stage2_budget_tir_resp_2stream_anatomy_adr008.yaml:158-164`):

$$\mathcal{L}_{\text{resp}} = 1.0\,\mathcal{L}_{\text{MSE}} + 2.0\,\mathcal{L}_{\text{Pearson}} + 1.0\,\mathcal{L}_{\text{spectral}},$$

whereas $\mathcal{L}_{\text{tir}} = 1.0\,\mathcal{L}_{\text{MSE,tir}}$ is a single squared-error term. Comparing the two Fold-0 runs at `λ_resp = 1.0` isolates the composite effect directly:
- **ADR-007 pure MSE** ($\alpha=1, \beta=0, \gamma=0$): Phase-II median ratio $\approx \mathbf{1.9\times}$ (`0.954 / 0.5`).
- **ADR-008 composite** ($\alpha=1, \beta=2, \gamma=1$): Phase-II median ratio $\approx \mathbf{13\times}$ (`66.5 / 5.0`).

The `2.0 * L_Pearson + 1.0 * L_spectral` terms therefore add roughly **~7×** more gradient magnitude on top of pure MSE.

### 2.3 Scale-invariant (`1 / amplitude`) and L1 gradients are intrinsically steeper than MSE
- **`MaskedPearsonLoss` (`resp_composite.py:104-116`):** Differentiating $1 - r_b = 1 - \langle \tilde{p}_b, \tilde{y}_b\rangle / (\|\tilde{p}_b\|_2 \|\tilde{y}_b\|_2)$ gives a gradient whose norm scales as **$1 / \|\tilde{p}_b\|_2$**. Whenever the decoder predicts a damped or low-variance waveform (early epochs or uncertain Mode-1 steps), dividing by $\|\tilde{p}_b\|_2$ amplifies the gradient strongly — the intended anti-collapse repulsion of ADR-008 §2.2.2.
- **`BandLimitedSpectralLoss` (`resp_composite.py:213-243`):** Normalizing PSD over the 16 bins in `[0.10, 0.60] Hz` by total in-band energy $\sum_j P_{\hat{y}}(j)$ is likewise homogeneous of degree 0 (so its gradient also scales as $1/\text{amplitude}$). Moreover, it uses a **summed L1** distance $\sum_{k=4}^{19} |\tilde{P}_{\hat{y}}(k) - \tilde{P}_y(k)|$ (not averaged over bins), whose `±1` subgradient does not decay linearly as prediction error shrinks.
- **Global coherence:** Both terms act coherently across the entire 8-second (8000-sample) breathing cycle, pushing all masked `resp` tokens in a unified low-frequency direction back into `z_tir`.

### 2.4 Why Phase I (`~37×`) has an even larger ratio than Phase II (`~13×`)
- **Phase I (epochs 0–19):** The randomly initialized shared decoder blocks initially predict near-zero cube means for `tir` with weak attention back to `z_tir`, keeping $\|\nabla_{z_{\text{tir}}}\mathcal{L}_{\text{tir}}\|_2$ very small (`1.1e-4`). Simultaneously, `resp` starts near zero variance (`resp_pearson ≈ 0.999` in epochs 0–2), activating `MaskedPearsonLoss`'s $1/\|\tilde{p}_b\|_2$ repulsion immediately (`3.7e-3`, ~37× larger).
- **Phase II (epochs 20–149):** Increasing `p_virtual` from `0.1 → 0.5` introduces far more **Mode-1 steps** ($K_{\text{resp}} = 0$), where `z_tir` is the sole conditioning input for all 250 `resp` tokens (driving Mode-1 $\|\nabla_{z_{\text{tir}}}\mathcal{L}_{\text{resp}}\|_2$ up to `~0.16` at `λ = 1` vs. `~0.002` on Mode-2 steps). At the same time, as `tir` cross-attention matures over epochs 20–60, $\|\nabla_{z_{\text{tir}}}\mathcal{L}_{\text{tir}}\|_2$ grows ~40× (`1.1e-4 → 4.3e-3`), narrowing the median natural ratio from ~37× to ~13×.

---

## 3. Ideally, should modality gradient magnitudes be close?

**Yes to order-of-magnitude parity (`~0.1×` to `10×`), no to blind `1.0×` equality.**

1. **Why extreme imbalance hurts (and AdamW does not save you):** AdamW rescales each parameter by the running RMS of the **combined** gradient $g_{\text{total}} = g_{\text{tir}} + \lambda_{\text{resp}} g_{\text{resp}}$. That makes optimization invariant to multiplying the *entire* loss by a constant, but it **cannot** rescue a modality whose gradient is `60×` smaller inside the sum — the update direction of the shared encoder is still dictated almost entirely by the louder stream.
   - Ratio $\ll 0.05\times$: the physiological stream is starved and fails to shape `z_tir`.
   - Ratio $\gg 10\times$: the visual stream is starved; the encoder over-specializes to fitting training-subject `resp` waveforms directly instead of learning rich generalizable facial thermal structure.
2. **Why exact `1.0×` is not a universal rule:**
   - **Asymmetric task roles:** If both modalities are equal pre-training targets, `~0.5×–2×` (GradNorm-style) is a good default. When `resp` is the downstream target and `tir` MSE is a visual structural regularizer, the optimum can sit modestly above or below `1.0×` (ADR-008 §3.2 / §4 originally targeted `[0.05, 0.50]` specifically to protect `tir` representations).
   - **Gradient direction matters too:** Aligned or orthogonal gradients coexist cleanly across a `5×` gap; conflicting gradients interfere even at `1×`.
   - **Step-level mode variation is expected:** Because Mode 2 ($K_{\text{resp}} > 0$) naturally produces much smaller `resp` gradients into `z_tir` than Mode 1 ($K_{\text{resp}} = 0$), balance should be judged on the Phase-II median rather than enforced identically on every step.

---

## 4. What the Fold-0 evidence shows & implications for tuning `signal_weight`

Comparing all three executed Fold-0 arms archived under `code/notes/eval/baselines/tir_resp/` (`README.md`, `adr007_pure_mse_fold0.md`, `adr008_infonce_ablation_fold0.md`):

| Fold-0 Arm (epoch 149) | `signal_weight` ($\lambda_{\text{resp}}$) | `align_weight` ($\lambda_{\text{align}}$) | Phase-II `grad_ratio` (`resp / tir`) | Final `mse_tir` | Mode-1 `TIR-200` $r$ | Full-TIR `TIR-900` $r$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ADR-007 Pure MSE** (`EXP-20261128-01`) | `0.5` | `0.0` | **0.95×** | **0.427** | `+0.227` | `+0.289` |
| **ADR-008 Composite** (run of record) | `5.0` | `0.5` | **66.5×** | `0.769` *(1.8× worse)* | **`+0.326`** | **`+0.382`** |
| **ADR-008 No-InfoNCE** (`EXP-20261129-03`) | `5.0` | `0.0` | **26.35×** | `0.787` *(no relief)* | `+0.256` | `+0.315` |

Key lessons for future `signal_weight` tuning:
- **Visual degradation came from `5.0 * L_resp`, not InfoNCE.** Turning off InfoNCE (`λ_align = 0.0`) still left a `26.35×` Phase-II `grad_ratio` (already `~5.3×` at `λ_resp = 1.0`) and gave no `mse_tir` recovery (`0.787` vs. `0.769`), while losing `+0.081` paired `TIR-200` correlation. Adding InfoNCE (`A0`) made `z_tir` more informative for `resp` decoding (raising `grad_ratio` further from `26.35× → 66.5×` because the decoder coupled more tightly to `z_tir`) without hurting `mse_tir` (`0.787 → 0.769`). Thus it was the over-weighted `5.0 * L_resp` — not InfoNCE — that pushed `mse_tir` nearly to ADR-008's `> 2×` degradation threshold (§4).
- **Explicit weighting must be calibrated from measured gradient norms, not output-count intuition.** Because `CompositeRespLoss` already carries a **~13×** natural Phase-II gradient advantage at `λ_resp = 1.0`, testing smaller `signal_weight` values (e.g., $\lambda_{\text{resp}} \in \{0.1, 0.5, 1.0\}$, targeting effective Phase-II gradient ratios around `~1×–13×` instead of `66.5×`) is the cleanest next ablation: it preserves the collapse-resistant shape of `L_Pearson + L_spectral` and InfoNCE while allowing `mse_tir` to recover toward `~0.43–0.50` — which should be judged ultimately by Stage-3 subject-level band-limited Pearson (ADR-009).
