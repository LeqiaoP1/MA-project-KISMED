# ADR-019: Single-Fold 5-Repeat Independent Stratified Validation Protocol for Stage-2 Pre-Training Tuning & Ablations

- **Status**: Implemented (Pending Eval)
- **Date**: 2026-12-03
- **Author**: Ne95ocyg
- **Related Spec/Plan**: `code/notes/plan/features/ADR-019-repeated-val-ablation-and-tuning-protocol-plan.md`, `code/notes/design/ADR-001-subject-disjoint-split-and-selection.md`, `code/notes/design/ADR-009-resp-waveform-evaluation-protocol.md`, `code/notes/design/ADR-018-stage2-validation-and-gradient-balance-metrics.md`
- **Supersedes**: `N/A` (companion Stage-2 development/ablation protocol; `ADR-001` remains unchanged as the sole reporting protocol for 5-fold cross-validation)

> **Abstraction boundary.** This ADR specifies **what** is decided and **why** — research problem,
> mathematical definitions, invariants, logical parameters, falsifiable criteria, and trade-offs —
> independently of concrete module layouts or runner plumbing so the contract survives code
> refactoring. Implementation phases, target modules, YAML/CLI wiring, and test gates live in
> `code/notes/plan/features/ADR-019-repeated-val-ablation-and-tuning-protocol-plan.md`.

---

## 1. Context & Problem Statement

### 1.1 Objective and Scope

This ADR governs **ablation experiments and hyperparameter tuning during Stage-2 multimodal
pre-training model development only** (`MultiModalMAE` masking policies, loss weights, alignment
objectives, and optimization hyperparameters). It establishes a strict separation between **model
development** and **final Stage-2 performance evaluation**:

- **In scope (`ADR-019` — Stage-2 Model Development):** Repeated subject-level `70 / 10`
  `train`/`val` partitioning inside one fixed outer fold (default Fold 0) for Stage-2 ablation
  experiments and hyperparameter tuning (`run_pretrain.py`), evaluated **strictly on the `10%`
  validation subsets ($V_0, \dots, V_4$)** via whatever fixed validation metric and evaluation
  runner the study declares (`run_eval_recon.py --split val` probes, or `components.*` metric
  keys from `ADR-018` validation records), with cross-arm partition locking, per-repeat
  checkpoint-to-probe/visualization pairing, universal `test`/`corpus` blocking, and strict
  isolation from final evaluation and downstream reporting. **Metric definitions are out of scope** (owned by
  `ADR-009`/`ADR-018`); this ADR guarantees only that every compared arm is scored on identical
  validation data under an identical evaluation configuration.
- **Out of scope (`ADR-001` — Final Performance Evaluation & Downstream Tasks):**
  - **Final Stage-2 performance evaluation on the `20%` held-out test subjects ($B_k$)**
    (`run_eval_recon.py --split test` under `ADR-001`, scored once after development locks the
    winning Stage-2 configuration — never inside an `ADR-019` development sweep).
  - Downstream fine-tuning (`ADR-015`), final 5-fold cross-validation reporting (`ADR-001`,
    `ADR-009`), Stage-2 validation metric schema & gradient-balance probe definitions (`ADR-018`),
    and specific experiment grids (`code/notes/plan/experiments/`).

### 1.2 Motivation / Design Pressures

Under `ADR-001`, each outer fold partitions the usable BP4D+ subject universe (`N = 139`, outer
test block sizes `28 / 28 / 28 / 28 / 27`) into `70 / 10 / 20` subject-disjoint roles. On
**Fold 0** (illustrative realization: `28` test subjects, non-test pool `|P_0| = 111`), this
yields `97` train and `14` validation subjects (`8 F / 6 M` under `split_stratify='sex'`); on a
`27`-test fold, `|P_k| = 112` yields `98` train and `14` validation subjects. Per `ADR-001` I2
(`code/data/universe.py`), the partition is built over the full 139-subject corpus universe rather
than the clip-surviving subjects of the evaluated Stage-2 corpus (`133` of `139` for the TIR-RESP
corpus), so any drawn validation block $V_r$ may legitimately contain a small number of subjects
with no surviving clips in the evaluated Stage-2 dataset.

While `ADR-001` establishes validation-only selection (`I4`, `I5`, `I7`, `I9`), it intentionally
does not specify a hyperparameter-tuning or multi-arm ablation procedure. Running Stage-2
ablations (e.g., loss weights, masking curriculum, alignment terms) against a **single**
14-subject validation draw (`R = 1`) introduces high split sensitivity: one outlier subject (high
motion distortion or weak thermal SNR) shifts the validation summary disproportionately, causing
noisy arm rankings and unstable design decisions.

Conversely, evaluating ablations on the `20%` held-out test subjects ($B_k$) contaminates the
final Stage-2 performance evaluation, while tuning across all 5 outer folds wastes compute on
non-winning Stage-2 arms. Because **final Stage-2 performance evaluation uses the `20%` held-out
test subjects ($B_k$)** under `ADR-001`, repeating the stratified `70/10` subject-level
`train`/`val` draw **5 independent times** inside one fixed outer fold during model development
keeps $B_k$ completely untouched while reducing validation split variance and preserving
`ADR-001`'s exact split geometry.

### 1.3 Requirements

- **R1 — Outer test lock & explicit validation-role filtering (every Stage-2 entry point).** The
  outer fold's `20%` test block (`B_k`) is identical across all repeats and is never loaded,
  trained on, evaluated, probed, or visualized during an `ADR-019` sweep. Every Stage-2 runner
  that resolves a split/role must (a) block `test` and `corpus` (which includes `B_k`) via one
  shared gate, and (b) when scoring `val`, explicitly filter the clip pool to `plan.roles['val']`
  (`⊆ V_r`, disjoint from `T_r` and `B_k`) rather than falling through to corpus-wide evaluation.
- **R2 — Population-representative independent repeats.** Each of the `R = 5` repeats draws an
  independent, sex-stratified `10%` validation subset and `70%` training subset from
  `P_k = U \ B_k`, preserving `ADR-001`'s exact `70 / 10 / 20` share (`±2 pp`) and sex
  stratification on every repeat.
- **R3 — Cross-arm partition identity (write-once, load-only during runs).** Every Stage-2
  ablation arm and hyperparameter candidate in a study evaluates on the **exact same 5
  pre-materialized partitions**, verified cryptographically against `repeats_manifest.json` by
  every Stage-2 training, evaluation, probe, and visualization runner. Repeat-mode runs must load
  and verify existing records, reject conflicting CLI seed/stratifier overrides, and never mint
  new partitions.
- **R4 — Zero cross-repeat checkpoint-to-probe leakage.** Any Stage-2 evaluation, zero-shot
  reconstruction probe, masking-baseline probe, or visualization operating on repeat `r` may only
  pair a Stage-2 checkpoint trained on repeat `r` (`checkpoint.partition_digest == plan.digest`).
- **R5 — Fixed validation data and evaluation configuration per comparison.** Every repeat-mode
  Stage-2 arm must emit per-repeat validation artifacts that identify the partition and the
  evaluation configuration (`eval_freq > 0` for training validation; `recon_val.json` with the
  partition/checkpoint digests, repeat, arm, and evaluation settings for probes). All compared
  arms must be scored on the **identical** $V_r$ — the same validation subjects and clips, the
  same probe-target configuration, and full non-subsetted (uncapped) coverage of the
  clip-surviving subset $V_r^{\text{scorable}} \subseteq V_r$ in production. The probe `masking`
  caption is an **arm attribute**, not a cross-arm requirement: `run_eval_recon.py::pin_masking`
  derives it from `model.streams`, so it necessarily differs for stream-count/architecture
  ablations. The study declares one fixed validation
  metric in its pre-registered protocol before running; that metric and its direction are defined
  outside this ADR. This ADR does not compare training-loss values across arms.
- **R6 — Report-pipeline & downstream isolation.** `ADR-019` sweeps carry explicit non-poolable
  manifest metadata (`adr: "ADR-019"`, `report_poolable: false`) and must be refused by 5-fold
  reporting (`run_evaluate_kfold.py`, in both `--exp_root` and legacy `--root` modes) and by all
  downstream `--finetune` consumers (`run_waveform.py`, `run_finetune.py`, `run_au_probe.py`).

---

## 2. Decision & Parameter Exposure

**For Stage-2 multimodal pre-training ablation experiments and hyperparameter tuning conducted
within a single fixed outer fold (default Fold 0), freeze the outer fold's `20%` subject test
block `B_k` and materialize exactly `R = 5` independent, sex-stratified `70 / 10` subject-level
`train`/`val` partitions from the remaining `80%` non-test pool `P_k = U \ B_k`. Write the 5
`ADR-001`-schema partition records first and then one write-once `ADR-019` sweep manifest
(`repeats_manifest.json`) last as the commit marker; require every Stage-2 training, probe, and
visualization runner under `ADR-019` to load and verify against the manifest (never creating
partitions), enforce checkpoint-to-partition digest equality, block all `test`/`corpus` access and
restrict `val` evaluation strictly to `V_r`, contain per-arm outputs under the repeat/arm
hierarchy, isolate `ADR-019` roots and checkpoints from downstream fine-tuning and 5-fold
reporting, and compare configurations on the identical five validation partitions using one
fixed validation metric declared in the pre-registered study protocol (metric definitions owned
by `ADR-009`/`ADR-018`), aggregated with overlap-aware statistics across the repeats.**

The choice of metric, its direction, and its computation are **outside** this ADR. What this ADR
guarantees is that the data being scored are identical for every arm: the same $V_0,\dots,V_4$,
the same scorable subject set, and the same evaluation configuration (masks, seed, input
preprocessing).

### 2.1 Normative Definitions & Mathematical Specification

#### Constants

| Constant | Value | Meaning |
|---|---|---|
| Repeat count `R` | **5** | Number of independent stratified `train`/`val` splits per single-fold Stage-2 tuning/ablation study (`DEV_REPEATS`). |
| Role share | **70 / 10 / 20** (inherited from `ADR-001`) | Every repeat keeps the exact `ADR-001` subject shares (`±2 pp`). |
| Stratification | **`sex`** (default, inherited from `ADR-001`) | Every repeat's validation draw is sex-stratified via largest-remainder allocation so each split is population-representative. |
| Default seed stride `S` | **1000** | Default deterministic spacing between repeat validation seeds (`DEFAULT_VAL_SEED_STRIDE`, constrained to `>= K` to avoid collisions with `val_seed + fold`). |

#### Partition Generation & Canonical Digests

Given the corpus subject universe $U$ (`data/universe.py::corpus_subjects`), outer fold
$k \in \{0, \dots, K-1\}$ (default $k = 0$), partition seed $s_{\text{split}}$ (default `42`),
stratifier $\sigma$ (default `'sex'`), base validation seed $s_{\text{val}}$ (default
$s_{\text{split}}$), and stride $S \ge K$ (default `1000`):

1. Compute the $K = 5$ outer blocks $\{B_0, \dots, B_4\}$ identically to `ADR-001` and set
   $B_k$ as the locked test block and $P_k = \text{sorted}(U \setminus B_k)$ as the non-test pool
   (illustrative Fold-0 realization for `N = 139`: `|B_0| = 28`, `|P_0| = 111`).
2. Define the canonical test-block digest using the repository's `canonical_json` convention:
   $$\text{test\_digest} = \operatorname{SHA\text{-}256}\!\left(\text{canonical\_json}\bigl(\text{sorted}(B_k)\bigr)\right).$$
3. For each repeat index $r \in \{0, 1, 2, 3, 4\}$, derive the repeat validation seed once during
   manifest generation:
   $$s_{\text{val}}^{(r)} = s_{\text{val}} + r \cdot S.$$
   For $r = 0$, $s_{\text{val}}^{(0)} = s_{\text{val}}$, so **Repeat 0 is canonically identical to
   `ADR-001`'s Fold-$k$ partition** (identical `roles`, `counts`, `share`, seeds, and `plan.digest`
   — i.e., identical canonical payload excluding provenance `writer` metadata such as `argv`/`git`).
4. Construct repeat $r$'s partition $(T_r, V_r, B_k)$ via `ADR-001`'s `build_plan` with
   `(universe=U, fold=k, split_seed=s_split, split_stratify=sigma, val_seed=s_val^(r))`.
   Each draw selects $n_{\text{val}} = \text{clamp}(\text{round}(0.10 \cdot |U|), 1, |P_k|-1)$
   subjects independently from $P_k$ and sets $T_r = \text{sorted}(P_k \setminus V_r)$
   (Fold-0 realization for `N = 139`: `n_val = 14` [`8 F / 6 M`], `n_train = 97`; on a `27`-test
   fold: `|P_k| = 112`, `n_val = 14`, `n_train = 98`).
5. **Materialization order (idempotent/resumable):** Write all five `repeat<r>/partition[.dev].json`
   records first via write-once `save_plan`, then write `repeats_manifest[.dev].json` last via
   atomic single-file replace as the commit marker. Re-invoking the generator with identical inputs
   reuses matching records and completes any missing writes; any digest mismatch aborts.
6. Across $R = 5$ independent draws from $P_k$, the expected number of distinct validation
   subjects covered is:
   $$\mathbb{E}\!\left[\left|\bigcup_{r=0}^{R-1} V_r\right|\right] = |P_k|\!\left(1 - \left(1 - \frac{n_{\text{val}}}{|P_k|}\right)^R\right)$$
   (on Fold 0 with `|P_0| = 111`, `n_val = 14`: $\approx 54.4$ unique subjects, or $\approx 49\%$
   of $P_0$, across $R \cdot n_{\text{val}} = 70$ total validation subject-evaluations).

#### Comparison boundary (data identity only)

This ADR does not define a validation metric. A study declares **one fixed validation metric** in
its pre-registered protocol (`I7`), together with its direction (higher/lower) and the evaluation
configuration. The protocol must ensure that metric does not itself depend on the tuned variable
(e.g. a loss-weight sweep compares an unweighted `components.*` metric, never the weighted
training objective). All compared arms are scored with that metric on the identical partitions
and the identical evaluation configuration. Metric semantics remain owned by `ADR-009`
(respiration evaluation) and `ADR-018` (Stage-2 validation namespaces).

#### Invariants

| ID | Must hold |
|---|---|
| **I1 (Outer test lock & strict `val` filtering across every Stage-2 runner)** | Every repeat $r \in \{0,\dots,4\}$ satisfies `ADR-001` I1–I6, and all 5 repeats share the exact same test block $B_k$ (`test_digest`). Loading, training on, evaluating, probing, or visualizing `test` **or** `corpus` (which includes $B_k$) is strictly forbidden inside an `ADR-019` sweep, enforced by one shared protocol gate invoked by every role-resolving Stage-2 runner (`run_eval_recon`, `run_probe_masking_baselines`, `run_visualize_pretrain`). Whenever a runner evaluates `val`, it must explicitly restrict the clip/sample pool to `plan.roles['val']` so evaluated subjects satisfy $S_{\text{eval}} \subseteq V_r$ and $S_{\text{eval}} \cap (T_r \cup B_k) = \emptyset$. |
| **I2 (Independent, population-representative splits)** | Each repeat $r$ is drawn independently from $P_k$ using `ADR-001`'s sex-stratified largest-remainder allocation (`split_stratify='sex'`), ensuring every repeat matches corpus sex proportions and `70/10/20` shares within `±2 pp`. |
| **I3 (Cross-arm partition identity — write-once, load-only, manifest-verified)** | The 5 `ADR-001`-schema `partition.json` records and the write-once `repeats_manifest.json` (recording `adr: "ADR-019"`, `stage: "stage2"`, `fold`, `R = 5`, seeds, `universe_digest`, `test_digest`, and each repeat's `val_seed`, `digest`, `counts`, and `share`) are materialized **once** prior to running any arm. **Every** Stage-2 training, probe, and visualization runner operating under an `ADR-019` sweep must load and verify the repeat partition against `repeats_manifest.json` (including re-deriving `test_digest` and verifying any CLI `split_seed`/`split_stratify` against the manifest, while refusing CLI `--val_seed`); repeat-mode runs never call `build_plan`/`save_plan` and abort immediately on missing files or any mismatch. |
| **I4 (Per-repeat checkpoint-to-probe/viz pairing)** | Any Stage-2 zero-shot reconstruction probe (`run_eval_recon`), masking-baseline probe (`run_probe_masking_baselines`), or visualization (`run_visualize_pretrain`) operating on repeat $r$ may **only** load a Stage-2 checkpoint trained on repeat $r$, enforced by checking `checkpoint.args.partition_digest == plan.digest` (aborting on mismatch or missing digest in `ADR-019` repeat mode). Pairing a Repeat-0 checkpoint with Repeat $1\dots4$'s validation partition is strictly forbidden because $V_1, \dots, V_4 \subset T_0$ causes Stage-2 $\to$ probe validation leakage. |
| **I5 (Deterministic validation & evaluation-configuration provenance)** | Every Stage-2 repeat evaluates validation deterministically (`ADR-001` I6; `eval_freq > 0` required in repeat-mode `run_pretrain.py` so `ADR-018` validation records always exist). **Stage-2 probe arms** (`stage2_probe`: `recon_val.json`, scoring the `resp` stream) carry `partition_digest`, `checkpoint_partition_digest`, `repeat`, `arm_name`, the evaluation-configuration keys (`seed`, `repeats`, `pretext_band`, `split`, `target_norm`, `input_size`, `data_set`, probe-target keys `resp_probe`/`kept_resp`/`exempt_budget`/`pin_single_carrier`, dataset/probe caps `probe_subjects`/`probe_max_clips`/`data_max_sessions`/`data_max_entries`/`data_max_clips`, and `subset_applied`), arm-recorded `masking` and `streams` (the model's stream set), full pre-filter `scorable_val_subjects`, `scored_val_subjects`, `unscored_val_subjects`, and normalized top-level `per_subject`; they are exempted from `selection.json` rule checks and verified by `checkpoint_partition_digest == partition_digest == manifest.repeats[r].digest` plus identical evaluation-configuration keys (including probe-target keys) across arms; the recorded `masking` caption must agree only across arms sharing the same `streams`, so stream-count/architecture ablations remain comparable on the shared pinned `resp` target. **Stage-2 training validation arms** (`stage2_val`: `metrics.jsonl` + `selection.json` + `masking.json`) are path-identified (`arms/<arm_name>/repeat<r>/stage2/`) and verified for `role_digest == selection.json['partition_digest'] == manifest.repeats[r].digest`, identical `selection.json['rule']`, identical `counts.clips` and realized `counts.val_subjects_realized` (and `n_val_clips` where present), and identical `masking.json['policy']`/`metrics.jsonl['pinned']`/`seed`. |
| **I6 (Overlap-aware aggregation & scorable-set parity)** | On Fold 0 (`N = 139`, `|P_0| = 111`, `n_train = 97`), two independent repeats share $\approx 87.4\%$ of each training set ($97/111$; training-set Jaccard $\approx 0.78$) and may draw the same validation subject in multiple repeats. Arms must **never** be compared by treating the $5 \times 14 = 70$ subject-evaluations as 70 independent observations. Because `ADR-001` I2 partitions the full usable universe (`139`) while clip-surviving subjects of the evaluated Stage-2 corpus number `133` of `139` (TIR-RESP), probe coverage is defined against the full **pre-filter scorable validation subset** $V_r^{\text{scorable}} = V_r \cap U_{\text{clip-surviving}}$: (1) in **production** (`not dev_smoke`), `subset_applied == False` (including zero probe or training-checkpoint dataset caps) and `set(per_subject) == set(scored_val_subjects) == set(scorable_val_subjects) <= set(plan.roles['val'])`; under **`--dev_smoke`** (plumbing only), `set(per_subject) == set(scored_val_subjects) <= set(scorable_val_subjects) <= set(plan.roles['val'])` with `subset_applied` and active caps disclosed in `repeats_comparison.dev.json`; (2) within each repeat $r$, every compared probe arm has the **exact same** `scored_val_subjects` set; (3) any unscorable subjects $V_r \setminus V_r^{\text{scorable}}$ are reported explicitly; and (4) the overlap correction uses realized scored counts $n_{\text{val},r}^{\text{scored}} = |V_r^{\text{scorable}}|$ (for `stage2_probe`) or `counts.val_subjects_realized` (for `stage2_val`, falling back to manifest $n_{\text{val},r}$ with disclosure only on legacy records lacking it) alongside manifest $n_{\text{train},r}$; and (5) every scored metric $m_{r,u}(a)$ and its repeat summary $M_r(a)$ must be **finite** — a non-finite (`NaN`/`Inf`) value aborts the comparison, since finiteness is the precondition for the `median`, $s_\Delta$, and $t_{\text{corr}}$ statistics. |
| **I7 (Pre-registered budget & non-nested CV disclosure)** | Candidate Stage-2 configurations must be pre-registered in an experiment protocol (`code/notes/plan/experiments/`) before launching (preserving `ADR-001` I9 against adaptive over-tuning). Because $P_0 = B_1 \cup B_2 \cup B_3 \cup B_4$ overlaps with Folds 1–4's outer test blocks, any subsequent `ADR-001` 5-fold thesis report using Stage-2 hyperparameters selected under `ADR-019` must explicitly disclose Fold-0 pool tuning and report strictly unseen Fold 0 ($B_0$) alongside Folds 1–4 as an empirical optimism check. *(Procedural/governance invariant; enforced via experiment protocol review rather than a unit test.)* |
| **I8 (Strict report-pipeline & downstream isolation + per-arm containment)** | Per-repeat `partition.json` files stay strictly `ADR-001`-schema-identical (`schema: "adr-001/partition/1"`, `adr: "ADR-001"`). Sweep-level `repeats_manifest.json` (`schema: "adr-019/repeats_manifest/1"`) and `repeats_comparison.json` (`schema: "adr-019/comparison/1"`) carry `adr: "ADR-019"`, `stage: "stage2"`, and `report_poolable: false`. All **per-arm, per-repeat Stage-2 outputs** (`run_pretrain.py` `--output_dir` and `run_eval_recon.py` `--out`) must reside under `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/`; **sweep-level aggregate reports** (`repeats_comparison[.dev].json`) reside under `<exp_root>/fold<k>/report/`. `run_evaluate_kfold.py` (**both** `--exp_root` mode and legacy `--root`/`--run_prefix` mode) and all downstream `--finetune` consumers (`run_waveform.py`, `run_finetune.py`, `run_au_probe.py`, checking resolved local checkpoint paths after `resolve_encoder_weights`) must refuse any `ADR-019` root or checkpoint. |

#### Overlap-Aware Aggregation & Comparison Rules

For `stage2_probe`, let $V_r^{\text{scored}} \subseteq V_r^{\text{scorable}} \subseteq V_r$ denote
the common scored validation subject set of repeat $r \in \{0,\dots,R-1\}$ (equal to
$V_r^{\text{scorable}}$ in production; verified identical across all compared arms), with
$n_{\text{val},r}^{\text{scored}} = |V_r^{\text{scored}}|$ and
$n_{\text{train},r}$ read from `repeats_manifest.json`; let $m_{r,u}(a)$ denote subject $u$'s
clip-median `resp` probe metric for arm $a$ on repeat $r$, and
$M_r(a) = \operatorname{median}_{u \in V_r^{\text{scored}}} m_{r,u}(a)$. For `stage2_val`,
$M_r(a)$ is the fixed validation metric taken from the `selected_epoch` validation record
(`ADR-018`; the metric and its direction are declared by the study protocol), with
realized validation subject count $n_{\text{val},r}^{\text{realized}}$ read from
`counts.val_subjects_realized`. Let $a_0$ denote the baseline arm.

1. **Primary arm summary (repeat-level):**
   $$\bar{M}(a) = \frac{1}{R}\sum_{r=0}^{R-1} M_r(a), \qquad s_M(a) = \sqrt{\frac{1}{R - 1}\sum_{r=0}^{R-1}\bigl(M_r(a) - \bar{M}(a)\bigr)^2},$$
   accompanied by median, $[\min_r M_r(a),\, \max_r M_r(a)]$, the full per-repeat vector
   $[M_0(a), \dots, M_{R-1}(a)]$, the metric's declared direction, and per-repeat realized validation
   subject counts vs. partition $n_{\text{val},r}$ (plus explicit unscorable lists
   $V_r \setminus V_r^{\text{scored}}$ for `stage2_probe`).
2. **Primary paired comparison against baseline (sign-aligned):**
   For each repeat $r$, compute the sign-aligned paired gain $\Delta_r$ (positive = improvement
   over $a_0$ per the metric's declared direction), then report:
   - Mean paired gain $\bar{\Delta} = \frac{1}{R}\sum_{r=0}^{R-1} \Delta_r$, paired SD $s_\Delta$,
     and the per-repeat vector $[\Delta_0, \dots, \Delta_{R-1}]$.
   - Paired win count $W = \sum_{r=0}^{R-1} \mathbb{I}[\Delta_r > 0]$ out of $R = 5$.
3. **Co-primary unique-subject paired bootstrap diagnostic** (`stage2_probe`, where per-subject
   validation metrics $m_{r,u}(a)$ exist):
   For each unique scored validation subject $u \in \bigcup_{r=0}^{R-1} V_r^{\text{scored}}$,
   average its probe metric across the repeats in which $u \in V_r^{\text{scored}}$:
   $$\tilde{m}_u(a) = \frac{1}{|\{r : u \in V_r^{\text{scored}}\}|}\sum_{r:\, u \in V_r^{\text{scored}}} m_{r,u}(a).$$
   Compute a subject-level paired bootstrap 95% CI (`ADR-009`) over the sign-aligned
   $\{\tilde{\delta}_u\}_u$ (aligned by the metric's declared direction) so every unique subject
   enters with weight 1
   (never double-counting repeated subjects), and report the number of unique subjects
   $N_{\text{uniq}}$ and repeat-overlap counts. Because the underlying Stage-2 models share
   $\approx 87.4\%$ of their training sets across repeats, note that this CI captures
   subject-level variability across $\bigcup_r V_r^{\text{scored}}$ but remains slightly
   anti-conservative relative to true independent re-training.
4. **Approximate overlap-corrected significance check (Nadeau & Bengio, 2003):**
   Report the Nadeau–Bengio resampled paired $t$-statistic with $\nu = R - 1 = 4$ degrees of
   freedom, using realized counts ($\bar{\rho}_{\text{nb}} = \frac{1}{R}\sum_{r=0}^{R-1}
   \frac{n_{\text{val},r}^{\text{scored}}}{n_{\text{train},r}}$ for `stage2_probe`, or
   $\frac{1}{R}\sum_{r=0}^{R-1} \frac{n_{\text{val},r}^{\text{realized}}}{n_{\text{train},r}}$
   for `stage2_val`):
   $$t_{\text{corr}} = \frac{\bar{\Delta}}{\sqrt{\left(\frac{1}{R} + \bar{\rho}_{\text{nb}}\right) s_\Delta^2}}.$$
   *Caveat (approximation):* Nadeau & Bengio's $n_{\text{val}} / n_{\text{train}}$ variance
   correction ($\frac{1}{5} + \frac{14}{97} \approx 0.3443$ on Fold 0 when all 14 are scorable;
   $\frac{1}{5} + \frac{14}{98} \approx 0.3429$ on a 27-test fold) approximates between-repeat
   correlation under standard repeated holdout ratios. Under $70/10$ draws from $P_k$, training-set
   overlap is $\approx 87.4\%$, so actual between-repeat dependence can exceed the proxy and
   $t_{\text{corr}}$ is an **approximate** check rather than an exact test. It must always be
   interpreted alongside $[\Delta_0, \dots, \Delta_4]$, paired win count $W / 5$, and (for
   `stage2_probe`) the co-primary unique-subject bootstrap CI above.

### 2.2 Logical Parameter Surface

Parameters are split cleanly between **manifest generation** (single source of truth),
**Stage-2 repeat execution** (read-only consumers of the manifest), and **repeat aggregation**:

| Parameter | Scope | Type | Default | Allowed / Constraints | Role |
|---|---|---|---|---|---|
| `emit_repeats` | Manifest generator only (`run_partition.py`) | `bool` | `False` | flag | Materializes all `R = 5` `repeat<r>/partition[.dev].json` files first, then `repeats_manifest[.dev].json` last (named `emit_repeats` to avoid colliding with `--repeats <int>` mask draws in Stage-2 evaluators). |
| `val_seed_stride` | Manifest generator only (`run_partition.py`) | `int` | `1000` | integer `>= K` | Deterministic spacing $S$ between repeat validation seeds; recorded once in `repeats_manifest.json` and absent from Stage-2 training runners. |
| `fold` | Manifest + Stage-2 runs + aggregator | `int` | `0` | `0 .. K-1` (`K = 5`) | Outer fold whose test block `B_k` is locked out of the study. |
| `split_seed` | Manifest generator (verified on load in Stage-2 repeat mode) | `int` | `42` | integer | Outer partition seed (`ADR-001` I2); repeat-mode `run_pretrain.py` aborts if `split_seed` disagrees with `manifest['split_seed']`. |
| `split_stratify` | Manifest generator (verified on load in Stage-2 repeat mode) | `str` | `'sex'` | `'sex'` \| `'none'` | Stratification strategy; `'sex'` required for population-representative `ADR-019` studies; repeat-mode `run_pretrain.py` aborts if `split_stratify` disagrees with `manifest['split_stratify']`. |
| `val_seed` | Manifest generator only (forbidden in Stage-2 repeat runs) | `int` | `None` (`= split_seed`) | integer | Base validation seed $s_{\text{val}}$ for Repeat 0; Repeat $r$ uses $s_{\text{val}} + r \cdot S$. Explicitly passing `--val_seed` alongside `--repeat` aborts (never silently ignored). |
| `eval_freq` | Stage-2 training (`run_pretrain.py`) | `int` | `5` | `>= MIN_EVAL_FREQ` (`>= 3`) in repeat mode (`0` forbidden) | Epochs between deterministic Stage-2 validation passes; `eval_freq == 0` is refused in repeat mode (`I5`). |
| `repeat` | Stage-2 training (`run_pretrain.py`; optional cross-check on `run_eval_recon.py`) | `int` | `None` (off) | `0 .. DEV_REPEATS-1` (`0 .. 4`) | Activates `ADR-019` load-only Stage-2 repeat mode and selects repeat $r$; `None` preserves standard `ADR-001` behavior. |
| `arm_name` | Stage-2 training (`run_pretrain.py`; optional cross-check on `run_eval_recon.py`) | `str` | `None` | required when `repeat` is set; `[A-Za-z0-9][A-Za-z0-9_.-]*` | Names the experimental arm/candidate under `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/`. Explicit `--output_dir` presence is detected before applying any `$OUTPUT_DIR` environment default: if `--output_dir` is omitted from CLI and YAML, `run_pretrain.py` routes automatically to `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/` (ignoring ambient `$OUTPUT_DIR`); if explicitly provided, its `realpath` must lie inside `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/` or abort. |
| `dev_smoke` | Manifest + Stage-2 runs + aggregator (plumbing only) | `bool` | `False` | flag | Writes/reads `repeats_manifest.dev.json`, `repeat<r>/partition.dev.json`, and `report/repeats_comparison.dev.json`; relaxes `subset_applied == False` / `scored == scorable` to `scored ⊆ scorable` with explicit disclosure; never mixed with production manifests. |

*Note:* `DEV_REPEATS = 5` is a protocol constant (mirroring `K = 5` in `ADR-001` §2.1) and has no
runtime CLI override; changing `R` requires a new ADR.

*Study-declared aggregator inputs:* `run_aggregate_repeats.py` receives `--mode`, `--metric`, and
`--metric_direction` from the pre-registered study protocol (`I7`) rather than from `ADR-019`
protocol constants; this ADR fixes only the data identity that makes those inputs meaningful
(identical $V_r$, identical scorable set, identical evaluation configuration). Their defaults and
allowed values are specified in the implementation plan.

### 2.3 Rejected Alternatives

- **Single validation split (`R = 1`):** Only 14 subjects (`10%`) validate each Stage-2 arm;
  single-subject variance frequently exceeds real effect sizes between ablations.
- **3 repeats (`R = 3`):** Covers only $\approx 36.8$ unique subjects on Fold 0 ($\approx 33\%$ of
  $P_0$) and leaves only 2 degrees of freedom for repeat-level variance estimation.
- **Disjoint 10% validation blocks (without replacement across repeats):** Forces negative
  correlation between draws and departs from `ADR-001`'s independent stratified sampling process.
  Independent sex-stratified draws (`R = 5`) keep every repeat identically distributed and
  population-representative while reusing `ADR-001`'s exact `build_plan` primitive.
- **Full 5-fold outer CV for every Stage-2 tuning candidate:** Reads or risks leaking all 5 outer
  folds during development and incurs unnecessary compute on discarded candidates.

---

## 3. Falsifiable Criteria

- **Criterion 1 (Partition, Manifest & Load-Only Conformance):** Automated unit tests verify that
  for `R = 5` on a 139-subject sex-stratified universe (covering both 28-test Fold 0 and 27-test
  Fold 4):
  1. All 5 repeats share the exact same `test` block $B_k$ and matching `test_digest`.
  2. Each repeat satisfies `ADR-001` disjointness and `70/10/20 ± 2 pp` shares with sex proportions
     matching $P_k$ via largest-remainder allocation.
  3. Repeat `r = 0` matches `ADR-001`'s canonical Fold-`k` partition on `plan.digest` and canonical
     payload excluding `writer`.
  4. Re-creating the manifest with the same inputs produces identical canonical payload excluding
     `writer` (identical manifest digest) and recovers cleanly from a partial crash before manifest
     commit; repeat-mode `run_pretrain.py` refuses to create a missing manifest or partition
     record, rejects CLI `--val_seed`, `--eval_freq 0`, or conflicting `--split_seed` /
     `--split_stratify`, and aborts on any digest mismatch.
- **Criterion 2 (Universal Test-Lock, Strict `val` Filtering, Pairing & Isolation Guards):**
  Protocol-layer gates raise `ProtocolError`; CLI `main()` entry points catch `ProtocolError` and
  exit cleanly via `SystemExit` with the diagnostic message. Automated unit tests verify that:
  1. Every Stage-2 role-resolving runner (`run_eval_recon.py --split test|corpus`,
     `run_probe_masking_baselines.py --split test|corpus`, and `run_visualize_pretrain.py --split test|corpus`)
     aborts when pointed at an `ADR-019` sweep or repeat partition (tested both directly on the
     gate for `ProtocolError` and through CLI `main()` for `SystemExit`).
  2. Under `--split val` in `run_eval_recon.py`, `run_probe_masking_baselines.py`, and
     `run_visualize_pretrain.py`, the actual evaluated clip pool satisfies `subjects ⊆ V_r`,
     `subjects ∩ B_k == ∅`, and `subjects ∩ T_r == ∅`, and the partition is verified against
     `repeats_manifest.json` (tampered repeat partitions abort).
  3. Pairing a Stage-2 probe or visualization on repeat `r` with a Stage-2 checkpoint from repeat
     `r' != r` (or missing `partition_digest` under `ADR-019`) aborts before execution starts.
  4. Ambient `$OUTPUT_DIR` is ignored when `--output_dir` is omitted in repeat-mode `run_pretrain.py`;
     an explicitly supplied `--output_dir` or probe `--out` whose `realpath` lies outside
     `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/` aborts.
  5. Passing an `ADR-019` root or resolved local repeat checkpoint to any downstream `--finetune`
     runner (`run_waveform.py`, `run_finetune.py`, `run_au_probe.py` — while permitting non-local
     spec strings like `videomae:k400`) or passing an `ADR-019` root to `run_evaluate_kfold.py`
     (**both** `--exp_root` mode and legacy `--root`/`--run_prefix` mode) is refused.
- **Criterion 3 (Partition-Aggregation Contract & Smoke Pipeline):**
  1. Unit tests verify pure-NumPy isolation of `repeat_aggregate.py`, deterministic repeat
     summaries, paired `Δ_r` under the metric direction declared by the study protocol,
     Nadeau–Bengio `t_corr` computed from realized scored/val subject counts and manifest
     `n_train` (analytical hand-computed references for 28-test, 27-test, and scorable-deficit
     cases), unique-subject-averaged paired bootstrap CI (weight 1 per unique subject), tolerance
     of the legitimate 139-vs-133 clip-surviving gap with explicit `unscored_val_subjects`
     reporting, hard refusal on `subset_applied == True` in production (from either probe
     `--subjects`/`--max_clips` OR training-checkpoint `max_sessions`/`max_entries`/`max_clips`),
     hard refusal on cross-arm `scored_val_subjects` mismatch, refusal on incomplete repeats /
     mismatched digests, and uniform selection-rule enforcement across `stage2_val` arms (`I5`)
     with exemption for `stage2_probe` arms. Non-finite metrics abort the comparison (`I6`), and
     training-loss values are never compared across arms.
  2. A bounded local smoke run (`--dev_smoke`, `--max_sessions`, `--max_clips`) creates
     `repeats_manifest.dev.json` and `repeat{0..4}/partition.dev.json`, runs two tiny Stage-2 arms
     across `r = 0..4` (plus `run_eval_recon.py --split val` discovering `partition.dev.json`),
     and runs `run_aggregate_repeats.py --dev_smoke` to produce a valid
     `repeats_comparison.dev.json` (with `subset_applied: true` disclosed) without error.
- **Acceptance Artifacts:** `code/tests/test_adr019_repeats.py`, `repeats_manifest.json` (or
  `.dev.json` in smoke), per-repeat `partition.json`, per-repeat Stage-2 validation artifacts
  (`metrics.jsonl`+`selection.json`+`masking.json` and/or `recon_val.json`),
  `repeats_comparison.json` (or `.dev.json`), and a pre-registered study protocol
  `code/notes/plan/experiments/exp_<YYYYMMDD>_adr019_<study>.md` before the first HPC sweep (`I7`).

---

## 4. Consequences & Trade-offs

- **Positive:**
  - Reduces Stage-2 validation split sensitivity by expanding expected Fold-0 coverage from `14` to
    `≈54.4` unique subjects (`≈49%` of $P_0$) while keeping every split 100%
    population-representative.
  - Keeping `ADR-019` focused on Stage-2 pre-training development keeps the protocol self-contained:
    this ADR fixes the data, metric definitions stay in `ADR-009`/`ADR-018`, and final `20%`
    held-out test evaluation stays cleanly under `ADR-001`.
  - Zero schema divergence from `ADR-001`'s `partition.json`: Repeat 0 matches canonical Fold `k`'s
    `plan.digest`, and existing `load_plan` / `partition.digest` verification works untouched.
  - Protects Fold 0's test block (`B_0`) across every Stage-2 probe/visualization runner so at
    least one outer fold remains strictly untouched from development through final reporting.
- **Negative / Technical Debt & Accepted Limitations:**
  - **5× Stage-2 development compute per arm (provisional scaling from measured Fold-0 run):**
    `code/notes/eval/baselines/tir_resp/adr017_pretext_fold0.md` records one 150-epoch Fold-0
    Stage-2 pre-training run (4× A100, 13-link `acc_short` chain + 3-link top-up) and one
    zero-shot probe suite (`16:10` wall clock on 1× A100-SXM4-40GB, `2:45–3:53` per condition over
    27 test subjects × 5 mask draws; validation has `≤14` subjects, so proportionally faster per
    repeat). Running `R = 5` repeats scales Stage-2 pre-training compute by $5\times$ per arm, so
    candidate grids should stay compact and pre-registered (`I7`).
  - **Re-training required before downstream use or thesis reporting:** `ADR-019` encoders are
    development-only artifacts (blocked from downstream fine-tuning and 5-fold reporting by `I8`).
    Once `ADR-019` selects a winning Stage-2 configuration, that configuration must be re-trained
    cleanly under `ADR-001` before final `20%` held-out test evaluation, downstream fine-tuning,
    or thesis reporting.
  - **Mild non-nested CV bias on Folds 1–4:** Because `P_0 = B_1 ∪ B_2 ∪ B_3 ∪ B_4`, selecting
    Stage-2 hyperparameters inside `P_0` indirectly exposes Folds 1–4's outer test subjects to
    model selection. This is accepted under `I7` (bounded pre-registered grids + mandatory Fold-0
    vs. Folds 1–4 optimism comparison in any subsequent `ADR-001` 5-fold thesis report).
  - **Directory-tree sweep boundary (accepted limitation):** Because Repeat 0's `partition.json` is
    intentionally `ADR-001`-schema- and digest-identical to canonical Fold `k`, copying a repeat
    `partition.json` outside its `<exp_root>/fold<k>/` sweep tree detaches it from
    `repeats_manifest.json` and disables the location-based role gate. Moving a repeat partition
    outside its sweep directory is out of protocol; `repeats_comparison.json` records resolved
    artifact paths for auditability.

---

## 5. Reproducibility Record

- **Run / Job IDs**: `N/A` — specification proposed prior to implementation.
- **Evidence Artifacts**: `N/A` (pending implementation of `ADR-019-repeated-val-ablation-and-tuning-protocol-plan.md`).
- **Tests / Smoke Checks**: `code/tests/test_notes_adr_governance.py` (governance); `code/tests/test_adr019_repeats.py` (planned).
- **Rollback / Rejection Condition**: Because `--repeat` defaults to `None` (off) on
  `run_pretrain.py`, standard `ADR-001` 5-fold runs are unaffected. If `R = 5` Stage-2 compute
  overhead proves prohibitive in practice, supersede this ADR with a new ADR revising
  `DEV_REPEATS` rather than mutating the constant in place.
