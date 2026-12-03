# Why does the ground-truth RESP waveform have flatlined troughs?

*Plain-English explanation and corpus-wide measurement of the flat troughs in
`code/notes/explanation/figures/stage2_virtual_sensing_waveforms_fold0.png`
(`generate_virtual_sensing_waveforms.py`, Fold-0 test subject `F034`, session
`F034_T7`, `t = 8–16 s`). Everything below was **measured** on 2026-12-03
directly on the raw BP4D+ respiration traces (`/work/projects/l0003511/test`,
139 TIR-ROI universe subjects, 1,384 sessions) under the shipped
`data/resp_preprocess.py` (ADR-003) contract and the official Fold-0 partition
(`split_seed=42`, `split_stratify='sex'`). No model was retrained.*

> **Decision taken (2026-12-03):** Based on the measurements below, **ADR-003 was
> amended to tighten `SAT_MIN_S` from `1.0 s` to `0.5 s`** (`code/data/resp_preprocess.py`,
> `code/notes/design/ADR-003-resp-session-cache-artefact.md`), and the active
> `1000 Hz` `sat9.95-0.5s` respiration cache was rebuilt on `$WORK_SCRATCH/resp_cache`
> (see `code/notes/eval/dataset_inspection/resp/resp_artefact_build.md`).

## The short version

The flat bottoms near `z = -1.0` in the dashed ground-truth RESP curve of
`F034_T7` are **hardware ADC rail saturation (`-10.000 V` clipping)** in the
raw BP4D+ contact belt recording — not a bug in preprocessing, normalisation,
or plotting. They survive the ADR-003 validity filter because the shipped
rail rule rejects only contiguous contacts lasting **`>= 1.0 s`**
(`SAT_MIN_S = 1.0`), whereas `F034_T7` breathes fast (~27.5 bpm) so every
individual trough sits on the `-10 V` rail for **`0.41–0.88 s`** (`< 1.0 s`).

Across the whole corpus, **94.31%** of usable 8 s clips (4 s stride) are
completely rail-free; severe clipping like `F034_T7` (`>= 30%` of the clip at
the rail) affects only **0.12%** of clips (13 / 11,087 corpus-wide; 3 / 1,927
in Fold-0 test). Synthetic sine-like "repair" of clipped troughs in
preprocessing is **not recommended** because it fabricates ground truth; if
filtering is ever tightened in a future ADR-003 lineage, **`SAT_MIN_S = 0.50 s`**
removes 100% of `>= 20%`-clipped clips (and 100% of `>= 10%` clips in Fold-0)
at a 2.67% clip cost while keeping all 135 usable subjects, whereas
**`SAT_MIN_S = 0.30 s`** removes 100% of `>= 10%`-clipped clips corpus-wide at
a 4.28% clip cost (losing 1 subject, `F004`).

---

## 1. Root cause in `F034_T7 (t = 8–16 s)`

Inspecting the raw 1 kHz contact-belt file
`Physiology/F034/T7/Resp_Volts.txt` (`N_src = 22,411` samples, `22.411 s`):

- **Whole session**: `min = -10.000000 V`, `max = -4.801030 V`,
  `mean = -8.2331 V`, `std = 1.5079 V`.
- **Plotted clip (`t = 8–16 s`, samples `8000:16000`)**:
  `min = -10.000000 V`, `max = -4.801030 V`, `mean = -8.4000 V`,
  `std = 1.6341 V`.
- Because the belt carries a large negative DC baseline offset near the
  recorder's `-10 V` lower clamp, every exhalation trough clips flat at
  `-10.000000 V`. After per-clip z-scoring, `-10.000 V` maps to:
  $$z_{\text{rail}} = \frac{-10.000 - (-8.400)}{1.6341} = -0.9792,$$
  which is the flat horizontal floor just above `-1.0` across all four troughs
  in `stage2_virtual_sensing_waveforms_fold0.png`.
- Inside this 8 s clip, **34.4% of samples (`2,755 / 8,000`)** sit within
  `1e-4 V` of `-10.000 V`:

| Trough | Clip time `[s]` | Session time `[s]` | Duration at `-10.000 V` | Duration with `|V| >= 9.95 V` |
|---:|---|---|---:|---:|
| 1 | `0.223–0.995` | `8.223–8.995` | `0.772 s` | `0.792 s` |
| 2 | `2.598–3.009` | `10.598–11.009` | `0.411 s` | `0.427 s` |
| 3 | `4.714–5.581` | `12.714–13.581` | `0.867 s` | `0.883 s` |
| 4 | `6.722–7.427` | `14.722–15.427` | `0.705 s` | `0.723 s` |

---

## 2. Why ADR-003 preprocessing keeps this clip

Under `code/data/resp_preprocess.py` and `code/notes/design/ADR-003-resp-session-cache-artefact.md`,
per-sample validity is decided once on raw volts by three rules:

1. **Event-based rail filter (`SAT_V = 9.95 V`, `SAT_MIN_S = 1.0 s`)**:
   a contiguous stretch of `|V| > 9.95 V` is marked invalid (`CAUSE_SAT`) only
   if it lasts **at least `1.0 s`**. `F034_T7` has 10 rail contacts over its
   22.4 s duration, and the longest is `0.902 s` (`16.887–17.789 s`). Every
   contact is below `1.0 s`, so zero samples trigger `CAUSE_SAT`.
2. **Flatline probe (`FLAT_WINDOW_S = 5.0 s`, `FLAT_PTP_V = 0.3 V`)**:
   every 5 s sliding window covers multiple inhalation peaks rising to `-4.8 V`
   (`~5.2 V` peak-to-peak `>> 0.3 V`), so zero samples trigger `CAUSE_FLAT`.
3. **Minimum contiguous valid run (`MIN_RUN_S = 8.0 s`)**:
   with no holes punched, the entire session forms one valid run
   (`valid_frac = 1.000`, `n_runs = 1`, `mask[800:1600].all() == True`).

*(Historical contrast: under the legacy raw-path filter `--rail_touch_v 9.9`,
which rejected any clip containing even one sample with `|V| >= 9.9 V`,
`F034_T7` had 7 rail-touching clips and was skipped entirely. ADR-003
intentionally relaxed rail rejection to `>= 1.0 s` events so brief grazes
would not discard usable subjects such as `F004`.)*

---

## 3. Corpus-wide & Fold-0 prevalence measurement

Measured over all **1,384 TIR-ROI sessions (139 subjects)** using the exact
ADR-003 grid (`fs_in = 1000 Hz`, `fs_out = 100 Hz`) and `data/resp_window.py`
usability predicate (`mask[s:s+n].all()`), before TIR landmark-sentinel and
head-sway gates:

### 3.1 Clip-level prevalence (8 s clips)

| Scope | Total usable clips | **Rail-free (`0%`)** | **Any rail (`> 0%`)** | `>= 5%` (`>= 0.4 s`) | `>= 10%` (`>= 0.8 s`) | `>= 20%` (`>= 1.6 s`) | `>= 30%` (`>= 2.4 s`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Whole corpus (4 s stride, Stage-2)** | 11,087 | **10,456 (94.31%)** | **631 (5.69%)** | 414 (3.73%) | 199 (1.79%) | 52 (0.47%) | **13 (0.12%)** |
| **Whole corpus (2 s stride, Stage-3)** | 21,557 | **20,350 (94.40%)** | **1,207 (5.60%)** | 778 (3.61%) | 378 (1.75%) | 88 (0.41%) | **20 (0.09%)** |
| **Fold-0 test (4 s stride)** | 1,927 | **1,772 (91.96%)** | **155 (8.04%)** | 99 (5.14%) | 43 (2.23%) | 12 (0.62%) | **3 (0.16%)** |
| **Fold-0 test (2 s stride)** | 3,733 | **3,446 (92.31%)** | **287 (7.69%)** | 181 (4.85%) | 77 (2.06%) | 21 (0.56%) | **5 (0.13%)** |

### 3.2 Structural properties (4 s stride)

- **100% negative-rail (`-10 V`)**: all `631 / 631` clipped clips (and all
  `1,207 / 1,207` at 2 s stride) touch the negative `-10 V` rail only; **0**
  touch `+10 V`.
- **Severity among clipped clips**: median rail fraction = **6.5%** (~0.52 s),
  p75 = **11.5%**, p90 = **18.5%**, max = **41.0%**.
- **`F034_T7 (t = 8–16 s)` at `34.4%` is an extreme outlier**: 1 of only **3**
  clips (`0.16%`) in Fold-0 test and **13** (`0.12%`) corpus-wide with
  `>= 30%` rail saturation.
- **Session and subject concentration**:
  - Sessions: `199 / 1,223` usable sessions (`16.3%`) have `>= 1` clipped
    clip; `83` (`6.8%`) have `>= 1` clip with `>= 10%` rail.
  - Subjects: `59 / 135` usable subjects (`43.7%`) have `>= 1` clipped clip;
    the top 15 subjects account for **55.0%** of all clipped clips (led by
    `F017` 38/56, `F077` 37/70, `F045` 33/87, `F001` 28/73).
  - Fold-0 test (`28` subjects): **15 / 28 subjects are 100% rail-free**
    (`F003`, `F005`, `F019`, `F027`, `F028`, `F030`, `F041`, `F057`, `F062`,
    `F064`, `M012`, `M016`, `M026`, `M038`, `M058`); the highest Fold-0 rail
    shares are in `F001` (28/73), `F025` (21/73), `F053` (15/108), `F034`
    (14/87), `M003` (10/25), and `M005` (10/33).
- **By task distortion tier (ADR-010, 4 s stride)**:
  - `low` (`T2, T3, T5`): `129 / 3,286` (`3.93%`) any rail; `48` (`1.46%`) `>= 10%`.
  - `moderate` (`T1, T4`): `98 / 1,022` (`9.59%`) any rail; `26` (`2.54%`) `>= 10%`.
  - `high` (`T6–T10`): `404 / 6,779` (`5.96%`) any rail; `125` (`1.84%`) `>= 10%`.

---

## 4. Why not repair clipped troughs into a sine wave in preprocessing?

Bounded declipping (constrained cubic Hermite splines, Papoulis–Gerchberg /
POCS band-limited projection, or local harmonic fitting constrained to
`x(t) <= -10 V`) is technically straightforward, **but modifying ground-truth
RESP waveforms in the session cache is methodologically unsound**:

1. **Unidentifiable physiology (label fabrication)**: human respiration is not
   purely sinusoidal — real exhalations frequently include a genuine
   end-expiratory pause (a natural flat bottom). Once the belt saturates at
   `-10 V`, a deep trough and a real pause are indistinguishable. Under
   ADR-003 invariant **I8** (training labels and evaluation references share
   one artefact), synthetic declipping would score test models against
   invented ground truth.
2. **Clip-wide z-score distortion**: because every clip is z-scored before
   loss and metric computation, synthesizing a deeper trough alters the clip's
   `mean` and `std`, shifting every **unclipped** sample in the same 8 s clip.
3. **Lineage break (ADR-003 I9)** with negligible upside: `94.3%` of clips are
   already rail-free, and severe clipping (`>= 30%`) is `0.12%` of the corpus.

If training-time handling of clipped troughs were ever needed without dropping
clips, **masking saturated samples (`|V| > 9.95 V`) in the training loss** is
strictly more principled than inventing target values.

---

## 5. Exact sensitivity sweep on `SAT_MIN_S` (`1.00 s` → `0.30 s`)

Lowering `SAT_MIN_S` in `validity_mask` drops slightly more clips than a
clip-local rail-duration count predicts, because a rail event lasting
`>= SAT_MIN_S` that straddles a clip boundary invalidates **both** adjacent
clips once it becomes a session-level hole (for `0.30 s` at 4 s stride: 474
exact drops vs. 453 clip-local).

Full exact simulation (`validity_mask` + `_resolve_runs` with `MIN_RUN_S = 8.0 s`,
1,384 sessions):

| `SAT_MIN_S` | Corpus `valid_frac` | Usable sessions (4 s) | Usable subjects (4 s) | 4 s clips dropped (of 11,087) | 2 s clips dropped (of 21,557) | Fold-0 4 s dropped (of 1,927) | Surviving `>= 20%` rail | Surviving `>= 15%` rail | Surviving `>= 10%` rail | Worst surviving clip |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `1.00 s` *(shipped)* | 85.35% | 1,223 | 135 | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 52 | — | 199 (1.79%) | 41.0% |
| **`0.50 s`** | **83.53%** | **1,196 (`-27`)** | **135 (all kept)** | **296 (2.67%)** | **562 (2.61%)** | **75 (3.89%)** | **0 (100% gone)** | **1** (`15.0%`) | **11 (0.10%)** | **15.0%** |
| `0.45 s` | — | — | 134 (`F004` lost) | 346 (3.12%) | 660 (3.06%) | — | 0 | 0 | 4 (0.04%) | 13.3% |
| `0.40 s` | — | — | 134 (`F004` lost) | 391 (3.53%) | 741 (3.44%) | — | 0 | 0 | 1 (0.01%) | 11.7% |
| `0.35 s` | — | — | 134 (`F004` lost) | 443 (4.00%) | 839 (3.89%) | — | 0 | 0 | 1 (0.01%) | 11.7% |
| **`0.30 s`** | **82.52%** | **1,184 (`-39`)** | **134 (`F004` lost)** | **474 (4.28%)** | **893 (4.14%)** | **110 (5.71%)** | **0** | **0** | **0 (100% gone)** | **8.3%** |

### Why `0.50 s` still leaves 11 clips at `10–15%` rail

An 8 s clip spans 3–4 breath cycles, so multiple `< 0.50 s` grazes accumulate
across troughs:

- Worst surviving clip at `0.50 s`: `M044_T1 (t = 4 s)` — `15.0%` total across
  3 events (`[0.453, 0.273, 0.477] s`).
- Remaining 10 clips (`10.1–13.3%`): `M023_T1@0s` (`13.3%`, 4 events),
  `M041_T1@0s` (`11.7%`, 12 brief touches, max `0.324 s`), `F038_T6@16s`
  (`11.0%`), `F033_T9@32s` (`10.9%`), `F017_T9@56s` (`10.7%`), `F081_T2@12s`
  (`10.3%`), `M033_T9@88s` & `@92s` (`10.3%`), `F017_T9@72s` (`10.2%`), and
  `F004_T5@28s` (`10.1%`).
- **None of these 11 clips belong to Fold-0 test**, so `SAT_MIN_S = 0.50 s`
  already leaves 0 clips `>= 10%` rail in Fold-0 while preserving all 135
  subjects (including `F004`).

---

## 6. Decision taken (2026-12-03) & ADR-003 lineage rules

1. **Adopted threshold: `SAT_MIN_S = 0.50 s`** (amended in
   `code/data/resp_preprocess.py`, `code/notes/design/ADR-003-resp-session-cache-artefact.md`,
   `code/notes/plan/features/ADR-003-resp-session-cache-plan.md`, unit tests,
   and `code/notes/spec/01_data_pipeline.md`).
2. **Lineage boundary (ADR-003 I9)**: `sat_min_s` is part of the respiration
   artefact identity hash (`respgrid_src1000_fs<out>_sat9.95-0.5s_...`), and new
   holes split runs and alter per-run mean subtraction. Rebuilding creates new
   keyed directories alongside the previous `sat9.95-1s` cache without
   overwriting it; existing checkpoints trained on the `sat9.95-1s` lineage
   remain on the old lineage, and any new comparative runs must be trained on
   the `sat9.95-0.5s` lineage (see `code/notes/eval/dataset_inspection/resp/resp_artefact_build.md`
   for the exact built cache keys and accounting).
3. **Qualitative figures (`generate_virtual_sensing_waveforms.py`)**: under the
   new `0.50 s` lineage, `F034_T7 (t = 8–16 s)` is rejected (three of its four
   troughs exceed `0.50 s`); any pre-amendment figure showing `F034_T7` reflects
   the prior `1.0 s` lineage.
