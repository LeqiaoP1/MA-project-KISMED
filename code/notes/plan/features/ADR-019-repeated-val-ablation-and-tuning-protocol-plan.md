# ADR-019 — Single-Fold 5-Repeat Independent Stratified Validation Protocol (Stage-2 Pre-Training): Implementation Plan

**Status:** Implemented (Pending Eval) — Phase 1–4 code landed; the first full
HPC 5-repeat Stage-2 study is what promotes `ADR-019` to `Accepted`.
**Companion ADR:** [`ADR-019-repeated-val-ablation-and-tuning-protocol.md`](../../design/ADR-019-repeated-val-ablation-and-tuning-protocol.md) (companion to `ADR-001`, `ADR-009`, `ADR-018`; **Stage-2 pre-training only**)
**Scope:** `code/protocol/`, `code/runners/`, `code/evaluation/`, `code/scripts/hpc/`, and `code/tests/test_adr019_repeats.py`.

---

## 1. TL;DR

`ADR-019` layers a **Stage-2-only 5-repeat independent sex-stratified `train`/`val` protocol for
model-development ablations and hyperparameter tuning** inside a single locked outer fold (default
Fold 0) directly atop `ADR-001`'s `FoldPlan` / `build_plan` primitives. All development decisions
use the `10%` validation subsets ($V_0, \dots, V_4$), keeping the `20%` held-out test subjects
($B_k$) strictly locked for **final Stage-2 performance evaluation** under `ADR-001`:

1. Generate and freeze 5 `ADR-001`-schema `partition.json` records first, then one write-once
   `repeats_manifest.json` (`adr: "ADR-019"`, `stage: "stage2"`, `report_poolable: false`) last as
   the commit marker under `<dev_root>/fold<k>/` via `run_partition.py --emit_repeats`.
2. Run every Stage-2 pre-training ablation arm or hyperparameter candidate in **load-only** repeat
   mode (`run_pretrain.py --repeat {0..4} --arm_name <arm>`, `eval_freq > 0`), enforcing manifest
   verification across **all** Stage-2 runners (`I3`), strict checkpoint-to-partition digest
   pairing for Stage-2 probes/visualizers (`I4`), universal `test`/`corpus` blocking + explicit
   `V_r` filtering for `--split val` (`I1`), per-arm output containment under `stage2/` (`I8`),
   realized validation subject count logging, and hard
   refusal in downstream `--finetune` consumers (`run_waveform.py`, `run_finetune.py`,
   `run_au_probe.py`, after resolving encoder specs) and `run_evaluate_kfold.py` (both
   `--exp_root` and legacy `--root` modes, `I8`).
3. Aggregate **one fixed validation metric** — declared in the pre-registered study protocol
   before the sweep, together with its direction — across all 5 repeats (`stage2_probe` zero-shot
   `resp` `recon_val.json` or `stage2_val` `metrics.jsonl`) with a pure-NumPy overlap-aware
   aggregator enforcing identical scored data and evaluation configuration across arms, finite
   per-subject metrics, full pre-filter scorable-subject parity, `mean ± SD`, per-repeat paired
   $\Delta_r$ and win count, co-primary unique-subject-averaged paired bootstrap CI
   (`stage2_probe`), and approximate Nadeau–Bengio corrected paired $t_{\text{corr}}$ using
   realized counts. Metric definitions stay in `ADR-009`/`ADR-018`; the aggregator never compares
   training-loss (`criterion_value`) values across arms.

```bash
# Planned CLI workflow (from code/)
# 1. Materialize 5 repeat partitions first, then repeats_manifest.json last (idempotent/resumable)
python runners/run_partition.py --exp_root ../output/dev_repeats/exp_name \
    --fold 0 --emit_repeats --data_set tir_roi --raw_root $RAW_DATA_PATH

# 2. Stage-2 pre-training for repeat 0 (load-only; auto-routes output_dir to .../arms/baseline/repeat0/stage2/)
torchrun --nproc_per_node=4 runners/run_pretrain.py -c configs/pretrain/<cfg>.yaml \
    --exp_root ../output/dev_repeats/exp_name --fold 0 --repeat 0 \
    --arm_name baseline

# 3. Stage-2 zero-shot resp validation probe (must pass --split val; verifies checkpoint digest == plan digest;
#    defaults --out to .../arms/baseline/repeat0/stage2/recon_val.json)
python runners/run_eval_recon.py \
    --checkpoint ../output/dev_repeats/exp_name/fold0/arms/baseline/repeat0/stage2/checkpoints/checkpoint-0149.pth \
    --split val --seed 0 --repeats 5 \
    --out ../output/dev_repeats/exp_name/fold0/arms/baseline/repeat0/stage2/recon_val.json

# 4. Aggregate across all 5 repeats for all compared Stage-2 arms
python runners/run_aggregate_repeats.py \
    --exp_root ../output/dev_repeats/exp_name --fold 0 \
    --mode stage2_probe --metric r_masked \
    --baseline baseline --arms arm_a,arm_b
```

---

## 2. Target Directory Layout & Aggregator Input Contract

```text
<dev_root>/fold<k>/
├── repeats_manifest.json              # write-once ADR-019 commit marker (adr: "ADR-019", stage: "stage2", report_poolable: false, test_digest, 5 digests)
│                                      # (or repeats_manifest.dev.json under --dev_smoke)
├── repeat0/partition.json             # ADR-001 schema; val_seed = split_seed + 0 * S (same digest as ADR-001 Fold k)
├── repeat1/partition.json             # ADR-001 schema; val_seed = split_seed + 1 * S
├── repeat2/partition.json             # ADR-001 schema; val_seed = split_seed + 2 * S
├── repeat3/partition.json             # ADR-001 schema; val_seed = split_seed + 3 * S
├── repeat4/partition.json             # ADR-001 schema; val_seed = split_seed + 4 * S
│                                      # (each is partition.dev.json under --dev_smoke)
├── arms/
│   ├── <arm_name>/
│   │   ├── repeat0/stage2/            # checkpoints/, masking.json, metrics.jsonl, selection.json, recon_val.json
│   │   ├── ...
│   │   └── repeat4/stage2/
└── report/
    └── repeats_comparison.json        # sweep-level report (adr: "ADR-019", stage: "stage2", report_poolable: false; .dev.json under --dev_smoke)
```

### 2.1 Aggregator Input Contract (`run_aggregate_repeats.py --mode ...`)

Every per-repeat artifact consumed by `run_aggregate_repeats.py` lives under
`<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/` with pinned key shapes matching the live
Stage-2 runners:

| `--mode` | Expected Path(s) | Required Provenance Keys | Exact Key Mapping & Direction | `I5` / `I6` Parity, Finite & Coverage Checks |
|---|---|---|---|---|
| `stage2_probe` (`resp` stream) | `stage2/recon_val.json` (or `--probe_name <file>.json` inside `stage2/`) | `split == 'val'`, `fold`, `repeat`, `arm_name`, `partition_digest`, `checkpoint_partition_digest` (`== partition_digest`), `checkpoint`, nuisance keys (`seed`, `repeats`, `pretext_band`, `target_norm`, `input_size`, `data_set`, `probe_subjects`, `probe_max_clips`, `data_max_sessions`, `data_max_entries`, `data_max_clips`, `subset_applied`), probe-target keys (`resp_probe`, `kept_resp`, `exempt_budget`, `pin_single_carrier`), arm attributes `masking` and `streams` (`model.streams`), pre-filter `scorable_val_subjects`, `scored_val_subjects`, `val_scorable_count`, `unscored_val_subjects`, existing `subject_aggregate`, plus normalized top-level `per_subject: {subject: {metric: float}}` | Respiration-stream masked-reconstruction metrics (`run_eval_recon.py::score_batch`): `m_{r,u}(a) = per_subject[u][metric]` (populated from `subject_aggregate['per_subject']`'s `median_<metric>` rows) and **`M_r(a) = median_u(m_{r,u}(a))`** (cross-checked against `subject_aggregate[f'{metric}_median']['median']` when present). Direction defaults (`r_masked`/`r_full`/`mse`/`mae`/`rmse` are `run_eval_recon.py` probe metrics; `var_hat`/`peak_err_bpm` are `ADR-008` §3.2 Mode-1 diagnostics; a contradicting `--metric_direction` aborts): `r_masked`, `r_full`, `var_hat` $\to$ `higher`; `mse`, `mae`, `rmse`, `peak_err_bpm` $\to$ `lower`. Co-primary unique-subject paired bootstrap CI runs over `per_subject`. | `selection.json` exempted; enforced: `checkpoint_partition_digest == partition_digest == manifest.repeats[r].digest`; identical nuisance keys **and probe-target keys** across arms; `masking` must match only across arms with identical `streams` (`run_eval_recon.py::pin_masking` derives counts from `model.streams`, so stream-count/architecture ablations differ by construction); **production** (`not dev_smoke`): `subset_applied == False` AND `set(per_subject) == set(scored_val_subjects) == set(scorable_val_subjects) <= set(plan.roles['val'])`; **`--dev_smoke`**: `set(per_subject) == set(scored_val_subjects) <= set(scorable_val_subjects) <= set(plan.roles['val'])` with `subset_applied` & caps disclosed; identical `scored_val_subjects` across arms within repeat `r`; **all `m_{r,u}(a)` strictly finite** (`np.isfinite`, aborting with offending `(arm, repeat, subject)` tuples on any `NaN`/`Inf`). |
| `stage2_val` | `stage2/{metrics.jsonl, selection.json, masking.json}` | Path-derived `(arm_name, repeat)` + `selection.json`: `rule`, `selected_epoch`, `partition_digest`; `metrics.jsonl` line at `selected_epoch`: `role_digest == partition_digest`, `counts.{clips,subjects,val_subjects_realized}`, `pinned`, `seed`; `masking.json`: `policy` | Repeat-level scalar from the `selected_epoch` record of `metrics.jsonl` via `--metric components.<key>` (an objective-independent, unweighted component). `criterion_value` is **rejected**: it is scaled by `loss_weights` and remains the ADR-001/018 training/selection scalar, not an ADR-019 comparator. Direction: `components.mse_<stream>` $\to$ `lower`; any other `components.*` requires explicit `--metric_direction higher\|lower`. Per-subject `m_{r,u}(a)` is `N/A` (`unique_subject_bootstrap: null`). | Enforced: identical `selection.json['rule']`, `eval_freq > 0`, identical `counts.clips` and `counts.val_subjects_realized` (and `n_val_clips` where present), and identical `masking.json['policy']` + `metrics.jsonl['pinned']` + `seed` across arms (aborting for masking-policy ablations and directing the operator to `stage2_probe`, whose pinned probe is the comparator for masking/stream ablations). |

- **Probe identity, pre-filter scorable set, dataset-cap detection & `--out` contract (`run_eval_recon.py`):**
  - When `find_repeats_manifest(checkpoint)` finds an `ADR-019` manifest, `parse_repeat_arm_from_path`
    decomposes the `realpath` relative to `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/...`
    (aborting if outside; optionally cross-checked against explicit `--repeat`/`--arm_name`).
  - `scorable_val_subjects` is computed from the full repeat-`r` validation dataset (`V_r ∩
    full_val_dataset_subjects`) **before** any `--subjects` or `--max_clips` narrowing.
  - `subset_applied` is `True` whenever **any** probe or training-checkpoint cap is active:
    `bool(str(a.subjects or '').strip() or int(a.max_clips or 0) > 0 or getattr(data_cargs, 'max_sessions', None) or getattr(data_cargs, 'max_entries', None) or getattr(data_cargs, 'max_clips', None))`.
  - `--out` defaults to `<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/recon_val.json` (if
    explicitly passed, its `realpath` must lie inside `<arm_dir>/repeat<r>/stage2/`), and writes
    all §2.1 provenance keys + top-level `per_subject`, plus existing `subject_aggregate` and
    `per_clip` unchanged.

---

## 3. Module Map (Planned)

| File | Responsibility | Status |
|---|---|---|
| `code/protocol/constants.py` | Add `DEV_REPEATS: int = 5`, `DEFAULT_VAL_SEED_STRIDE: int = 1000`, `SCHEMA_REPEATS_MANIFEST: str = 'adr-019/repeats_manifest/1'`, `SCHEMA_REPEATS_COMPARISON: str = 'adr-019/comparison/1'`, and `PROBE_METRIC_DIRECTIONS` (`{'r_masked': 'higher', 'r_full': 'higher', 'var_hat': 'higher', 'mse': 'lower', 'mae': 'lower', 'rmse': 'lower', 'peak_err_bpm': 'lower'}`). | Implemented |
| `code/protocol/repeats.py` | `test_role_digest(subjects)` (`sha256(canonical_json(sorted(subjects)))`), `val_seed_for_repeat(base_val_seed, repeat, stride)`, `repeats_manifest_path(exp_root, fold, dev_smoke=False)`, `repeat_partition_path(exp_root, fold, repeat, dev_smoke=False)`, `discover_partition_path(run_dir)` (resolves the governing logical directory — repeat dir `<exp_root>/fold<k>/repeat<r>/` when inside `arms/<arm>/repeat<r>/`, else `<fold_dir>/` — checks `partition.json` then `partition.dev.json`, and aborts naming both paths only if both exist in that **same** governing directory; likewise aborts if both `repeats_manifest.json` and `repeats_manifest.dev.json` exist in `<exp_root>/fold<k>/`), `repeat_arm_stage2_dir(exp_root, fold, arm_name, repeat)`, `parse_repeat_arm_from_path(path, manifest_path)` (`realpath` decomposition), `assert_output_dir_contained(...)`, `build_repeat_plans(...)`, `to_manifest(...)`, `save_repeats_manifest(...)` (atomic single-file write-once comparing canonical payload excluding `writer`), `load_repeats_manifest(...)`, `verify_repeat_plan(manifest, repeat, plan, *, expected_split_seed=None, expected_split_stratify=None)`, `load_repeat_plan(...)` (pure load-only, never creates; checks CLI seed/stratifier against manifest and refuses `val_seed`), `verify_checkpoint_partition(ckpt_args, plan, *, strict_missing=True)` (enforces `ckpt.partition_digest == plan.digest`), `find_repeats_manifest(path)`, `assert_role_allowed_under_repeats(path, role)` (shared gate raising `ProtocolError` if `role in ('test', 'corpus')`), `assert_not_adr019_downstream(local_path)` (shared refusal guard for resolved local filesystem paths in downstream `--finetune` consumers), and `load_plan_checked(partition_path, role)` (runs role gate + routes through `load_repeat_plan` whenever a manifest governs `partition_path`). | Implemented |
| `code/protocol/__init__.py` | Re-export new constants and `repeats.py` helpers. | Implemented |
| `code/runners/run_partition.py` | Add `--emit_repeats` (boolean) and `--val_seed_stride` (default `1000`, `>= K`) **only here**. Materialization order: write all 5 `repeat<r>/partition[.dev].json` files first via `save_plan`, then write `repeats_manifest[.dev].json` last as the commit marker (idempotent/resumable on partial crash). | Implemented |
| `code/runners/_common.py` | Add dedicated `add_repeat_args(parser)` declaring `--repeat` (`None` default) and `--arm_name` (`None` default) — called **only** by `run_pretrain.py` (**no `--val_seed_stride` on training runners**). Detect explicit `--output_dir` presence from CLI/YAML before applying `env_or('OUTPUT_DIR', ...)` so ambient `$OUTPUT_DIR` (`env_local.sh`) is ignored in repeat mode. In `load_or_create_plan`, read `getattr(args, 'repeat', None)` / `getattr(args, 'arm_name', None)` safely so callers without `add_repeat_args` never raise `AttributeError`; when repeat is set: refuse explicit `--val_seed` and `--eval_freq 0`, dispatch strictly to `load_repeat_plan(...)` verifying `args.split_seed`/`args.split_stratify` against `manifest` (never calling `build_plan`/`save_plan`), and translate `ProtocolError` to `SystemExit`. Add `resolve_repeat_stage2_output_dir(args)` enforcing `--arm_name` and `assert_output_dir_contained(...)`. | Implemented |
| `code/runners/run_pretrain.py` | Call `add_repeat_args(parser)`, `resolve_repeat_stage2_output_dir(args)` when `--repeat` is set, refuse `eval_freq == 0` in repeat mode, and catch `ProtocolError` $\to$ `SystemExit`. In `make_eval_record` `counts`, also record `val_subjects_realized` (unique subjects present in `dataset_val.entries`). | Implemented |
| `code/runners/run_visualize_pretrain.py` | Generalize `_held_out_subjects(cargs, partition_path=None)` into `role_subjects(cargs, partition_path=None, role='test')` (retaining `_held_out_subjects` as a `role='test'` wrapper) calling `load_plan_checked(partition_path, role)` **and** `verify_checkpoint_partition(cargs, plan, strict_missing=in_repeat_mode)`. Add `'val'` to `--split choices=('val', 'test', 'corpus')`; use `discover_partition_path` (supporting `partition.json` and `partition.dev.json` fallback); change `if args.split == 'test':` to `if args.split in ('val', 'test'):` so `--split val` filters `pool` strictly to `plan.roles['val']`. | Implemented |
| `code/runners/run_eval_recon.py` | Import `role_subjects`; add `'val'` to `--split choices=('val', 'test', 'corpus')` plus optional `--repeat`/`--arm_name` cross-check flags; use `discover_partition_path` and derive `(arm_name, repeat)` via `parse_repeat_arm_from_path`; change `if a.split == 'test':` to `if a.split in ('val', 'test'):` calling `role_subjects(..., role=a.split)`. Compute pre-filter `scorable_val_subjects`, set `subset_applied` from both probe (`--subjects`, `--max_clips`) and training-checkpoint (`max_sessions`, `max_entries`, `max_clips`) caps, and record all §2.1 nuisance keys, probe-target keys (`resp_probe`, `kept_resp`, `exempt_budget`, `pin_single_carrier`), `masking`, `streams`, and top-level `per_subject` into `--out` (defaulting to `<arm_dir>/repeat<r>/stage2/recon_val.json` with containment inside `stage2/`). | Implemented |
| `code/runners/run_probe_masking_baselines.py` | Route partition loading through `load_plan_checked(a.partition, a.split)` **and** `verify_checkpoint_partition(cargs, plan, strict_missing=in_repeat_mode)` so `--split test`/`corpus`, tampered repeat partitions, and checkpoint↔partition mismatches abort. | Implemented |
| `code/runners/run_waveform.py`, `code/runners/run_finetune.py`, `code/runners/run_au_probe.py` | Minimal `I8` isolation guard: resolve `--finetune` via `resolve_encoder_weights` **first**, skip non-local hub/spec strings (e.g., `videomae:k400`), and call `assert_not_adr019_downstream(...)` on the resolved local checkpoint path (plus `--exp_root`/fold dir where applicable), aborting via `SystemExit`. | Implemented |
| `code/runners/run_evaluate_kfold.py` | Gate rejecting any `ADR-019` manifest or non-poolable marker (`repeats_manifest*.json`, `report_poolable: false`, `adr == 'ADR-019'`) in **both** `--exp_root` mode AND legacy `--root`/`--run_prefix` mode (scanning `--root` and every resolved fold directory's ancestors via `find_repeats_manifest`). | Implemented |
| `code/evaluation/repeat_aggregate.py` | Strictly **pure-NumPy** (imports only `numpy` + stdlib; zero `runners`/`data`/`torch` imports). Accepts plain dicts (`arm_repeat_metrics`, optional `arm_repeat_subject_metrics`, `metric_direction`, realized `val_counts` + manifest `train_counts`, `unscored_val_subjects`), asserts all input metrics are strictly finite (`np.isfinite`), and computes: repeat-level `mean`/`SD`/`median`/`min`/`max`/per-repeat vector, sign-aligned paired `Δ_r` and win count `W / 5`, co-primary sign-aligned unique-subject-averaged paired bootstrap CI (weight 1 per unique subject, `n_unique_subjects`, overlap counts), and approximate Nadeau–Bengio `t_corr` (`df = 4`, using realized `n_val_r / n_train_r`). | Implemented |
| `code/runners/run_aggregate_repeats.py` | CLI runner (`--exp_root`, `--fold`, `--mode {stage2_probe,stage2_val}`, `--metric`, `--metric_direction {auto,higher,lower}`, `--baseline`, `--arms`, `--probe_name`, `--dev_smoke`). Handles all I/O, resolves direction (`auto` applies known-key defaults and refuses unknown `components.*`; a contradicting override aborts), verifies all 5 repeat digests + checkpoint digests + `stage2_val` evaluation-configuration parity (`masking.json['policy']`/`pinned`/`seed`/`counts.clips`/`counts.val_subjects_realized`) + `stage2_probe` nuisance-key & probe-target parity + stream-aware `masking` check + finite per-subject check + prod vs. `--dev_smoke` coverage invariant + cross-arm `scored_val_subjects` parity, calls pure-NumPy `repeat_aggregate.py`, records resolved `metric_direction`, `unscored_val_subjects`, `subset_applied` (when `--dev_smoke`), and resolved artifact paths, and writes `<exp_root>/fold<k>/report/repeats_comparison[.dev].json` (`adr: "ADR-019"`, `stage: "stage2"`, `report_poolable: false`). | Implemented |
| `code/scripts/hpc/submit_repeats.sbatch` | Slurm array job (`#SBATCH --array=0-4`) running one Stage-2 arm across all 5 repeats against a pre-materialized `repeats_manifest.json` (plus optional bash convenience wrapper `submit_repeats.sh` and optional post-training `run_eval_recon.py --split val` probe step). | Implemented |
| `code/tests/test_adr019_repeats.py` | Unit tests covering Criteria 1–3 and all software-enforceable invariants (`I1`–`I6`, `I8`). | Implemented |

---

## 4. Build & Verification Phases

### Phase 1 — Protocol Primitives (`code/protocol/`)
- Add `DEV_REPEATS = 5`, `DEFAULT_VAL_SEED_STRIDE = 1000`, `SCHEMA_REPEATS_MANIFEST`,
  `SCHEMA_REPEATS_COMPARISON`, and `PROBE_METRIC_DIRECTIONS` to `code/protocol/constants.py`.
- Implement `code/protocol/repeats.py`:
  - `test_role_digest(subjects)`, `val_seed_for_repeat`, `repeats_manifest_path`,
    `repeat_partition_path` (supporting `dev_smoke`), `discover_partition_path` (same-governing-directory
    `partition.json` → `partition.dev.json` fallback + same-directory dual-file refusal),
    `repeat_arm_stage2_dir`, `parse_repeat_arm_from_path`, `assert_output_dir_contained`
    (`os.path.realpath`).
  - `build_repeat_plans`, `to_manifest` (`adr: "ADR-019"`, `stage: "stage2"`,
    `report_poolable: false`), `save_repeats_manifest` (canonical comparison excluding `writer`),
    `load_repeats_manifest`, `verify_repeat_plan`, `load_repeat_plan` (pure load-only; checks CLI
    `split_seed`/`split_stratify` against manifest).
  - `verify_checkpoint_partition(ckpt_args, plan, *, strict_missing=True)` (enforces
    `ckpt.partition_digest == plan.digest`, aborting on missing digest under `ADR-019`).
  - `assert_role_allowed_under_repeats(path, role)`, `assert_not_adr019_downstream(local_path)`,
    and `load_plan_checked(partition_path, role)`.
- **Gate:** Unit tests for `I1`–`I4` (139-subject universe for 28-test Fold 0 and 27-test Fold 4;
  Repeat 0 matching canonical `ADR-001` `plan.digest` and canonical payload excluding `writer`;
  idempotent crash recovery before manifest commit; load-only refusal; checkpoint-digest mismatch
  refusal; `discover_partition_path` `.dev.json` fallback, same-directory dual-file refusal, and
  immunity to stray unrelated fold-level records; `parse_repeat_arm_from_path` over symlinks).

### Phase 2 — Stage-2 Runner Plumbing, Universal Test Lock, `val` Role Filtering & Isolation Guards (`code/runners/`)
- Extend `run_partition.py` with `--emit_repeats` and `--val_seed_stride`, writing all 5
  `repeat<r>/partition[.dev].json` files first and `repeats_manifest[.dev].json` last.
- Extend `_common.py`:
  - Add `add_repeat_args(parser)` (`--repeat`, `--arm_name`; no `--val_seed_stride`), wired into
    `run_pretrain.py` only.
  - Track explicit `--output_dir` presence before applying `env_or('OUTPUT_DIR', ...)` so ambient
    `$OUTPUT_DIR` is ignored in repeat mode.
  - In `load_or_create_plan`, access `getattr(args, 'repeat', None)` / `getattr(args, 'arm_name', None)`
    safely; when repeat is set, reject explicit `--val_seed` and `--eval_freq 0`, verify
    `args.split_seed`/`args.split_stratify` against `manifest`, and dispatch strictly to
    `load_repeat_plan(...)`.
  - Catch `ProtocolError` at CLI `main()` boundaries and re-raise `SystemExit` with the message.
- Update `run_pretrain.py`:
  - Wire `add_repeat_args`, `resolve_repeat_stage2_output_dir`, and `eval_freq > 0` enforcement.
  - Record `counts['val_subjects_realized']` (unique subjects in `dataset_val.entries`) in
    `metrics.jsonl`.
- Wire `load_plan_checked` + `verify_checkpoint_partition` + `discover_partition_path` + explicit
  `val` subject filtering into all three Stage-2 eval/viz runners:
  1. `run_visualize_pretrain.py`: `role_subjects(..., role)` + `if args.split in ('val', 'test'):`
     filtering `pool` strictly to `plan.roles[args.split]`.
  2. `run_eval_recon.py`: `role_subjects(..., role)` + `if a.split in ('val', 'test'):` filtering
     dataset clips strictly to `plan.roles[a.split]` + `parse_repeat_arm_from_path` + pre-filter
     `scorable_val_subjects` + `subset_applied` covering both probe AND training-checkpoint caps +
     optional `--repeat`/`--arm_name` cross-check + default `--out` inside `stage2/recon_val.json`
     + all §2.1 provenance keys and top-level `per_subject`.
  3. `run_probe_masking_baselines.py`: `load_plan_checked(a.partition, a.split)` +
     `verify_checkpoint_partition(cargs, plan, strict_missing=in_repeat_mode)`.
- Wire `I8` isolation guards (`assert_not_adr019_downstream`, called **after**
  `resolve_encoder_weights` on local paths only) into `run_waveform.py`, `run_finetune.py`, and
  `run_au_probe.py`, plus `run_evaluate_kfold.py` (**both** `--exp_root` mode and legacy
  `--root`/`--run_prefix` mode).
- **Gate:** Unit tests for `I1` (all three Stage-2 eval/probe/viz runners — gate `ProtocolError` +
  CLI `SystemExit` + asserting actual evaluated clip subjects `⊆ V_r`, `∩ B_k == ∅`, `∩ T_r == ∅`),
  `I3` (including `load_or_create_plan` tolerance of callers without `repeat` attribute), `I4`,
  `I5` (evaluation-configuration parity + `subset_applied` from training caps),
  `I8` (ambient `$OUTPUT_DIR`, symlinks, `run_waveform`/`run_finetune`/`run_au_probe` refusal on
  local ADR-019 checkpoints + acceptance of `videomae:k400` spec strings, both `--exp_root` and
  legacy `--root` kfold modes) + zero regression across `code/tests/test_protocol.py`,
  `code/tests/test_stage2_protocol.py`, `code/tests/test_visualize_pretrain.py`, and existing
  `run_eval_recon` tests.

### Phase 3 — Pure-NumPy Overlap-Aware Aggregator (`code/evaluation/` & `code/runners/`)
- Implement `code/evaluation/repeat_aggregate.py` (strictly pure-NumPy, zero `runners`/`data`/`torch`
  imports):
  - Rejects non-finite (`NaN`/`Inf`) metrics with exact offending `(arm, repeat, subject)` context.
  - Sign-aligned repeat-level summary (`mean`/`SD`/`median`/`min`/`max`/per-repeat vector),
    paired `Δ_r`, and win count `W / 5`.
  - Co-primary sign-aligned unique-subject-averaged paired bootstrap CI (`stage2_probe`, weight 1
    per unique subject, reporting `n_unique_subjects` and overlap counts).
  - Approximate Nadeau–Bengio `t_corr` (`df = 4`) using realized `n_val_scored_r / n_train_r`
    (for `stage2_probe`) or `counts.val_subjects_realized / n_train_r` (for `stage2_val`),
    tagging `t_corr` as approximate.
- Implement `code/runners/run_aggregate_repeats.py` consuming the §2.1 contract (`--mode
  {stage2_probe,stage2_val}`, `--metric`, `--metric_direction {auto,higher,lower}`,
  `--dev_smoke`):
  - Rejects `--metric criterion_value` (weighted training objective) and requires an
    objective-independent declared metric; refuses `stage2_val` on masking-policy/pinned/seed/
    `counts.clips`/`counts.val_subjects_realized` mismatch (masking-policy ablations must use
    `stage2_probe`).
  - Resolves metric direction (`auto` applies known-key defaults; a contradicting
    `--metric_direction` or an unknown `components.*` under `'auto'` aborts).
  - Enforces `stage2_probe` nuisance-key and probe-target parity, a stream-aware `masking` check
    (identical captions required only for equal `streams`), finite per-subject metrics, production
    (`subset_applied == False` & `scored == scorable`) vs. `--dev_smoke` (`scored ⊆ scorable` with
    disclosure), and cross-arm `scored_val_subjects` parity.
- **Gate:** Unit tests verifying pure-NumPy import isolation, metric-direction resolution &
  contradicting-override/unknown-component refusal, `criterion_value` metric rejection,
  `stage2_val` refusal across differing masking policies or `counts.clips`/`val_subjects_realized`,
  analytical hand-computed `t_corr` (28-test, 27-test, and scorable-deficit cases), 139/133
  clip-surviving gap handling, refusal of `subset_applied == True` (both probe and
  training-checkpoint caps) in production + acceptance with disclosure under `--dev_smoke`,
  refusal on `NaN`/`Inf` per-subject probe metrics, cross-arm `scored_val_subjects` parity,
  nuisance-key mismatch refusal, all 7 `recon_val.json` metrics, and `I5` rule check / probe
  exemption.

### Phase 4 — Local Smoke, HPC Slurm Array, Pre-Registered Study Protocol & Spec Sync
- Add `code/scripts/hpc/submit_repeats.sbatch` (`#SBATCH --array=0-4`, running Stage-2 `run_pretrain.py`
  and optional `run_eval_recon.py --split val` per repeat; plus optional bash wrapper
  `submit_repeats.sh`).
- Run bounded local smoke (`--dev_smoke --max_sessions 4 --max_clips 2`) creating
  `repeats_manifest.dev.json` + `repeat{0..4}/partition.dev.json`, executing two tiny Stage-2 arms
  across `r = 0..4` (plus `run_eval_recon.py --split val` discovering `partition.dev.json`), and
  running `run_aggregate_repeats.py --dev_smoke` to produce `report/repeats_comparison.dev.json`
  (with `subset_applied: true` disclosed).
- Before launching the first real HPC sweep, author a pre-registered experiment protocol
  `code/notes/plan/experiments/exp_<YYYYMMDD>_adr019_<study>.md` documenting the bounded Stage-2
  candidate grid and Fold-0 optimism disclosure plan (`I7`).
- Regenerate specs (`python code/scripts/project/write_specs.py`) and run
  `pytest code/tests/test_notes_adr_governance.py code/tests/test_protocol.py code/tests/test_stage2_protocol.py code/tests/test_visualize_pretrain.py code/tests/test_adr019_repeats.py`.
- Promote `ADR-019` status to `Implemented (Pending Eval)` once Phases 1–4 pass, and to `Accepted`
  after the first full HPC 5-repeat Stage-2 study confirms end-to-end stability.

---

## 5. Test Matrix (Implemented: `code/tests/test_adr019_repeats.py`)

Covers Criteria 1–3 and all software-enforceable invariants (`I1`–`I6`, `I8`).
Invariant `I7` (candidate pre-registration and final 5-fold Fold-0 optimism
disclosure) is enforced procedurally through
`code/notes/plan/experiments/exp_<YYYYMMDD>_adr019_<study>.md`.

| Invariant / Criterion | Implemented Test |
|---|---|
| I1 / Crit. 1 | `test_all_five_repeats_lock_identical_test_block_and_test_digest` |
| I2 / Crit. 1 | `test_each_repeat_is_sex_stratified_and_within_share_tolerance` (28-test Fold 0 and 27-test Fold 4) |
| I2 / Crit. 1 | `test_repeat_zero_matches_canonical_adr001_digest_and_payload_excluding_writer` |
| I3 / Crit. 1 | `test_manifest_write_order_idempotent_recovery_and_refuses_digest_mismatch` |
| I3 / Crit. 1 | `test_manifest_roundtrip_records_the_full_contract` |
| I3 / Crit. 1 | `test_repeat_mode_is_load_only_and_aborts_on_missing_manifest_or_partition` |
| I3 / Crit. 1 | `test_repeat_mode_rejects_conflicting_split_seed_or_stratify` |
| I3 / Crit. 1 | `test_val_seed_schedule_and_stride_guard` |
| I3 / Crit. 2 | `test_discover_partition_path_prefers_repeat_dir_and_refuses_dual_files` |
| I1 / Crit. 2 | `test_load_plan_checked_refuses_test_and_corpus_under_repeats` |
| I4 / Crit. 2 | `test_probe_and_visualize_checkpoint_partition_mismatch_or_missing_digest_aborts` |
| I8 / Crit. 2 | `test_parse_repeat_arm_from_path_and_output_containment` |
| I8 / Crit. 2 | `test_downstream_and_kfold_guards_refuse_adr019_roots` |
| I5 / Crit. 3 | `test_stage2_val_metric_must_be_an_unweighted_component` (`criterion_value` refused) |
| I5 / Crit. 3 | `test_direction_resolution_known_key_defaults_and_component_refusal` |
| I5 / Crit. 3 | `test_probe_masking_must_match_only_within_a_stream_set` |
| I5 / Crit. 3 | `test_metric_direction_sign_alignment_and_win_count` |
| I6 / Crit. 3 | `test_repeat_aggregate_is_pure_numpy_and_matches_analytical_nadeau_bengio` (28-test, 27-test, scorable-deficit) |
| I6 / Crit. 3 | `test_unique_subject_averaging_prevents_duplicate_weighting` |
| I6 / Crit. 3 | `test_aggregate_repeats_reports_arm_summaries_and_paired_block` |
| I6 / Crit. 3 | `test_finite_refusal_and_incomplete_repeat_refusal` |
| Crit. 3 | CLI-level refusals are exercised through `main()` in the aggregator tests (`SystemExit` + message) |

---

## 6. BDD Acceptance Scenarios (`Given / When / Then`)

Concrete executable specifications backing `code/tests/test_adr019_repeats.py`. Every scenario maps
directly to the invariants (`I1`–`I6`, `I8`) and criteria (`Crit. 1`–`3`) in §5.

### Feature A: Manifest Materialization & Load-Only Partition Identity (`I1`, `I2`, `I3`)

```gherkin
Scenario A1: Materialize 5 independent sex-stratified repeats with Repeat 0 matching ADR-001 Fold k
  Given a 139-subject sex-stratified BP4D+ universe and an empty exp_root
  When `run_partition.py --exp_root <R> --fold 0 --emit_repeats --split_seed 42 --split_stratify sex` runs
  Then five `repeat{0..4}/partition.json` files are written first, followed by `repeats_manifest.json` last
  And all 5 repeats share the exact same 28-subject test block `B_0` and `test_digest`
  And every repeat is pairwise disjoint with 70/10/20 (+/-2 pp) shares and sex-stratified val draw (8 F / 6 M)
  And `repeat0/partition.json` matches canonical `ADR-001` Fold 0 on `plan.digest` and canonical payload excluding `writer`
  And `repeats_manifest.json` carries `adr == "ADR-019"`, `stage == "stage2"`, and `report_poolable == false`

Scenario A2: Idempotent recovery after partial crash before manifest commit
  Given `repeat0/partition.json` and `repeat1/partition.json` exist from an interrupted emission and `repeats_manifest.json` is absent
  When `run_partition.py --exp_root <R> --fold 0 --emit_repeats` is re-run with identical seeds
  Then repeats 0 and 1 are reused without error, repeats 2..4 are written, and `repeats_manifest.json` is committed
  And re-running with a different `--val_seed_stride` aborts with a digest mismatch error

Scenario A3: Repeat-mode pre-training is strictly load-only and rejects conflicting CLI flags
  Given an `ADR-019` sweep at `<R>/fold0/` with `split_seed=42`, `split_stratify="sex"`
  When `run_pretrain.py --exp_root <R> --fold 0 --repeat 2 --arm_name arm_a` runs with any of:
    | invalid condition                  |
    | missing `repeats_manifest.json`    |
    | missing `repeat2/partition.json`   |
    | explicit `--val_seed 7`            |
    | `--eval_freq 0`                    |
    | `--split_seed 99`                  |
    | `--split_stratify none`            |
  Then the protocol layer raises `ProtocolError`, the CLI exits via `SystemExit`, and no new partition file is created
```

### Feature B: Outer Test Lock, Strict `val` Filtering & Checkpoint Pairing (`I1`, `I3`, `I4`)

```gherkin
Scenario B1: Every Stage-2 role-resolving runner blocks `test` and `corpus` under ADR-019
  Given an `ADR-019` Stage-2 checkpoint under `<R>/fold0/arms/baseline/repeat1/stage2/checkpoints/ckpt.pth`
  When `run_eval_recon.py`, `run_probe_masking_baselines.py`, or `run_visualize_pretrain.py` is invoked with `--split test` or `--split corpus`
  Then `assert_role_allowed_under_repeats` raises `ProtocolError`
  And the runner CLI exits cleanly via `SystemExit` without scoring or visualizing any subject in `B_0`

Scenario B2: `--split val` restricts the actual evaluated clip pool strictly to `V_r`
  Given the same Repeat-1 Stage-2 checkpoint whose `partition_digest` matches `repeat1/partition.json`
  When `run_eval_recon.py --split val`, `run_probe_masking_baselines.py --split val`, or `run_visualize_pretrain.py --split val` runs
  Then the evaluated clip subjects `S_eval` are non-empty and satisfy `S_eval ⊆ V_1`
  And `S_eval ∩ B_0 == ∅` and `S_eval ∩ T_1 == ∅`

Scenario B3: Cross-repeat checkpoint-to-partition pairing or tampered repeat partition aborts
  Given a Stage-2 checkpoint trained on Repeat 0 (`partition_digest == D_0`)
  When `run_eval_recon.py`, `run_probe_masking_baselines.py`, or `run_visualize_pretrain.py` pairs it with `repeat1/partition.json` (`digest == D_1`), OR with a checkpoint lacking `partition_digest`, OR with a hand-edited `repeat0/partition.json`
  Then `verify_checkpoint_partition` / `load_plan_checked` raises `ProtocolError` and the CLI aborts via `SystemExit` before model evaluation
```

### Feature C: Output Containment & Downstream / Reporting Isolation (`I8`)

```gherkin
Scenario C1: Ambient `$OUTPUT_DIR` is ignored in repeat mode; explicit paths must stay contained
  Given environment variable `OUTPUT_DIR=/tmp/ambient_out` is exported (as in `env_local.sh`)
  When `run_pretrain.py --exp_root <R> --fold 0 --repeat 3 --arm_name lr_low` runs without `--output_dir`
  Then outputs are routed to `<R>/fold0/arms/lr_low/repeat3/stage2/` (ignoring `/tmp/ambient_out`)
  When `--output_dir /tmp/escape` (or a symlink resolving outside `<R>/fold0/arms/lr_low/repeat3/stage2/`) is passed explicitly
  Then `assert_output_dir_contained` raises `ProtocolError` and the CLI exits via `SystemExit`

Scenario C2: Downstream `--finetune` consumers refuse ADR-019 checkpoints but allow hub specs
  Given a local ADR-019 checkpoint at `<R>/fold0/arms/baseline/repeat0/stage2/checkpoints/ckpt.pth`
  When `run_waveform.py`, `run_finetune.py`, or `run_au_probe.py` is passed that checkpoint via `--finetune` (after `resolve_encoder_weights`)
  Then `assert_not_adr019_downstream` raises `ProtocolError` and the runner exits via `SystemExit`
  When `--finetune videomae:k400` (a non-local hub spec) is passed instead
  Then the ADR-019 downstream guard passes without error

Scenario C3: 5-fold k-fold pooler refuses ADR-019 roots in both `--exp_root` and legacy `--root` modes
  Given an `ADR-019` sweep directory `<R>/fold0/` containing `repeats_manifest.json`
  When `run_evaluate_kfold.py --exp_root <R>` OR `run_evaluate_kfold.py --root <R>/fold0/arms/baseline --run_prefix repeat` runs
  Then `run_evaluate_kfold.py` detects the governing `ADR-019` manifest and aborts via `SystemExit`
```

### Feature D: Overlap-Aware Aggregation, Comparability & Dev Smoke (`I5`, `I6`, Criterion 3)

```gherkin
Scenario D1: `stage2_probe` aggregates 5 repeats with 139-vs-133 scorable gap and stream-aware masking
  Given two arms `baseline` (`streams=["tir","resp"]`) and `fusion` (`streams=["tir","rgb2d","resp"]`) probed across repeats 0..4 with `--split val`
  And Repeat 2's 14-subject `V_2` contains 1 subject with zero surviving corpus clips (`13` scorable subjects identical across both arms)
  And both arms share identical nuisance keys and probe-target keys (`resp_probe`, `kept_resp`, `exempt_budget`, `pin_single_carrier`) while differing in `masking` caption due to different `streams`
  When `run_aggregate_repeats.py --exp_root <R> --fold 0 --mode stage2_probe --metric r_masked --baseline baseline --arms fusion` runs
  Then aggregation succeeds without requiring `selection.json`
  And `repeats_comparison.json` records `unscored_val_subjects` for Repeat 2, uses `n_val_scored_2 = 13` in `t_corr`, computes sign-aligned `Δ_r` (`higher`), paired win count `W / 5`, and co-primary unique-subject paired bootstrap CI

Scenario D2: `stage2_probe` refuses capped/partial probes or NaN subjects in production, and relaxes caps under `--dev_smoke`
  Given a production `stage2_probe` sweep where an arm either has `subset_applied == true` (from probe `--max_clips` OR training checkpoint `max_sessions`), disagrees on `scored_val_subjects` within Repeat 1, or has a `NaN` value in `per_subject["F012"]["r_masked"]`
  When `run_aggregate_repeats.py --mode stage2_probe --metric r_masked` runs without `--dev_smoke`
  Then aggregation aborts with a diagnostic naming the offending `(arm, repeat, subject)` or cap
  When the same capped sweep is materialized and aggregated with `--dev_smoke` (with finite metrics and cross-arm `scored_val_subjects` parity)
  Then `repeats_comparison.dev.json` is written with `dev_smoke == true`, `subset_applied == true`, and `report_poolable == false`

Scenario D3: `stage2_val` rejects `criterion_value`, enforces masking/count parity, and locks known directions
  Given two `stage2_val` arms across repeats 0..4
  When `run_aggregate_repeats.py --mode stage2_val` is invoked with any of:
    | invalid condition                                                            |
    | `--metric criterion_value`                                                   |
    | differing `masking.json['policy']` or `metrics.jsonl['pinned']` across arms  |
    | differing `counts.clips` or `counts.val_subjects_realized` across arms       |
    | `--metric components.mse_resp --metric_direction higher` (contradicts lower) |
    | `--metric components.custom_term --metric_direction auto` (unknown key)      |
  Then aggregation aborts via `SystemExit` with an explicit reason
  When `--metric components.mse_resp --metric_direction auto` runs on arms with identical masking policy, clip/subject counts, and selection rule
  Then `Δ_r = M_r(baseline) - M_r(arm)` (positive = lower MSE) and `repeats_comparison.json` is written
```
