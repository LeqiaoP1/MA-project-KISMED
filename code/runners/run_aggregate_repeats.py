"""Aggregate a single-fold ADR-019 sweep across R=5 repeats, per arm.

This is the I/O half of the repeated-validation aggregator: it reads the
per-repeat Stage-2 artifacts, enforces the ADR-019 parity/coverage invariants
(I5/I6), and hands plain dicts to the pure-NumPy statistics in
:mod:`evaluation.repeat_aggregate` (which imports nothing but NumPy).

Usage (from ``code/``)::

    python runners/run_aggregate_repeats.py \\
        --exp_root ../output/dev_repeats/exp_name --fold 0 \\
        --mode stage2_probe --metric r_masked \\
        --baseline baseline --arms baseline,arm_a,arm_b

Design notes
------------
* The compared metric is **declared by the study protocol**; this runner never
  compares training-loss values across arms (``criterion_value`` is rejected).
* ``stage2_val`` records only a repeat-level scalar and therefore has no
  per-subject bootstrap; ``stage2_probe`` carries ``per_subject`` and gets the
  co-primary unique-subject CI.
* Every refusal is a `ProtocolError`: two artifacts that disagree about the
  data or the evaluation configuration are never silently averaged.
"""
import argparse
import os
import sys
from typing import Any, Dict, List, Mapping, Optional, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from evaluation.repeat_aggregate import AggregationError, aggregate_repeats  # noqa: E402
from protocol import (DEV_REPEATS, PROBE_METRIC_DIRECTIONS,  # noqa: E402
                      SCHEMA_REPEATS_COMPARISON, ProtocolError,
                      load_repeat_plan, load_repeats_manifest, read_json,
                      read_jsonl, repeat_arm_stage2_dir, repeats_manifest_path,
                      repeats_report_path, write_json, manifest_digest)

__all__ = ['get_args', 'main', 'collect_probe', 'collect_val']

#: Evaluation-configuration keys that must be identical across compared probe
#: arms (ADR-019 I5). ``masking`` is deliberately absent: it is derived from the
#: model's stream set and therefore differs by construction for stream-count or
#: architecture ablations.
NUISANCE_KEYS: Tuple[str, ...] = (
    'seed', 'repeats', 'pretext_band', 'target_norm', 'input_size', 'data_set',
    'probe_subjects', 'probe_max_clips', 'data_max_sessions', 'data_max_entries',
    'data_max_clips', 'subset_applied')

#: Probe-target settings: the physiological quantity every arm is asked to
#: reconstruct. These must match even when the stream sets differ.
PROBE_TARGET_KEYS: Tuple[str, ...] = (
    'resp_probe', 'kept_resp', 'exempt_budget', 'pin_single_carrier')


def get_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description='Aggregate an ADR-019 single-fold R=5 repeat sweep across '
                    'Stage-2 arms (ADR-019 section 2.1).')
    p.add_argument('--exp_root', required=True, type=str)
    p.add_argument('--fold', default=0, type=int)
    p.add_argument('--mode', default='stage2_probe',
                   choices=('stage2_probe', 'stage2_val'))
    p.add_argument('--metric', required=True, type=str,
                   help='the ONE validation metric declared by the study '
                        'protocol. stage2_probe: r_masked/r_full/mse/mae/rmse/'
                        'var_hat/peak_err_bpm. stage2_val: components.<key> '
                        '(criterion_value is refused: it is a weighted training '
                        'objective, not a comparator).')
    p.add_argument('--metric_direction', default='auto',
                   choices=('auto', 'higher', 'lower'),
                   help="sign of improvement. 'auto' uses the known-key "
                        'defaults (PROBE_METRIC_DIRECTIONS, mse components lower) '
                        'and refuses unknown components.* metrics.')
    p.add_argument('--baseline', required=True, type=str,
                   help='the arm every other arm is paired against')
    p.add_argument('--arms', default='', type=str,
                   help='comma list of compared arms (default: every arm found '
                        'under <exp_root>/fold<k>/arms/)')
    p.add_argument('--probe_name', default='recon_val.json', type=str,
                   help='probe report filename inside each stage2/ directory')
    p.add_argument('--seed', default=0, type=int,
                   help='bootstrap RNG seed (deterministic report)')
    p.add_argument('--n_boot', default=2000, type=int)
    p.add_argument('--dev_smoke', action='store_true', default=False,
                   help='plumbing runs only: read/write *.dev.json and allow '
                        'subset_applied with explicit disclosure')
    p.add_argument('--out', default='', type=str,
                   help='report path (default '
                        '<exp_root>/fold<k>/report/repeats_comparison[.dev].json)')
    return p.parse_args(argv)


# --------------------------------------------------------------------------- #
# metric / direction resolution
# --------------------------------------------------------------------------- #
def resolve_direction(metric: str, requested: str) -> str:
    """Resolve ``--metric_direction`` against the metric's known direction.

    ``auto`` never guesses: a known key takes its declared direction, an
    unknown ``components.*`` key is refused (the study must declare it), and an
    explicit request that contradicts a known direction aborts.
    """
    metric = str(metric)
    known: Optional[str] = None
    if metric in PROBE_METRIC_DIRECTIONS:
        known = PROBE_METRIC_DIRECTIONS[metric]
    elif metric.startswith('components.'):
        key = metric[len('components.'):]
        if key.startswith('mse'):
            known = 'lower'
    requested = str(requested or 'auto').strip().lower()
    if requested == 'auto':
        if known is None:
            raise ProtocolError(
                f'--metric {metric!r} has no normative direction; the study '
                f'protocol must declare one with --metric_direction higher|lower.')
        return known
    if known is not None and requested != known:
        raise ProtocolError(
            f'--metric_direction {requested} contradicts the direction of '
            f'{metric!r} ({known}); maximising a loss or minimising a '
            f'correlation is never a valid "improvement".')
    return requested


def _arm_names(exp_root: str, fold: int, requested: str,
               baseline: str) -> List[str]:
    root = os.path.join(exp_root, f'fold{int(fold)}', 'arms')
    names = ([] if not os.path.isdir(root)
             else sorted(name for name in os.listdir(root)
                         if os.path.isdir(os.path.join(root, name))))
    if requested.strip():
        names = [name.strip() for name in requested.split(',') if name.strip()]
    if baseline not in names:
        names.append(baseline)
    return sorted(dict.fromkeys(names))


# --------------------------------------------------------------------------- #
# stage2_probe
# --------------------------------------------------------------------------- #
def collect_probe(manifest: Mapping[str, Any], exp_root: str, fold: int,
                  arm: str, repeat: int, metric: str, *,
                  probe_name: str = 'recon_val.json',
                  dev_smoke: bool = False) -> Dict[str, Any]:
    """Read one ``recon_val.json``; verify identity, provenance and coverage."""
    stage2 = repeat_arm_stage2_dir(exp_root, fold, arm, repeat)
    path = os.path.join(stage2, probe_name)
    if not os.path.isfile(path):
        raise ProtocolError(
            f'repeat {repeat} of arm {arm!r}: no probe report at {path}. Run '
            f'`runners/run_eval_recon.py --split val` for this arm/repeat '
            f'first.')
    record = read_json(path)
    where = f'{arm}/repeat{repeat}'
    if record.get('split') != 'val':
        raise ProtocolError(
            f'{where}: probe report split is {record.get("split")!r}; the '
            f'sweep is compared on `val` only (ADR-019 I1).')
    if int(record.get('repeat', -1)) != int(repeat):
        raise ProtocolError(
            f'{where}: report records repeat {record.get("repeat")!r}.')
    if str(record.get('arm_name') or '') != arm:
        raise ProtocolError(
            f'{where}: report records arm {record.get("arm_name")!r}.')
    expected_digest = manifest['repeats'][repeat]['digest']
    if record.get('partition_digest') != expected_digest:
        raise ProtocolError(
            f'{where}: partition_digest {str(record.get("partition_digest"))[:12]} '
            f'!= manifest repeat digest {expected_digest[:12]} (I3).')
    if record.get('checkpoint_partition_digest') != expected_digest:
        raise ProtocolError(
            f'{where}: checkpoint_partition_digest '
            f'{str(record.get("checkpoint_partition_digest"))[:12]} != repeat '
            f'partition digest {expected_digest[:12]}; the probe is paired with '
            f'a checkpoint trained on another repeat (I4).')
    per_subject = record.get('per_subject')
    if not isinstance(per_subject, dict) or not per_subject:
        raise ProtocolError(
            f'{where}: report has no `per_subject` block; the probe must be '
            f'written by the current run_eval_recon.py.')
    if metric not in next(iter(per_subject.values())):
        raise ProtocolError(
            f'{where}: metric {metric!r} is not in per_subject (keys: '
            f'{sorted(next(iter(per_subject.values())))})')
    return {'path': path, 'record': record}


def _probe_metric(record: Mapping[str, Any], metric: str, where: str) -> float:
    per_subject = record['per_subject']
    values = []
    for subject, row in sorted(per_subject.items()):
        if metric not in row:
            raise ProtocolError(
                f'{where}: subject {subject!r} has no {metric!r} value.')
        value = float(row[metric])
        if value != value or value in (float('inf'), float('-inf')):
            raise ProtocolError(
                f'{where}: subject {subject!r} {metric!r} is {value!r}; '
                f'non-finite probe metrics abort the comparison (I6).')
        values.append(value)
    values.sort()
    mid = len(values) // 2
    median = (values[mid] if len(values) % 2
              else 0.5 * (values[mid - 1] + values[mid]))
    aggregate = (record.get('subject_aggregate') or {}).get(
        f'{metric}_median') or {}
    reported = aggregate.get('median')
    if reported is not None and abs(float(reported) - median) > 1e-9:
        raise ProtocolError(
            f'{where}: median of per_subject {metric!r} ({median:.6g}) '
            f'disagrees with subject_aggregate.median ({reported!r}).')
    return float(median)


# --------------------------------------------------------------------------- #
# stage2_val
# --------------------------------------------------------------------------- #
def collect_val(manifest: Mapping[str, Any], exp_root: str, fold: int,
                arm: str, repeat: int, metric: str) -> Dict[str, Any]:
    """Read one arm/repeat ``metrics.jsonl`` + ``selection.json`` + masking."""
    if metric == 'criterion_value':
        raise ProtocolError(
            '--metric criterion_value is refused: it is the loss-weighted '
            'training objective (`sum(w_s * mse_s)`), so ranking arms by it '
            'would rank partly by the ablated weight. Compare an unweighted '
            '`components.<stream>` metric instead (ADR-019 section 2.1).')
    if not metric.startswith('components.'):
        raise ProtocolError(
            f'--mode stage2_val needs a `components.<key>` metric; got '
            f'{metric!r}.')
    key = metric[len('components.'):]
    stage2 = repeat_arm_stage2_dir(exp_root, fold, arm, repeat)
    where = f'{arm}/repeat{repeat}'
    selection = read_json(os.path.join(stage2, 'selection.json'))
    records = read_jsonl(os.path.join(stage2, 'metrics.jsonl'))
    masking = read_json(os.path.join(stage2, 'masking.json'))

    expected_digest = manifest['repeats'][repeat]['digest']
    if selection.get('partition_digest') != expected_digest:
        raise ProtocolError(
            f'{where}: selection.partition_digest '
            f'{str(selection.get("partition_digest"))[:12]} != manifest '
            f'repeat digest {expected_digest[:12]} (I3).')
    epoch = int(selection.get('selected_epoch', -1))
    line = None
    for record in records:
        if int(record.get('epoch', -1)) == epoch:
            line = record
    if line is None:
        raise ProtocolError(
            f'{where}: metrics.jsonl has no record for selected_epoch {epoch}.')
    if line.get('role_digest') != expected_digest:
        raise ProtocolError(
            f'{where}: metrics.role_digest '
            f'{str(line.get("role_digest"))[:12]} != repeat digest '
            f'{expected_digest[:12]} (I3).')
    components = line.get('components') or {}
    if key not in components:
        raise ProtocolError(
            f'{where}: components has no {key!r} (available: '
            f'{sorted(components)}).')
    return {
        'path': stage2,
        'value': float(components[key]),
        'selection': selection,
        'masking': masking,
        'line': line,
        'where': where,
    }


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    try:
        return _main(argv)
    except ProtocolError as exc:
        raise SystemExit(f'[aggregate] {exc}') from None
    except AggregationError as exc:
        raise SystemExit(f'[aggregate] {exc}') from None


def _main(argv=None) -> int:
    a = get_args(argv)
    exp_root = os.path.abspath(a.exp_root)
    dev_smoke = bool(a.dev_smoke)
    if a.mode == 'stage2_val' and a.metric == 'criterion_value':
        raise ProtocolError(
            '--metric criterion_value is refused: it is the loss-weighted '
            'training objective (`sum(w_s * mse_s)`), so ranking arms by it '
            'would rank partly by the ablated weight. Compare an unweighted '
            '`components.<stream>` metric instead (ADR-019 section 2.1).')
    manifest = load_repeats_manifest(
        repeats_manifest_path(exp_root, a.fold, dev_smoke))
    if manifest.get('fold') != int(a.fold):
        raise SystemExit(
            f'[aggregate] the sweep manifest describes fold '
            f'{manifest.get("fold")}, not --fold {a.fold}.')
    direction = resolve_direction(a.metric, a.metric_direction)
    arms = _arm_names(exp_root, a.fold, a.arms, a.baseline)

    arm_repeat_metrics: Dict[str, List[float]] = {}
    arm_repeat_subjects: Dict[str, List[Dict[str, float]]] = {}
    val_counts: Dict[str, List[float]] = {}
    unscored: Dict[str, List[List[str]]] = {}
    artifacts: Dict[str, List[str]] = {}
    all_probe_records: Dict[str, List[Dict[str, Any]]] = {}
    all_val_records: Dict[str, List[Dict[str, Any]]] = {}

    plans = {repeat: load_repeat_plan(exp_root, a.fold, repeat,
                                      dev_smoke=dev_smoke)[0]
             for repeat in range(DEV_REPEATS)}
    for arm in arms:
        metrics: List[float] = []
        subjects_per_repeat: List[Dict[str, float]] = []
        counts: List[float] = []
        unscored_per_repeat: List[List[str]] = []
        artifacts[arm] = []
        probe_records: List[Dict[str, Any]] = []
        val_records: List[Dict[str, Any]] = []
        for repeat in range(DEV_REPEATS):
            if a.mode == 'stage2_probe':
                loaded = collect_probe(
                    manifest, exp_root, a.fold, arm, repeat, a.metric,
                    probe_name=a.probe_name, dev_smoke=dev_smoke)
                record = loaded['record']
                metrics.append(_probe_metric(record, a.metric,
                                             f'{arm}/repeat{repeat}'))
                subjects_per_repeat.append(
                    {str(k): float(v[a.metric])
                     for k, v in record['per_subject'].items()})
                # Use the actually scored subject count (equal to
                # val_scorable_count in production; smaller under --dev_smoke).
                counts.append(float(len(record['per_subject'])))
                unscored_per_repeat.append(
                    [str(s) for s in record.get('unscored_val_subjects')
                     or []])
                artifacts[arm].append(loaded['path'])
                probe_records.append(record)
            else:
                loaded = collect_val(manifest, exp_root, a.fold, arm,
                                     repeat, a.metric)
                metrics.append(loaded['value'])
                line = loaded['line']
                counts.append(float(
                    (line.get('counts') or {}).get('val_subjects_realized')
                    or (line.get('counts') or {}).get('subjects') or 0.0))
                artifacts[arm].append(loaded['path'])
                val_records.append(loaded)
        arm_repeat_metrics[arm] = metrics
        val_counts[arm] = counts
        unscored[arm] = unscored_per_repeat
        if a.mode == 'stage2_probe':
            arm_repeat_subjects[arm] = subjects_per_repeat
            all_probe_records[arm] = probe_records
        else:
            all_val_records[arm] = val_records

        # ---- parity inside the arm across repeats (I5) --------------
        if a.mode == 'stage2_probe':
            for key in NUISANCE_KEYS + PROBE_TARGET_KEYS + ('streams', 'masking'):
                values = {repr(record.get(key)) for record in probe_records}
                if len(values) > 1:
                    raise ProtocolError(
                        f'arm {arm!r}: probe setting {key!r} changes across '
                        f'repeats ({sorted(values)}); a repeat sweep must '
                        f'hold the evaluation configuration fixed (I5).')
        else:
            policies = {repr(r['masking'].get('policy')) for r in val_records}
            pinned = {repr(r['line'].get('pinned')) for r in val_records}
            mask_bases = {repr((r['line'].get('seed') or {}).get('mask_base'))
                          for r in val_records}
            rules = {repr(r['selection'].get('rule')) for r in val_records}
            if len(policies) > 1 or len(pinned) > 1 or len(mask_bases) > 1:
                raise ProtocolError(
                    f'arm {arm!r}: masking policy/pinned/mask_base changes '
                    f'across repeats; stage2_val is only legal on a fixed '
                    f'masking policy (use stage2_probe otherwise).')
            if len(rules) > 1:
                raise ProtocolError(
                    f'arm {arm!r}: selection rule changes across repeats '
                    f'(I5).')
            for repeat, r in enumerate(val_records):
                seed_block = r['line'].get('seed') or {}
                if 'val_seed' in seed_block and int(seed_block['val_seed']) != \
                        int(manifest['repeats'][repeat]['val_seed']):
                    raise ProtocolError(
                        f'{arm}/repeat{repeat}: metrics.jsonl seed.val_seed '
                        f'{seed_block["val_seed"]!r} != manifest val_seed '
                        f'{manifest["repeats"][repeat]["val_seed"]!r} (I3).')

    # ---- parity across arms (I5/I6) ---------------------------------
    if a.mode == 'stage2_probe':
        for key in NUISANCE_KEYS + PROBE_TARGET_KEYS:
            values = {arm: repr(all_probe_records[arm][0].get(key))
                      for arm in arms}
            if len(set(values.values())) > 1:
                raise ProtocolError(
                    f'probe setting {key!r} differs across arms: {values}. '
                    f'Compared arms must be scored with an identical '
                    f'evaluation configuration (I5).')
        # `masking` is an ARM attribute: `pin_masking` derives it from the
        # model's stream set, so it must agree only between arms that actually
        # share a stream set. Checked per repeat after verifying within-arm
        # constancy above.
        by_streams: Dict[str, Dict[str, str]] = {}
        for arm in arms:
            record = all_probe_records[arm][0]
            streams = ','.join(str(s) for s in record.get('streams') or [])
            by_streams.setdefault(streams, {})[arm] = repr(record.get('masking'))
        for streams, captions in by_streams.items():
            if len(set(captions.values())) > 1:
                raise ProtocolError(
                    f'arms {sorted(captions)} share the stream set [{streams}] '
                    f'but their probe `masking` captions differ ({captions}); '
                    f'the same architecture must be probed with the same pinned '
                    f'masks (I5).')
        for repeat in range(DEV_REPEATS):
            val_role = set(plans[repeat].roles['val'])
            sets = {}
            for arm in arms:
                record = all_probe_records[arm][repeat]
                per_subj = set(record['per_subject'])
                scored = set(record.get('scored_val_subjects') or [])
                scorable = set(record.get('scorable_val_subjects') or [])
                if scored and per_subj != scored:
                    raise ProtocolError(
                        f'{arm}/repeat{repeat}: per_subject keys != '
                        f'scored_val_subjects (I6).')
                if not per_subj.issubset(val_role):
                    raise ProtocolError(
                        f'{arm}/repeat{repeat}: scored subjects '
                        f'{sorted(per_subj - val_role)} fall outside V_{repeat} '
                        f'(I1/I6).')
                if scorable and not per_subj.issubset(scorable):
                    raise ProtocolError(
                        f'{arm}/repeat{repeat}: scored subjects fall outside '
                        f'scorable_val_subjects (I6).')
                if not dev_smoke:
                    if record.get('subset_applied'):
                        raise ProtocolError(
                            f'{arm}/repeat{repeat}: subset_applied is true. '
                            f'A production comparison needs the full '
                            f'clip-surviving validation set; re-run the '
                            f'probe without --subjects/--max_clips and '
                            f'without dataset caps (I6). Use --dev_smoke '
                            f'for plumbing runs.')
                    if per_subj != scorable:
                        raise ProtocolError(
                            f'{arm}/repeat{repeat}: scored subjects != '
                            f'scorable subjects; the probe did not cover '
                            f'every clip-surviving validation subject (I6).')
                sets[arm] = per_subj
            if len({tuple(sorted(s)) for s in sets.values()}) > 1:
                raise ProtocolError(
                    f'repeat {repeat}: the compared arms scored different '
                    f'validation subjects (I6).')
    else:
        # Cross-arm parity on policy, pinned masks, mask_base and selection rule
        policies = {arm: repr(all_val_records[arm][0]['masking'].get('policy'))
                    for arm in arms}
        if len(set(policies.values())) > 1:
            raise ProtocolError(
                f'stage2_val masking policy differs across arms: {policies}. '
                f'Compare masking-policy or stream ablations with '
                f'--mode stage2_probe instead.')
        pinned_arms = {arm: repr(all_val_records[arm][0]['line'].get('pinned'))
                       for arm in arms}
        mask_bases = {
            arm: repr((all_val_records[arm][0]['line'].get('seed') or {})
                      .get('mask_base'))
            for arm in arms}
        if len(set(pinned_arms.values())) > 1 or len(set(mask_bases.values())) > 1:
            raise ProtocolError(
                f'stage2_val pinned/mask_base differs across arms '
                f'(pinned={pinned_arms}, mask_base={mask_bases}); use '
                f'--mode stage2_probe when validation masking differs (I5).')
        rules = {arm: repr(all_val_records[arm][0]['selection'].get('rule'))
                 for arm in arms}
        if len(set(rules.values())) > 1:
            raise ProtocolError(
                f'stage2_val selection.rule differs across arms: {rules}; '
                f'all compared training arms must share one selection rule '
                f'(I5).')
        # Per-repeat cross-arm parity on clips / realized subjects (each repeat
        # draws different V_r subjects, so counts vary legitimately across
        # repeats but MUST match across arms within each repeat).
        for repeat in range(DEV_REPEATS):
            clips = {
                arm: (all_val_records[arm][repeat]['line'].get('counts') or {})
                .get('clips')
                for arm in arms}
            subjects = {arm: val_counts[arm][repeat] for arm in arms}
            n_val_clips = {
                arm: all_val_records[arm][repeat]['selection'].get('n_val_clips')
                for arm in arms}
            if len(set(clips.values())) > 1 or len(set(subjects.values())) > 1:
                raise ProtocolError(
                    f'repeat {repeat}: counts.clips / val_subjects_realized '
                    f'differ across arms ({clips}, {subjects}); stage2_val '
                    f'arms must validate on the same data (I5).')
            if any(v is not None for v in n_val_clips.values()) and \
                    len(set(n_val_clips.values())) > 1:
                raise ProtocolError(
                    f'repeat {repeat}: selection.n_val_clips differs across '
                    f'arms ({n_val_clips}) (I5).')
    train_counts = [float(plans[r].counts['train'])
                    for r in range(DEV_REPEATS)]
    block = aggregate_repeats(
        metric=a.metric, direction=direction, baseline=a.baseline,
        arm_repeat_metrics=arm_repeat_metrics,
        arm_repeat_subject_metrics=(arm_repeat_subjects
                                    if arm_repeat_subjects else None),
        val_counts=val_counts, train_counts=train_counts,
        unscored_val_subjects=unscored, seed=a.seed, n_boot=a.n_boot)

    payload = {
        'schema': SCHEMA_REPEATS_COMPARISON,
        'adr': 'ADR-019',
        'stage': 'stage2',
        'report_poolable': False,
        'mode': a.mode,
        'exp_root': exp_root,
        'fold': int(a.fold),
        'dev_smoke': dev_smoke,
        'manifest_digest': manifest_digest(manifest),
        'test_digest': manifest.get('test_digest'),
        'repeat_digests': [manifest['repeats'][r]['digest']
                           for r in range(DEV_REPEATS)],
        'subset_applied_disclosed': bool(dev_smoke),
        'artifacts': artifacts,
        **block,
    }
    out_path = a.out or repeats_report_path(exp_root, a.fold, dev_smoke)
    write_json(out_path, payload)

    print(f'[aggregate] {a.mode} metric={a.metric} direction={direction} '
          f'baseline={a.baseline}')
    for arm, stats in sorted(block['arms'].items()):
        print(f'[aggregate] {arm:>16}: mean {stats["mean"]:+.6f} '
              f'SD {stats["sd"]:.6f} over {stats["n_repeats"]} repeats')
    for arm, comp in sorted(block['comparisons'].items()):
        nb = comp.get('nadeau_bengio') or {}
        boot = comp.get('unique_subject_bootstrap') or {}
        print(f'[aggregate] {arm:>16} vs {a.baseline}: mean Δ '
              f'{comp["mean_delta"]:+.6f}, wins {comp["win_count"]}'
              f'/{comp["n_repeats"]}'
              + (f', t_corr {nb.get("t_corr"):+.2f} (df {nb.get("df")})'
                 if nb else '')
              + (f', bootstrap [{boot.get("lo"):+.4f}, {boot.get("hi"):+.4f}]'
                 f' over {boot.get("n_unique_subjects")} subjects'
                 if boot else ''))
    print(f'[aggregate] wrote {out_path}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
