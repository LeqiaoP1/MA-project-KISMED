"""ADR-019 — repeated single-fold validation protocol (unit tests).

Covers Criteria 1-3 and the software-enforceable invariants:

* ``I1`` — universal test lock / strict ``val`` filtering (role gate).
* ``I3`` — write-once sweep manifest, load-only repeat mode.
* ``I4`` — checkpoint-to-partition pairing.
* ``I5`` — deterministic validation, evaluation-configuration provenance.
* ``I6`` — overlap-aware aggregation, scorable-set parity, finiteness.
* ``I8`` — sweep isolation, per-arm output containment.

The statistics tests run against :mod:`evaluation.repeat_aggregate`, which is
deliberately pure NumPy, so no GPU or corpus is needed.
"""
import json
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from protocol import (DEV_REPEATS, ProtocolError, build_plan,  # noqa: E402
                      build_repeat_plans, canonical_json,
                      discover_partition_path, find_repeats_manifest,
                      assert_not_adr019_downstream, load_plan_checked,
                      load_repeat_plan, manifest_digest,
                      parse_repeat_arm_from_path, repeat_arm_stage2_dir,
                      repeat_index_from_path, repeat_partition_path,
                      repeats_manifest_path, save_plan,
                      save_repeats_manifest, test_role_digest, to_manifest,
                      val_seed_for_repeat, verify_checkpoint_partition,
                      verify_repeat_plan, load_repeats_manifest,
                      assert_output_dir_contained)
from evaluation.repeat_aggregate import (AggregationError,  # noqa: E402
                                         aggregate_repeats, nadeau_bengio,
                                         paired_gain, repeat_summary,
                                         unique_subject_bootstrap)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
def _universe(n_f=71, n_m=68):
    """A 139-subject synthetic corpus with BP4D+-style sex-prefixed ids."""
    return ([f'F{i:03d}' for i in range(1, n_f + 1)]
            + [f'M{i:03d}' for i in range(1, n_m + 1)])


def _plans(universe=None, fold=0, split_seed=42, stride=1000):
    return build_repeat_plans(universe or _universe(), fold,
                              split_seed=split_seed, split_stratify='sex',
                              stride=stride)


@pytest.fixture()
def sweep(tmp_path):
    """A materialized sweep: 5 repeat partitions + manifest + arm dirs."""
    plans = _plans()
    root = str(tmp_path / 'dev_repeats')
    for repeat, plan in enumerate(plans):
        save_plan(repeat_partition_path(root, 0, repeat), plan,
                  writer={'stage': 'test'})
    manifest = to_manifest(plans, split_seed=42, split_stratify='sex',
                           stride=1000, writer={'stage': 'test'})
    save_repeats_manifest(repeats_manifest_path(root, 0), manifest,
                          writer={'stage': 'test'})
    stage2 = repeat_arm_stage2_dir(root, 0, 'baseline', 0)
    os.makedirs(stage2, exist_ok=True)
    return SimpleNamespace(root=root, plans=plans, manifest=manifest,
                           stage2=stage2)


# --------------------------------------------------------------------------- #
# Criterion 1 / I1-I3: partition, manifest, load-only conformance
# --------------------------------------------------------------------------- #
def test_all_five_repeats_lock_identical_test_block_and_test_digest():
    plans = _plans()
    assert len(plans) == DEV_REPEATS
    digests = {test_role_digest(plan.roles['test']) for plan in plans}
    assert len(digests) == 1
    assert all(list(plan.roles['test']) == list(plans[0].roles['test'])
               for plan in plans)


def test_repeat_zero_matches_canonical_adr001_digest_and_payload_excluding_writer():
    universe = _universe()
    plans = _plans(universe)
    canonical = build_plan(universe, 0, split_seed=42, split_stratify='sex')
    assert plans[0].digest == canonical.digest

    from protocol import to_record
    first = to_record(plans[0], writer={'stage': 'a'})
    second = to_record(canonical, writer={'stage': 'b'})
    first.pop('writer')
    second.pop('writer')
    assert canonical_json(first) == canonical_json(second)


@pytest.mark.parametrize('fold,expected_test', [(0, 28), (4, 27)])
def test_each_repeat_is_sex_stratified_and_within_share_tolerance(fold,
                                                                 expected_test):
    plans = _plans(fold=fold)
    for plan in plans:
        assert len(plan.roles['test']) == expected_test
        # ADR-001 Criterion 1: 70/10/20 within +/-2 pp, per repeat.
        for role in ('train', 'val', 'test'):
            assert abs(plan.share[role] - {'train': 0.70, 'val': 0.10,
                                           'test': 0.20}[role]) <= 0.02 + 1e-9
        # sex stratification: the validation draw carries both strata
        strata = {s[0] for s in plan.roles['val']}
        assert strata == {'F', 'M'}


def test_manifest_write_order_idempotent_recovery_and_refuses_digest_mismatch(sweep):
    path = repeats_manifest_path(sweep.root, 0)
    before = load_repeats_manifest(path)
    # re-writing the same manifest is a no-op, not an error
    save_repeats_manifest(path, before, writer={'stage': 'again'})
    assert manifest_digest(load_repeats_manifest(path)) == manifest_digest(before)

    # a different sweep in the same directory is refused (write-once marker)
    other = to_manifest(_plans(split_seed=7), split_seed=7,
                        split_stratify='sex', stride=1000)
    with pytest.raises(ProtocolError) as exc:
        save_repeats_manifest(path, other)
    assert 'different sweep' in str(exc.value)

    # a manifest that disagrees with the on-disk partition aborts the load
    tampered = dict(before)
    tampered['repeats'] = [dict(entry) for entry in before['repeats']]
    tampered['repeats'][1]['digest'] = 'deadbeef' * 8
    with pytest.raises(ProtocolError) as exc:
        verify_repeat_plan(tampered, 1, sweep.plans[1])
    assert 'does not match the manifest' in str(exc.value)


def test_repeat_mode_is_load_only_and_aborts_on_missing_manifest_or_partition(
        sweep, tmp_path):
    empty = str(tmp_path / 'empty')
    with pytest.raises(ProtocolError) as exc:
        load_repeat_plan(empty, 0, 0)
    assert '--emit_repeats' in str(exc.value)

    os.remove(repeat_partition_path(sweep.root, 0, 2))
    with pytest.raises(ProtocolError) as exc:
        load_repeat_plan(sweep.root, 0, 2)
    assert 'materialization was interrupted' in str(exc.value)


def test_repeat_mode_rejects_conflicting_split_seed_or_stratify(sweep):
    plan, manifest = load_repeat_plan(sweep.root, 0, 0, split_seed=42,
                                     split_stratify='sex')
    assert plan.digest == manifest['repeats'][0]['digest']

    with pytest.raises(ProtocolError):
        load_repeat_plan(sweep.root, 0, 0, split_seed=43)
    with pytest.raises(ProtocolError):
        load_repeat_plan(sweep.root, 0, 0, split_stratify='none')


# --------------------------------------------------------------------------- #
# Criterion 2 / I1, I4, I8: role gate, pairing, containment, isolation
# --------------------------------------------------------------------------- #
def test_load_plan_checked_refuses_test_and_corpus_under_repeats(sweep):
    path = repeat_partition_path(sweep.root, 0, 3)
    plan = load_plan_checked(path, 'val')
    assert plan.digest == sweep.plans[3].digest

    for role in ('test', 'corpus'):
        with pytest.raises(ProtocolError) as exc:
            load_plan_checked(path, role)
        assert 'forbidden inside an ADR-019 sweep' in str(exc.value)


def test_discover_partition_path_prefers_repeat_dir_and_refuses_dual_files(sweep):
    # a canonical fold-level record must NOT shadow the repeat record
    save_plan(os.path.join(sweep.root, 'fold0', 'partition.json'),
              build_plan(_universe(), 0, split_seed=42, split_stratify='sex'))
    found = discover_partition_path(sweep.stage2)
    assert found == repeat_partition_path(sweep.root, 0, 0)

    # both flavours in the SAME governing directory is ambiguous
    dev = repeat_partition_path(sweep.root, 0, 0, dev_smoke=True)
    save_plan(dev, sweep.plans[0])
    with pytest.raises(ProtocolError) as exc:
        discover_partition_path(sweep.stage2)
    assert 'BOTH partition.json and partition.dev.json' in str(exc.value)


def test_parse_repeat_arm_from_path_and_output_containment(sweep):
    arm, repeat = parse_repeat_arm_from_path(sweep.stage2)
    assert (arm, repeat) == ('baseline', 0)
    assert repeat_index_from_path(
        repeat_partition_path(sweep.root, 0, 2)) == 2

    inside = assert_output_dir_contained(
        os.path.join(sweep.stage2, 'nested'), sweep.stage2)
    assert inside.startswith(os.path.realpath(sweep.stage2))
    with pytest.raises(ProtocolError) as exc:
        assert_output_dir_contained('/tmp/elsewhere', sweep.stage2)
    assert 'OUTSIDE the ADR-019 arm directory' in str(exc.value)

    with pytest.raises(ProtocolError):
        parse_repeat_arm_from_path(os.path.join(sweep.root, 'fold0',
                                                'partition.json'))


def test_probe_and_visualize_checkpoint_partition_mismatch_or_missing_digest_aborts(
        sweep):
    plan = sweep.plans[2]
    good = SimpleNamespace(partition_digest=plan.digest)
    verify_checkpoint_partition(good, plan, strict_missing=True)

    with pytest.raises(ProtocolError) as exc:
        verify_checkpoint_partition(
            SimpleNamespace(partition_digest='0' * 64), plan,
            strict_missing=True)
    assert 'leaks them into the probe' in str(exc.value)

    with pytest.raises(ProtocolError):
        verify_checkpoint_partition(SimpleNamespace(), plan,
                                    strict_missing=True)
    # outside a sweep a missing digest is tolerated (legacy Stage-1 ckpt)
    verify_checkpoint_partition(SimpleNamespace(), plan, strict_missing=False)


def test_downstream_and_kfold_guards_refuse_adr019_roots(sweep, tmp_path):
    with pytest.raises(ProtocolError) as exc:
        assert_not_adr019_downstream(
            os.path.join(sweep.stage2, 'checkpoints', 'checkpoint-0149.pth'))
    assert 'development sweep' in str(exc.value)

    # the legacy --root layout is caught through the fold ancestor
    assert find_repeats_manifest(os.path.join(sweep.root, 'fold0')) is not None
    # an unrelated tree passes
    plain = tmp_path / 'plain' / 'fold0' / 'stage3'
    plain.mkdir(parents=True)
    assert find_repeats_manifest(str(plain)) is None
    assert_not_adr019_downstream(str(plain))


# --------------------------------------------------------------------------- #
# I5/I6: aggregation statistics
# --------------------------------------------------------------------------- #
def test_repeat_aggregate_is_pure_numpy_and_matches_analytical_nadeau_bengio():
    import evaluation.repeat_aggregate as mod
    source = open(mod.__file__).read()
    assert 'import torch' not in source
    assert 'from runners' not in source
    assert 'from data' not in source

    deltas = [0.02, 0.04, 0.01, 0.03, 0.05]
    val_counts = [14, 14, 14, 14, 14]
    train_counts = [97] * 5
    got = nadeau_bengio(deltas, val_counts, train_counts)
    rho = float(np.mean([v / t for v, t in zip(val_counts, train_counts)]))
    sd = float(np.std(deltas, ddof=1))
    expected = float(np.mean(deltas)) / math.sqrt((1 / 5 + rho) * sd ** 2)
    assert got['rho_nb'] == pytest.approx(rho)
    assert got['t_corr'] == pytest.approx(expected)
    assert got['df'] == 4

    # a 27-test fold has n_train = 98 -> a slightly different correction
    got27 = nadeau_bengio(deltas, [14] * 5, [98] * 5)
    assert got27['rho_nb'] == pytest.approx(14 / 98)

    # scorable deficit (13 of 14) uses the REALIZED count
    got_def = nadeau_bengio(deltas, [13] * 5, train_counts)
    assert got_def['rho_nb'] == pytest.approx(13 / 97)


def test_finite_refusal_and_incomplete_repeat_refusal():
    with pytest.raises(AggregationError) as exc:
        repeat_summary([0.1, float('nan')], arm='a')
    assert 'Non-finite scores' in str(exc.value)

    with pytest.raises(AggregationError) as exc:
        aggregate_repeats(metric='m', direction='higher', baseline='b',
                          arm_repeat_metrics={'b': [1.0] * 5,
                                              'a': [1.0] * 4})
    assert 'same number of repeats' in str(exc.value)

    with pytest.raises(AggregationError):
        aggregate_repeats(metric='m', direction='sideways', baseline='b',
                          arm_repeat_metrics={'b': [1.0] * 5})


def test_metric_direction_sign_alignment_and_win_count():
    higher = paired_gain([0.3] * 5, [0.2] * 5, 'higher')
    lower = paired_gain([0.3] * 5, [0.2] * 5, 'lower')
    assert higher['mean_delta'] == pytest.approx(0.1)
    assert higher['win_count'] == 5
    assert lower['mean_delta'] == pytest.approx(-0.1)
    assert lower['win_count'] == 0


def test_unique_subject_averaging_prevents_duplicate_weighting():
    arm = [{'F001': 0.5, 'M001': 0.1}, {'F001': 0.7, 'M001': 0.3}]
    base = [{'F001': 0.1, 'M001': 0.1}, {'F001': 0.3, 'M001': 0.3}]
    boot = unique_subject_bootstrap(arm, base, 'higher', arm='a', n_boot=500)
    assert boot['n_unique_subjects'] == 2
    assert boot['n_subject_repeat_pairs'] == 4
    # F001 gains +0.4 on both repeats, M001 gains 0.0 -> median of [+0.4, 0.0]
    assert boot['median_delta'] == pytest.approx(0.2)


def test_aggregate_repeats_reports_arm_summaries_and_paired_block():
    block = aggregate_repeats(
        metric='r_masked', direction='higher', baseline='base',
        arm_repeat_metrics={'base': [0.10, 0.12, 0.11, 0.13, 0.10],
                            'arm_a': [0.20, 0.22, 0.21, 0.23, 0.20]},
        arm_repeat_subject_metrics={
            'base': [{'F001': 0.1, 'M001': 0.1}] * 5,
            'arm_a': [{'F001': 0.2, 'M001': 0.2}] * 5},
        val_counts={'base': [14] * 5, 'arm_a': [14] * 5},
        train_counts=[97] * 5)
    assert block['n_repeats'] == DEV_REPEATS
    assert block['arms']['arm_a']['mean'] == pytest.approx(0.212)
    comparison = block['comparisons']['arm_a']
    assert comparison['against'] == 'base'
    assert comparison['mean_delta'] == pytest.approx(0.1)
    assert comparison['win_count'] == 5
    assert comparison['nadeau_bengio']['df'] == 4
    assert comparison['unique_subject_bootstrap']['n_unique_subjects'] == 2


def test_direction_resolution_known_key_defaults_and_component_refusal():
    from runners.run_aggregate_repeats import resolve_direction

    assert resolve_direction('r_masked', 'auto') == 'higher'
    assert resolve_direction('mse', 'auto') == 'lower'
    assert resolve_direction('components.mse_resp', 'auto') == 'lower'
    with pytest.raises(ProtocolError) as exc:
        resolve_direction('components.foo', 'auto')
    assert 'has no normative direction' in str(exc.value)
    with pytest.raises(ProtocolError) as exc:
        resolve_direction('r_masked', 'lower')
    assert 'contradicts the direction' in str(exc.value)


def test_stage2_val_metric_must_be_an_unweighted_component(sweep):
    from runners.run_aggregate_repeats import collect_val

    with pytest.raises(ProtocolError) as exc:
        collect_val(sweep.manifest, sweep.root, 0, 'baseline', 0,
                    'criterion_value')
    assert 'loss-weighted training objective' in str(exc.value)

    with pytest.raises(ProtocolError):
        collect_val(sweep.manifest, sweep.root, 0, 'baseline', 0, 'r_masked')


def _write_probe(sweep, arm, *, masking='tir 3/36 resp 0/50',
                 streams=('tir', 'resp')):
    """Write a minimal ADR-019 probe report for every repeat of ``arm``."""
    base = {'seed': 0, 'repeats': 5, 'pretext_band': '0.10,0.60',
            'target_norm': 'per_clip', 'input_size': 112,
            'data_set': 'tir_roi', 'probe_subjects': '',
            'probe_max_clips': 0, 'data_max_sessions': None,
            'data_max_entries': None, 'data_max_clips': None,
            'subset_applied': False, 'resp_probe': 'hidden',
            'kept_resp': 0.0, 'exempt_budget': False,
            'pin_single_carrier': 'none', 'split': 'val', 'fold': 0,
            'streams': list(streams), 'masking': masking}
    for repeat, plan in enumerate(sweep.plans):
        stage2 = repeat_arm_stage2_dir(sweep.root, 0, arm, repeat)
        os.makedirs(stage2, exist_ok=True)
        per_subject = {subject: {'r_masked': 0.1 + 0.01 * repeat}
                       for subject in plan.roles['val']}
        record = dict(base, repeat=repeat, arm_name=arm,
                      partition_digest=plan.digest,
                      checkpoint_partition_digest=plan.digest,
                      scorable_val_subjects=sorted(per_subject),
                      scored_val_subjects=sorted(per_subject),
                      unscored_val_subjects=[],
                      val_scorable_count=len(per_subject),
                      per_subject=per_subject)
        with open(os.path.join(stage2, 'recon_val.json'), 'w') as handle:
            json.dump(record, handle)


def test_probe_masking_must_match_only_within_a_stream_set(sweep, tmp_path):
    """`pin_masking` encodes the stream set, so ablations may differ (I5)."""
    import runners.run_aggregate_repeats as agg

    _write_probe(sweep, 'baseline', masking='tir 3/36 resp 0/50')
    # same streams, different pinned masks -> refused
    _write_probe(sweep, 'arm_same', masking='tir 30/36 resp 0/50')
    with pytest.raises(SystemExit) as exc:
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--metric', 'r_masked', '--baseline', 'baseline',
                  '--arms', 'baseline,arm_same'])
    assert 'probe `masking` captions differ' in str(exc.value)

    # a different stream set necessarily has a different caption -> allowed
    _write_probe(sweep, 'arm_three', masking='tir 3/36 rgb2d 6/36 resp 0/50',
                 streams=('tir', 'rgb2d', 'resp'))
    assert agg.main(['--exp_root', sweep.root, '--fold', '0',
                     '--metric', 'r_masked', '--baseline', 'baseline',
                     '--arms', 'baseline,arm_three']) == 0


# --------------------------------------------------------------------------- #
# Criterion 1: seed schedule
# --------------------------------------------------------------------------- #
def test_val_seed_schedule_and_stride_guard():
    assert val_seed_for_repeat(42, 0, 1000) == 42
    assert val_seed_for_repeat(42, 4, 1000) == 4042
    with pytest.raises(ProtocolError):
        val_seed_for_repeat(42, 0, stride=2)      # must be >= K = 5
    with pytest.raises(ProtocolError):
        val_seed_for_repeat(42, DEV_REPEATS, 1000)


def test_manifest_roundtrip_records_the_full_contract(sweep):
    manifest = load_repeats_manifest(repeats_manifest_path(sweep.root, 0))
    assert manifest['schema'] == 'adr-019/repeats_manifest/1'
    assert manifest['adr'] == 'ADR-019'
    assert manifest['stage'] == 'stage2'
    assert manifest['report_poolable'] is False
    assert len(manifest['repeats']) == DEV_REPEATS
    assert [entry['repeat'] for entry in manifest['repeats']] == list(
        range(DEV_REPEATS))
    assert manifest['val_seed_stride'] == 1000
    assert manifest['test_digest'] == test_role_digest(
        sweep.plans[0].roles['test'])


# --------------------------------------------------------------------------- #
# Regression tests for runner plumbing, stage2_val, I1/I6/I8 guards
# --------------------------------------------------------------------------- #
def test_common_args_preserves_resume_and_repeat_routing(sweep, monkeypatch,
                                                         tmp_path):
    import argparse
    from runners._common import (add_common_args, add_protocol_args,
                                 add_repeat_args, load_or_create_plan,
                                 resolve_repeat_stage2_output_dir)

    ambient = str(tmp_path / 'ambient_out')
    monkeypatch.setenv('OUTPUT_DIR', ambient)
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    add_protocol_args(parser)
    add_repeat_args(parser)
    args = parser.parse_args(['--exp_root', sweep.root, '--fold', '0',
                              '--repeat', '1', '--arm_name', 'lr_low'])
    # --resume must still exist for auto_load_model / checkpoints
    assert hasattr(args, 'resume')
    # Ambient $OUTPUT_DIR must be ignored in repeat mode
    routed = resolve_repeat_stage2_output_dir(args)
    assert routed == repeat_arm_stage2_dir(sweep.root, 0, 'lr_low', 1)
    assert routed != ambient

    # Explicit --output_dir outside stage2/ must abort
    bad_args = parser.parse_args(['--exp_root', sweep.root, '--fold', '0',
                                  '--repeat', '1', '--arm_name', 'lr_low',
                                  '--output_dir', str(tmp_path / 'escape')])
    with pytest.raises(SystemExit):
        resolve_repeat_stage2_output_dir(bad_args)

    # load_or_create_plan: repeat mode refuses --val_seed and --eval_freq 0
    bad_seed = parser.parse_args(['--exp_root', sweep.root, '--fold', '0',
                                  '--repeat', '0', '--val_seed', '7'])
    with pytest.raises(SystemExit):
        load_or_create_plan(bad_seed)
    bad_freq = parser.parse_args(['--exp_root', sweep.root, '--fold', '0',
                                  '--repeat', '0', '--eval_freq', '0'])
    with pytest.raises(SystemExit):
        load_or_create_plan(bad_freq)

    # Namespace without repeat attributes (e.g. run_waveform) must not raise
    plain_root = str(tmp_path / 'plain_adr001')
    save_plan(os.path.join(plain_root, 'fold0', 'partition.json'),
              sweep.plans[0])
    plain_ns = SimpleNamespace(exp_root=plain_root, fold=0, dev_smoke=False)
    loaded = load_or_create_plan(plain_ns)
    assert loaded.digest == sweep.plans[0].digest


def test_verify_repeat_plan_refuses_dev_smoke_mismatch(sweep):
    dev_plan = build_plan(_universe(), 0, split_seed=42, split_stratify='sex',
                          val_seed=42, dev_smoke=True)
    with pytest.raises(ProtocolError) as exc:
        verify_repeat_plan(sweep.manifest, 0, dev_plan)
    assert 'dev_smoke' in str(exc.value)


def _write_val_arm(sweep, arm, *, mse_offset=0.0, rule='fixed_epoch',
                   policy='constant_budget', mask_base=1337,
                   clip_delta=0, val_subj_delta=0):
    from protocol import append_jsonl, make_eval_record, write_json, write_selection
    for repeat, plan in enumerate(sweep.plans):
        stage2 = repeat_arm_stage2_dir(sweep.root, 0, arm, repeat)
        os.makedirs(stage2, exist_ok=True)
        # Per-repeat variation in clips & realized subjects (Repeat 2 has 13/14)
        realized = (13 if repeat == 2 else 14) + val_subj_delta
        clips = 200 + 17 * repeat + clip_delta
        rec = make_eval_record(
            epoch=9, value_kind='joint_loss',
            criterion_value=0.5 + mse_offset,
            counts={'clips': clips, 'subjects': len(plan.roles['val']),
                    'val_subjects_realized': realized},
            seed={'val_seed': plan.val_seed, 'mask_base': mask_base},
            components={'mse_resp': 0.40 + 0.01 * repeat + mse_offset,
                        'mse_tir': 0.20},
            pinned={'tir': 0.1, 'resp': 0.0},
            role_digest=plan.digest)
        append_jsonl(os.path.join(stage2, 'metrics.jsonl'), rec)
        write_selection(os.path.join(stage2, 'selection.json'), {
            'schema': 'adr-001/selection/1',
            'rule': rule,
            'eval_freq': 5,
            'selected_epoch': 9,
            'criterion': 'joint_loss',
            'direction': 'min',
            'criterion_value': 0.5 + mse_offset,
            'n_evals': 2,
            'partition_digest': plan.digest,
        })
        write_json(os.path.join(stage2, 'masking.json'), {
            'policy': {'name': policy},
        })


def test_stage2_val_end_to_end_aggregation_and_cross_arm_parity(sweep):
    import runners.run_aggregate_repeats as agg

    _write_val_arm(sweep, 'baseline', mse_offset=0.0)
    _write_val_arm(sweep, 'better', mse_offset=-0.05)

    # Full 5-repeat stage2_val aggregation with per-repeat val_seed, clips, and
    # Repeat-2 scorable deficit (13/14) must succeed.
    assert agg.main(['--exp_root', sweep.root, '--fold', '0',
                     '--mode', 'stage2_val',
                     '--metric', 'components.mse_resp',
                     '--baseline', 'baseline',
                     '--arms', 'baseline,better']) == 0
    out = json.load(open(os.path.join(
        sweep.root, 'fold0', 'report', 'repeats_comparison.json')))
    assert out['direction'] == 'lower'
    assert out['comparisons']['better']['mean_delta'] == pytest.approx(0.05)
    assert out['comparisons']['better']['win_count'] == 5

    # Cross-arm selection rule mismatch must abort
    _write_val_arm(sweep, 'bad_rule', rule='best_val')
    with pytest.raises(SystemExit) as exc:
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--mode', 'stage2_val', '--metric', 'components.mse_resp',
                  '--baseline', 'baseline', '--arms', 'baseline,bad_rule'])
    assert 'selection.rule differs across arms' in str(exc.value)

    # Cross-arm policy mismatch must abort
    _write_val_arm(sweep, 'bad_policy', policy='different_policy')
    with pytest.raises(SystemExit) as exc:
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--mode', 'stage2_val', '--metric', 'components.mse_resp',
                  '--baseline', 'baseline', '--arms', 'baseline,bad_policy'])
    assert 'masking policy differs' in str(exc.value)

    # Cross-arm counts.clips mismatch within a repeat must abort
    _write_val_arm(sweep, 'bad_clips', clip_delta=5)
    with pytest.raises(SystemExit) as exc:
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--mode', 'stage2_val', '--metric', 'components.mse_resp',
                  '--baseline', 'baseline', '--arms', 'baseline,bad_clips'])
    assert 'counts.clips' in str(exc.value)

    # criterion_value must be refused at CLI level
    with pytest.raises(SystemExit):
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--mode', 'stage2_val', '--metric', 'criterion_value',
                  '--baseline', 'baseline', '--arms', 'baseline,better'])


def test_stage2_probe_refuses_subset_nan_and_supports_dev_smoke(sweep,
                                                                tmp_path):
    import runners.run_aggregate_repeats as agg

    _write_probe(sweep, 'baseline')
    _write_probe(sweep, 'capped')
    # Mark subset_applied on one repeat -> production must refuse
    p0 = os.path.join(repeat_arm_stage2_dir(sweep.root, 0, 'capped', 0),
                      'recon_val.json')
    rec = json.load(open(p0))
    rec['subset_applied'] = True
    json.dump(rec, open(p0, 'w'))
    with pytest.raises(SystemExit):
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--metric', 'r_masked', '--baseline', 'baseline',
                  '--arms', 'baseline,capped'])

    # Inject NaN on one subject -> must refuse
    _write_probe(sweep, 'nan_arm')
    p1 = os.path.join(repeat_arm_stage2_dir(sweep.root, 0, 'nan_arm', 1),
                      'recon_val.json')
    rec1 = json.load(open(p1))
    first_subj = next(iter(rec1['per_subject']))
    rec1['per_subject'][first_subj]['r_masked'] = float('nan')
    json.dump(rec1, open(p1, 'w'))
    with pytest.raises(SystemExit) as exc:
        agg.main(['--exp_root', sweep.root, '--fold', '0',
                  '--metric', 'r_masked', '--baseline', 'baseline',
                  '--arms', 'baseline,nan_arm'])
    assert 'non-finite' in str(exc.value).lower()

    # Dev-smoke with subset_applied=True and strict scored subset succeeds
    dev_root = str(tmp_path / 'dev_smoke_root')
    dev_plans = build_repeat_plans(_universe(), 0, split_seed=42,
                                   split_stratify='sex', stride=1000,
                                   dev_smoke=True)
    for r, plan in enumerate(dev_plans):
        save_plan(repeat_partition_path(dev_root, 0, r, dev_smoke=True), plan)
    dev_manifest = to_manifest(dev_plans, split_seed=42, split_stratify='sex',
                               stride=1000)
    save_repeats_manifest(repeats_manifest_path(dev_root, 0, dev_smoke=True),
                          dev_manifest)
    for arm, shift in (('base', 0.0), ('alt', 0.05)):
        for r, plan in enumerate(dev_plans):
            stage2 = repeat_arm_stage2_dir(dev_root, 0, arm, r)
            os.makedirs(stage2, exist_ok=True)
            scorable = sorted(plan.roles['val'])
            scored = scorable[:5]
            per_subj = {s: {'r_masked': 0.2 + shift} for s in scored}
            json.dump({
                'seed': 0, 'repeats': 5, 'pretext_band': '0.10,0.60',
                'target_norm': 'per_clip', 'input_size': 112,
                'data_set': 'tir_roi', 'probe_subjects': '',
                'probe_max_clips': 5, 'data_max_sessions': 4,
                'data_max_entries': None, 'data_max_clips': 2,
                'subset_applied': True, 'resp_probe': 'hidden',
                'kept_resp': 0.0, 'exempt_budget': False,
                'pin_single_carrier': 'none', 'split': 'val', 'fold': 0,
                'streams': ['tir', 'resp'], 'masking': 'tir 3/36 resp 0/50',
                'repeat': r, 'arm_name': arm,
                'partition_digest': plan.digest,
                'checkpoint_partition_digest': plan.digest,
                'scorable_val_subjects': scorable,
                'scored_val_subjects': scored,
                'unscored_val_subjects': [],
                'val_scorable_count': len(scorable),
                'per_subject': per_subj,
            }, open(os.path.join(stage2, 'recon_val.json'), 'w'))
    assert agg.main(['--exp_root', dev_root, '--fold', '0',
                     '--metric', 'r_masked', '--baseline', 'base',
                     '--arms', 'base,alt', '--dev_smoke']) == 0
    dev_out = json.load(open(os.path.join(
        dev_root, 'fold0', 'report', 'repeats_comparison.dev.json')))
    assert dev_out['dev_smoke'] is True
    assert dev_out['report_poolable'] is False
    assert dev_out['arms']['base']['val_subjects_realized'] == [5.0] * 5


def test_eval_recon_and_visualize_block_corpus_without_partition_flag(sweep):
    import runners.run_eval_recon as eval_recon
    import runners.run_visualize_pretrain as viz

    ckpt = os.path.join(sweep.stage2, 'checkpoints', 'checkpoint-0001.pth')
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    open(ckpt, 'wb').close()

    with pytest.raises(SystemExit) as exc:
        eval_recon.main(['--checkpoint', ckpt, '--split', 'corpus'])
    assert 'forbidden inside an ADR-019 sweep' in str(exc.value)

    with pytest.raises(SystemExit) as exc:
        viz.main(['--checkpoint', ckpt, '--split', 'corpus'])
    assert 'forbidden inside an ADR-019 sweep' in str(exc.value)


def test_kfold_pooler_refuses_adr019_in_both_exp_root_and_legacy_root_modes(
        sweep):
    from runners.run_evaluate_kfold import _refuse_adr019_roots

    with pytest.raises(SystemExit):
        _refuse_adr019_roots(
            SimpleNamespace(exp_root=sweep.root, root='', run_prefix=''), [0])

    with pytest.raises(SystemExit):
        _refuse_adr019_roots(
            SimpleNamespace(exp_root='', root=os.path.join(sweep.root, 'fold0'),
                            run_prefix='repeat'), [0, 1])
