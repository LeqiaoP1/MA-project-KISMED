"""Create the ADR-001 partition record for one fold (write-once, D4).

The record is what Stage 2, Stage 3 and the evaluator share, so it can also be
created before any training — the case that matters for a from-scratch baseline,
which has no Stage-2 run to inherit it from.

Usage (from ``code/``)::

    python runners/run_partition.py --exp_root ../output/protocol_v1 \\
        --fold 0 --data_set tir_roi --raw_root $RAW_DATA_PATH

    # ADR-019: materialize the five repeat partitions, then the manifest last
    python runners/run_partition.py --exp_root ../output/dev_repeats/exp \\
        --fold 0 --emit_repeats --data_set tir_roi --raw_root $RAW_DATA_PATH

    # inspect the corpus without writing anything
    python runners/run_partition.py --fold 0 --data_set tir_roi \\
        --raw_root $RAW_DATA_PATH --dry_run
"""
import argparse
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.universe import (available_data_sets, corpus_sessions,
                           corpus_subjects, resolve_corpus)
from protocol import (DEFAULT_VAL_SEED_STRIDE, DEV_REPEATS, K, ProtocolError,
                      build_plan, build_repeat_plans, load_plan,
                      repeat_partition_path, repeats_manifest_path, save_plan,
                      save_repeats_manifest, to_manifest, val_seed_for_repeat)

__all__ = ['get_args', 'main']


def get_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        'ADR-001 partition record', add_help=True,
        description='Derive the train/val/test roles of one fold from the '
                    'corpus and write <exp_root>/fold<k>/partition.json once.')
    parser.add_argument('--exp_root', default='', type=str,
                        help='experiment root; the record goes to '
                             '<exp_root>/fold<k>/partition.json. Required '
                             'unless --dry_run.')
    parser.add_argument('--fold', default=0, type=int,
                        help=f'fold index in [0, {K}); block k is the test role')
    parser.add_argument('--split_seed', default=42, type=int,
                        help='partition seed (ADR-001 I2)')
    parser.add_argument('--split_stratify', default='sex', type=str,
                        choices=['none', 'sex'],
                        help="partition strategy; 'sex' shuffles within each "
                             'stratum and interleaves proportionally')
    parser.add_argument('--val_seed', default=None, type=int,
                        help='seed of the validation draw (default: split_seed)')
    parser.add_argument('--data_set', default='tir_roi', type=str,
                        choices=list(available_data_sets()),
                        help='dataset family that defines the subject universe')
    parser.add_argument('--raw_root', default=None, type=str,
                        help='raw BP4D+ tree (default: $RAW_DATA_PATH)')
    parser.add_argument('--dev_smoke', action='store_true', default=False,
                        help='report, instead of refusing, a corpus that cannot '
                             'hold the 70/10/20 shares. The record is written to '
                             'partition.dev.json and can never be pooled.')
    parser.add_argument('--emit_repeats', action='store_true', default=False,
                        help='ADR-019: write the R=5 repeat partitions '
                             '(<exp_root>/fold<k>/repeat<r>/partition[.dev].json) '
                             'first and repeats_manifest[.dev].json last. '
                             '--val_seed is then the BASE seed of Repeat 0.')
    parser.add_argument('--val_seed_stride', default=DEFAULT_VAL_SEED_STRIDE,
                        type=int,
                        help=f'ADR-019: spacing S between repeat validation '
                             f'seeds, s_val + r*S (default '
                             f'{DEFAULT_VAL_SEED_STRIDE}; must be >= K={K}). '
                             f'Ignored without --emit_repeats.')
    parser.add_argument('--dry_run', action='store_true', default=False,
                        help='print the partition and exit without writing')
    return parser.parse_args(argv)


def _git_head(repo_root: str) -> str:
    try:
        out = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'],
                             cwd=repo_root, capture_output=True, text=True,
                             check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'


def _writer(args, stage: str) -> dict:
    return {'stage': stage, 'argv': sys.argv[1:],
            'git': _git_head(os.path.dirname(os.path.dirname(
                os.path.dirname(os.path.abspath(__file__)))))}


def _print_plan(plan) -> None:
    print(f'[partition] fold {plan.fold}/{plan.n_folds}: '
          + ', '.join(f'{role}={plan.counts[role]}' for role in plan.roles)
          + f'  share='
          + '/'.join(f'{plan.share[role]:.3f}' for role in ('train', 'val', 'test')))
    print(f'[partition] digest {plan.digest}  universe digest '
          f'{plan.universe_digest[:16]}')


def emit_repeats(args, universe, name: str) -> int:
    """ADR-019: write the five repeat partitions, then the manifest last.

    The order is the commit protocol (I3): a crash between the two leaves no
    manifest, and the generator simply re-runs. The manifest is never written
    before every partition exists, so a reader can never see a sweep that
    claims five repeats while one is missing.
    """
    plans = build_repeat_plans(
        universe, args.fold, split_seed=args.split_seed,
        split_stratify=args.split_stratify, base_val_seed=args.val_seed,
        stride=args.val_seed_stride, dev_smoke=args.dev_smoke)
    print(f'[partition] ADR-019 sweep: R={DEV_REPEATS} repeats of fold '
          f'{plans[0].fold}/{plans[0].n_folds}, stride '
          f'{args.val_seed_stride}')
    for repeat, plan in enumerate(plans):
        print(f'[partition] repeat{repeat}: val_seed '
              f'{val_seed_for_repeat(plans[0].val_seed, repeat, args.val_seed_stride)}'
              f'  '
              + ', '.join(f'{role}={plan.counts[role]}' for role in plan.roles)
              + f'  digest {plan.digest[:12]}')

    if args.dry_run:
        print('[partition] --dry_run: nothing written')
        return 0

    writer = _writer(args, 'run_partition:emit_repeats')
    manifest = to_manifest(plans, split_seed=args.split_seed,
                           split_stratify=args.split_stratify,
                           stride=args.val_seed_stride, writer=writer)
    # 1) every repeat partition first (write-once, digest-checked)
    paths = []
    for repeat, plan in enumerate(plans):
        path = repeat_partition_path(args.exp_root, plan.fold, repeat,
                                     args.dev_smoke)
        existed = os.path.exists(path)
        try:
            save_plan(path, plan, writer=writer)
        except ProtocolError as exc:
            raise SystemExit(f'[partition] {exc}') from None
        print(f'[partition] {"reused" if existed else "wrote"} {path}')
        paths.append(path)
    # 2) the manifest LAST: the commit marker of the sweep
    manifest_path = repeats_manifest_path(args.exp_root, plans[0].fold,
                                          args.dev_smoke)
    existed = os.path.exists(manifest_path)
    try:
        stored = save_repeats_manifest(manifest_path, manifest, writer=writer)
    except ProtocolError as exc:
        raise SystemExit(f'[partition] {exc}') from None
    print(f'[partition] {"reused" if existed else "wrote"} {manifest_path} '
          f'({len(stored["repeats"])} repeats, test digest '
          f'{stored["test_digest"][:12]})')
    # read back: a sweep that cannot be re-read is not a sweep
    from protocol import load_repeat_plan
    for repeat in range(DEV_REPEATS):
        load_repeat_plan(args.exp_root, plans[0].fold, repeat,
                         dev_smoke=args.dev_smoke)
    return 0


def main(argv=None) -> int:
    args = get_args(argv)
    if not args.dry_run and not args.exp_root:
        raise SystemExit('--exp_root is required unless --dry_run.')

    root, name = resolve_corpus(args)
    sessions = corpus_sessions(root, name)
    universe = corpus_subjects(raw_root=root, data_set=name)
    print(f'[partition] data_set={name} universe={len(universe)} subject(s), '
          f'{len(sessions)} usable session(s) under {root}')

    if args.emit_repeats:
        return emit_repeats(args, universe, name)

    plan = build_plan(universe, args.fold, split_seed=args.split_seed,
                      split_stratify=args.split_stratify,
                      val_seed=args.val_seed, dev_smoke=args.dev_smoke)
    _print_plan(plan)

    if args.dry_run:
        print('[partition] --dry_run: nothing written')
        return 0

    rel = os.path.join('fold%d' % plan.fold,
                       'partition.dev.json' if plan.dev_smoke else 'partition.json')
    path = os.path.join(args.exp_root, rel)
    writer = _writer(args, 'run_partition')
    existed = os.path.exists(path)
    try:
        stored = save_plan(path, plan, writer=writer)
    except ProtocolError as exc:
        raise SystemExit(f'[partition] {exc}') from None
    print(f'[partition] {"reused" if existed else "wrote"} {path} '
          f'(digest {stored.digest})')
    if load_plan(path).digest != plan.digest:          # read-back check
        raise SystemExit('[partition] read-back mismatch; the record is unusable')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
