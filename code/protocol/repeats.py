"""ADR-019 — repeated single-fold Stage-2 validation partitions.

ADR-019 layers ``R = 5`` independent, sex-stratified ``70/10`` ``train``/``val``
draws inside one locked outer fold on top of ADR-001's `FoldPlan`. This module is
the *only* place that knows the sweep layout:

    <exp_root>/fold<k>/
        repeats_manifest[.dev].json        # write-once commit marker (last)
        repeat<r>/partition[.dev].json     # ADR-001 schema, one per repeat
        arms/<arm_name>/repeat<r>/stage2/  # per-arm, per-repeat run dir
        report/repeats_comparison[.dev].json

Everything here is pure Python + NumPy (via `plan`): no torch, no dataset
import, so the gates can be unit-tested without a corpus.

Materialisation order matters (ADR-019 I3): all five partition records are
written first and the manifest last, so a crash between the two leaves a
directory with no commit marker and the generator can simply be re-invoked. A
manifest without a matching repeat partition, or a partition whose digest
disagrees with the manifest, is a hard `ProtocolError`: two arms must never
believe different subjects are held out.
"""
import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .constants import (DEFAULT_VAL_SEED, DEFAULT_VAL_SEED_STRIDE, DEV_REPEATS,
                        K, ROLES, SCHEMA_REPEATS_MANIFEST, SPLIT_STRATEGIES)
from .plan import (FoldPlan, ProtocolError, build_plan, canonical_json,
                   load_plan)

__all__ = [
    'repeat_partition_path', 'repeats_manifest_path', 'repeat_arm_stage2_dir',
    'repeats_report_path', 'val_seed_for_repeat', 'test_role_digest',
    'build_repeat_plans', 'to_manifest', 'manifest_digest',
    'save_repeats_manifest', 'load_repeats_manifest', 'verify_repeat_plan',
    'load_repeat_plan', 'find_repeats_manifest', 'discover_partition_path',
    'parse_repeat_arm_from_path', 'repeat_index_from_path',
    'assert_output_dir_contained', 'verify_checkpoint_partition',
    'assert_role_allowed_under_repeats', 'assert_not_adr019_downstream',
    'load_plan_checked', 'is_adr019_manifest',
]

MANIFEST_FILENAMES: Tuple[str, ...] = ('repeats_manifest.json',
                                       'repeats_manifest.dev.json')
_FOLD_RE = re.compile(r'^fold(\d+)$')
_REPEAT_RE = re.compile(r'^repeat(\d+)$')
_ADR019_ROLES_BLOCKED = ('test', 'corpus')


# --------------------------------------------------------------------------- #
# naming & seeds
# --------------------------------------------------------------------------- #
def repeats_manifest_path(exp_root: str, fold: int, dev_smoke: bool = False) -> str:
    """``<exp_root>/fold<k>/repeats_manifest[.dev].json``."""
    name = ('repeats_manifest.dev.json' if dev_smoke
            else 'repeats_manifest.json')
    return os.path.join(exp_root, f'fold{int(fold)}', name)


def repeat_partition_path(exp_root: str, fold: int, repeat: int,
                          dev_smoke: bool = False) -> str:
    """``<exp_root>/fold<k>/repeat<r>/partition[.dev].json``."""
    _check_repeat(repeat)
    name = 'partition.dev.json' if dev_smoke else 'partition.json'
    return os.path.join(exp_root, f'fold{int(fold)}', f'repeat{int(repeat)}', name)


def repeat_arm_stage2_dir(exp_root: str, fold: int, arm_name: str,
                          repeat: int) -> str:
    """``<exp_root>/fold<k>/arms/<arm>/repeat<r>/stage2`` (I8 containment)."""
    _check_repeat(repeat)
    arm = str(arm_name or '').strip()
    if not arm:
        raise ProtocolError(
            '--arm_name is required in ADR-019 repeat mode: every per-repeat '
            'artifact must live under <exp_root>/fold<k>/arms/<arm_name>/'
            'repeat<r>/stage2/.')
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', arm):
        raise ProtocolError(
            f'--arm_name {arm!r} must match [A-Za-z0-9][A-Za-z0-9_.-]* so it '
            f'can be a single path component.')
    return os.path.join(exp_root, f'fold{int(fold)}', 'arms', arm,
                        f'repeat{int(repeat)}', 'stage2')


def repeats_report_path(exp_root: str, fold: int, dev_smoke: bool = False) -> str:
    """``<exp_root>/fold<k>/report/repeats_comparison[.dev].json``."""
    name = ('repeats_comparison.dev.json' if dev_smoke
            else 'repeats_comparison.json')
    return os.path.join(exp_root, f'fold{int(fold)}', 'report', name)


def val_seed_for_repeat(base_val_seed: int, repeat: int,
                        stride: int = DEFAULT_VAL_SEED_STRIDE) -> int:
    """``s_val^(r) = s_val + r * S`` (ADR-019 section 2.1, step 3)."""
    _check_repeat(repeat)
    if int(stride) < K:
        raise ProtocolError(
            f'--val_seed_stride must be >= K={K} so a repeat seed can never '
            f'collide with ADR-001\'s `val_seed + fold` window; got {stride}.')
    return int(base_val_seed) + int(repeat) * int(stride)


def test_role_digest(subjects: Iterable[str]) -> str:
    """SHA-256 over the sorted test block (``test_digest`` in the manifest)."""
    return hashlib.sha256(
        canonical_json(sorted(str(s) for s in subjects))).hexdigest()


test_role_digest.__test__ = False  # helper name starts with test_; never a pytest case


def _check_repeat(repeat: Any) -> int:
    try:
        value = int(repeat)
    except (TypeError, ValueError):
        raise ProtocolError(f'repeat must be an integer; got {repeat!r}') from None
    if not 0 <= value < DEV_REPEATS:
        raise ProtocolError(
            f'repeat must be in [0, {DEV_REPEATS}) (ADR-019 fixes R='
            f'{DEV_REPEATS}); got {repeat!r}')
    return value


# --------------------------------------------------------------------------- #
# construction
# --------------------------------------------------------------------------- #
def build_repeat_plans(universe: Sequence[str], fold: int, *,
                       split_seed: Optional[int] = None,
                       split_stratify: str = 'none',
                       base_val_seed: Optional[int] = None,
                       stride: int = DEFAULT_VAL_SEED_STRIDE,
                       dev_smoke: bool = False) -> List[FoldPlan]:
    """Build the ``R`` repeat plans of one outer fold (ADR-019 section 2.1).

    Repeat 0 uses the base validation seed, so it is **canonically identical**
    to ADR-001's Fold-``k`` partition (same ``roles``, ``counts`` and
    ``plan.digest``) and every existing ADR-001 consumer keeps working.

    :raises ProtocolError: if any two repeats disagree about the test block, or
        repeat 0 drifts from the canonical ADR-001 plan.
    """
    stratify = str(split_stratify or 'none').strip().lower()
    if stratify not in SPLIT_STRATEGIES:
        raise ProtocolError(
            f'split_stratify must be one of {SPLIT_STRATEGIES}; got '
            f'{split_stratify!r}')
    base = (int(base_val_seed) if base_val_seed is not None
            else int(split_seed) if split_seed is not None
            else int(DEFAULT_VAL_SEED))

    plans: List[FoldPlan] = []
    for repeat in range(DEV_REPEATS):
        plans.append(build_plan(
            universe, int(fold), split_seed=split_seed,
            split_stratify=stratify,
            val_seed=val_seed_for_repeat(base, repeat, stride),
            dev_smoke=bool(dev_smoke)))

    first = plans[0]
    reference = test_role_digest(first.roles['test'])
    for repeat, plan in enumerate(plans):
        if plan.fold != first.fold or plan.n_folds != first.n_folds:
            raise ProtocolError(
                f'repeat {repeat} landed on fold {plan.fold}/{plan.n_folds}; '
                f'every repeat of a sweep must use the same outer fold.')
        if test_role_digest(plan.roles['test']) != reference:
            raise ProtocolError(
                f'repeat {repeat} has a different test block than repeat 0; '
                f'ADR-019 I1 locks one outer test block across all repeats.')
        if plan.universe_digest != first.universe_digest:
            raise ProtocolError(
                f'repeat {repeat} was built from a different subject universe.')

    canonical = build_plan(universe, int(fold), split_seed=split_seed,
                           split_stratify=stratify, val_seed=base,
                           dev_smoke=bool(dev_smoke))
    if plans[0].digest != canonical.digest:
        raise ProtocolError(
            f'repeat 0 (digest {plans[0].digest[:12]}) is not the canonical '
            f'ADR-001 fold partition ({canonical.digest[:12]}); the base '
            f'validation seed must reproduce ADR-001 exactly.')
    return plans


def to_manifest(plans: Sequence[FoldPlan], *,
                split_seed: Optional[int] = None,
                split_stratify: str = 'none',
                stride: int = DEFAULT_VAL_SEED_STRIDE,
                writer: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Serialise the five repeat plans into ``repeats_manifest.json``."""
    plans = list(plans)
    if len(plans) != DEV_REPEATS:
        raise ProtocolError(
            f'the manifest describes exactly R={DEV_REPEATS} repeats; got '
            f'{len(plans)}.')
    first = plans[0]
    if str(split_stratify or 'none').strip().lower() not in SPLIT_STRATEGIES:
        raise ProtocolError(
            f'split_stratify must be one of {SPLIT_STRATEGIES}; got '
            f'{split_stratify!r}')
    return {
        'schema': SCHEMA_REPEATS_MANIFEST,
        'adr': 'ADR-019',
        'stage': 'stage2',
        'report_poolable': False,
        'fold': int(first.fold),
        'n_folds': int(first.n_folds),
        'n_repeats': DEV_REPEATS,
        'split_seed': None if split_seed is None else int(split_seed),
        'split_stratify': str(split_stratify or 'none').strip().lower(),
        'val_seed_stride': int(stride),
        'universe': {'size': len(first.universe),
                     'digest': first.universe_digest},
        'test_digest': test_role_digest(first.roles['test']),
        'repeats': [
            {
                'repeat': repeat,
                'val_seed': int(plan.val_seed),
                'digest': plan.digest,
                'counts': dict(plan.counts),
                'share': {role: round(plan.share[role], 4) for role in ROLES},
            }
            for repeat, plan in enumerate(plans)
        ],
        'dev_smoke': bool(first.dev_smoke),
        'writer': dict(writer or {}),
    }


def manifest_digest(manifest: Mapping[str, Any]) -> str:
    """Digest of the manifest payload **excluding** ``writer`` provenance."""
    payload = {k: v for k, v in dict(manifest).items() if k != 'writer'}
    return hashlib.sha256(canonical_json(payload)).hexdigest()


def save_repeats_manifest(path: str, manifest: Mapping[str, Any],
                          writer: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """Write the manifest **once**; an existing one must agree byte-for-byte.

    The manifest is the commit marker of a sweep, so a second writer that
    disagrees about any digest aborts instead of overwriting history.
    """
    payload = dict(manifest)
    payload.setdefault('writer', {})
    if writer:
        payload['writer'] = dict(writer)
    text = json.dumps(payload, indent=2, sort_keys=True) + '\n'
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)

    def _reuse() -> Dict[str, Any]:
        existing = load_repeats_manifest(path)
        if manifest_digest(existing) != manifest_digest(payload):
            raise ProtocolError(
                f'{path} already records a different sweep '
                f'(digest {manifest_digest(existing)[:12]} vs '
                f'{manifest_digest(payload)[:12]}). Two writers disagree about '
                f'the repeat partitions; keep one --exp_root per sweep or use '
                f'a fresh one.')
        return existing

    if os.path.exists(path):
        return _reuse()

    tmp = f'{path}.{os.getpid()}.tmp'
    with open(tmp, 'w') as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(tmp, path)              # atomic; fails if the file appeared
    except FileExistsError:
        return _reuse()
    except OSError:                     # filesystem without hard links
        try:
            with open(path, 'x') as handle:
                handle.write(text)
        except FileExistsError:
            return _reuse()
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return payload


def load_repeats_manifest(path: str) -> Dict[str, Any]:
    """Read and structurally validate a ``repeats_manifest.json``."""
    try:
        with open(path) as handle:
            manifest = json.load(handle)
    except FileNotFoundError:
        raise ProtocolError(
            f'no ADR-019 sweep manifest at {path}. Materialize the repeats '
            f'first with `runners/run_partition.py --emit_repeats`.') from None
    except json.JSONDecodeError as exc:
        raise ProtocolError(f'{path} is not valid JSON ({exc}).') from None
    if not isinstance(manifest, dict):
        raise ProtocolError(
            f'{path} must hold a JSON object; got {type(manifest).__name__}.')
    is_adr019_manifest(manifest, path)
    return manifest


def is_adr019_manifest(manifest: Mapping[str, Any], path: str = '') -> bool:
    """Assert the manifest is an ADR-019 Stage-2 sweep record; return ``True``."""
    where = f'{path}: ' if path else ''
    if manifest.get('schema') != SCHEMA_REPEATS_MANIFEST:
        raise ProtocolError(
            f'{where}unknown repeats-manifest schema '
            f'{manifest.get("schema")!r}; this code writes and reads '
            f'{SCHEMA_REPEATS_MANIFEST!r} only.')
    if manifest.get('adr') != 'ADR-019' or manifest.get('stage') != 'stage2':
        raise ProtocolError(
            f'{where}manifest must carry adr="ADR-019" and stage="stage2"; '
            f'got adr={manifest.get("adr")!r}, stage={manifest.get("stage")!r}.')
    if manifest.get('report_poolable') is not False:
        raise ProtocolError(
            f'{where}an ADR-019 sweep is never poolable; '
            f'report_poolable must be false.')
    repeats = manifest.get('repeats')
    if not isinstance(repeats, list) or len(repeats) != DEV_REPEATS:
        raise ProtocolError(
            f'{where}manifest must list exactly R={DEV_REPEATS} repeats; got '
            f'{len(repeats) if isinstance(repeats, list) else repeats!r}.')
    for index, entry in enumerate(repeats):
        if not isinstance(entry, Mapping) or entry.get('repeat') != index:
            raise ProtocolError(
                f'{where}repeat entry {index} is missing or out of order.')
        if not entry.get('digest'):
            raise ProtocolError(f'{where}repeat entry {index} has no digest.')
    return True


# --------------------------------------------------------------------------- #
# verification
# --------------------------------------------------------------------------- #
def verify_repeat_plan(manifest: Mapping[str, Any], repeat: int, plan: FoldPlan, *,
                       expected_split_seed: Optional[int] = None,
                       expected_split_stratify: Optional[str] = None,
                       source: str = '') -> None:
    """Assert ``plan`` is exactly repeat ``repeat`` of ``manifest`` (I3)."""
    where = f'{source}: ' if source else ''
    index = _check_repeat(repeat)
    entry = manifest['repeats'][index]
    if bool(manifest.get('dev_smoke', False)) != bool(plan.dev_smoke):
        raise ProtocolError(
            f'{where}repeat {index} partition dev_smoke={plan.dev_smoke!r} '
            f'disagrees with the sweep manifest '
            f'(dev_smoke={bool(manifest.get("dev_smoke", False))!r}); '
            f'never mix dev-smoke and production sweep records.')
    if manifest.get('fold') != plan.fold:
        raise ProtocolError(
            f'{where}partition is fold {plan.fold} but the sweep manifest is '
            f'fold {manifest.get("fold")}.')
    if entry.get('digest') != plan.digest:
        raise ProtocolError(
            f'{where}repeat {index} partition digest {plan.digest[:12]} does '
            f'not match the manifest ({str(entry.get("digest"))[:12]}); the '
            f'record was edited or a different universe was used.')
    if int(entry.get('val_seed')) != int(plan.val_seed):
        raise ProtocolError(
            f'{where}repeat {index} was built with val_seed '
            f'{plan.val_seed} but the manifest records '
            f'{entry.get("val_seed")}.')
    if test_role_digest(plan.roles['test']) != manifest.get('test_digest'):
        raise ProtocolError(
            f'{where}repeat {index} has a different test block than the sweep '
            f'manifest; the outer fold is not locked (ADR-019 I1).')
    expected_universe = str((manifest.get('universe') or {}).get('digest') or '')
    if expected_universe and plan.universe_digest != expected_universe:
        raise ProtocolError(
            f'{where}repeat {index} was built from a different subject '
            f'universe than the sweep manifest.')
    if expected_split_seed is not None and plan.split_seed != int(expected_split_seed):
        raise ProtocolError(
            f'{where}--split_seed {expected_split_seed} disagrees with the '
            f'sweep manifest ({manifest.get("split_seed")}). Repeat mode is '
            f'load-only: never re-derive partitions.')
    if expected_split_stratify is not None:
        wanted = str(expected_split_stratify).strip().lower()
        have = str(plan.split_stratify).strip().lower()
        if wanted != have:
            raise ProtocolError(
                f'{where}--split_stratify {wanted!r} disagrees with the sweep '
                f'manifest ({have!r}).')


def load_repeat_plan(exp_root: str, fold: int, repeat: int, *,
                     split_seed: Optional[int] = None,
                     split_stratify: Optional[str] = None,
                     dev_smoke: bool = False) -> Tuple[FoldPlan, Dict[str, Any]]:
    """Load-only: verify repeat ``repeat`` against the sweep manifest (I3).

    Never calls `build_plan`/`save_plan`: a missing manifest or partition is an
    error with the exact command that creates it, not an invitation to split
    the corpus again inside a training run.
    """
    index = _check_repeat(repeat)
    manifest_path = repeats_manifest_path(exp_root, fold, dev_smoke)
    manifest = load_repeats_manifest(manifest_path)
    path = repeat_partition_path(exp_root, fold, index, dev_smoke)
    if not os.path.isfile(path):
        raise ProtocolError(
            f'repeat {index} partition record missing at {path}; the sweep '
            f'manifest exists, so the materialization was interrupted. Re-run '
            f'`runners/run_partition.py --emit_repeats` with identical inputs.')
    plan = load_plan(path)
    verify_repeat_plan(manifest, index, plan, source=path,
                       expected_split_seed=split_seed,
                       expected_split_stratify=split_stratify)
    return plan, manifest


def verify_checkpoint_partition(ckpt_args: Any, plan: FoldPlan, *,
                                strict_missing: bool = True) -> None:
    """A Stage-2 checkpoint may only be probed on its own repeat (I4).

    ``ckpt_args`` is the checkpoint's saved argparse namespace; the digest is
    what `run_pretrain.py` persists as ``args.partition_digest``.
    """
    digest = getattr(ckpt_args, 'partition_digest', None)
    if digest is None:
        if strict_missing:
            raise ProtocolError(
                'the checkpoint carries no `partition_digest`, so it cannot be '
                'paired with an ADR-019 repeat partition. Under ADR-019 '
                'pairing is mandatory (I4); re-train the checkpoint with the '
                'current Stage-2 runner.')
        return
    if str(digest) != plan.digest:
        raise ProtocolError(
            f'the checkpoint was trained on partition {str(digest)[:12]} but '
            f'the evaluation partition is {plan.digest[:12]}; pairing a '
            f'Repeat-0 checkpoint with another repeat\'s validation subjects '
            f'leaks them into the probe (ADR-019 I4).')


# --------------------------------------------------------------------------- #
# discovery / path rules
# --------------------------------------------------------------------------- #
def _split_abs(path: str) -> Tuple[str, Tuple[str, ...]]:
    absolute = os.path.realpath(os.path.abspath(str(path)))
    drive, tail = os.path.splitdrive(absolute)
    parts = tuple(p for p in tail.split(os.sep) if p)
    return drive, parts


def _join(drive: str, parts: Sequence[str]) -> str:
    return os.path.join(drive + os.sep if drive else os.sep, *parts)


def _find_fold_index(parts: Sequence[str]) -> int:
    for index, part in enumerate(parts):
        if _FOLD_RE.match(part):
            return index
    return -1


def find_repeats_manifest(path: str) -> Optional[str]:
    """Nearest ``repeats_manifest[.dev].json`` at or above ``path``.

    Returns ``None`` when the tree is not an ADR-019 sweep. Both manifest
    flavours in the *same* directory is ambiguous (a dev sweep and a production
    sweep must never share a fold directory) and raises `ProtocolError`.
    """
    start = os.path.realpath(os.path.abspath(str(path)))
    if os.path.isfile(start):
        start = os.path.dirname(start)
    current = start
    while True:
        present = [os.path.join(current, name) for name in MANIFEST_FILENAMES
                   if os.path.isfile(os.path.join(current, name))]
        if len(present) > 1:
            raise ProtocolError(
                f'{current} contains BOTH {MANIFEST_FILENAMES[0]} and '
                f'{MANIFEST_FILENAMES[1]}. A dev sweep and a production sweep '
                f'must never share a fold directory; remove the stale one.')
        if present:
            return present[0]
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent


def discover_partition_path(run_dir: str) -> str:
    """Locate the partition record governing ``run_dir`` (ADR-019 I3).

    Under a sweep the *governing logical directory* is ``repeat<r>/`` when the
    run lives in ``arms/<arm>/repeat<r>/…`` and otherwise the fold directory,
    so a repeat run can never silently read the canonical ADR-001 record that
    sits one level higher. Both flavours in that same directory is ambiguous
    and refused; a missing record names both paths that were tried.
    """
    drive, parts = _split_abs(run_dir)
    fold_index = _find_fold_index(parts)
    if fold_index < 0:
        # Legacy / non-fold layout: the record sits in the run directory or one
        # level above it. Same dual-file refusal, so a dev and a production
        # record can never be silently mixed.
        for directory in (os.path.realpath(os.path.abspath(str(run_dir))),
                          os.path.dirname(
                              os.path.realpath(os.path.abspath(str(run_dir))))):
            present = [path for path in
                       (os.path.join(directory, 'partition.json'),
                        os.path.join(directory, 'partition.dev.json'))
                       if os.path.isfile(path)]
            if len(present) > 1:
                raise ProtocolError(
                    f'{directory} contains BOTH partition.json and '
                    f'partition.dev.json. A dev partition and a production '
                    f'partition must never share a directory; remove the stale '
                    f'one.')
            if present:
                return present[0]
        raise ProtocolError(
            f'{run_dir} is not inside a `<exp_root>/fold<k>/` tree and no '
            f'partition record sits in it or one level above. Materialize it '
            f'with `runners/run_partition.py`.')
    fold_parts = parts[:fold_index + 1]
    fold_dir = _join(drive, fold_parts)
    tail = parts[fold_index + 1:]

    governing = fold_dir
    for part in tail:
        match = _REPEAT_RE.match(part)
        if match:
            governing = os.path.join(fold_dir, part)
            break
    else:
        if len(tail) >= 3 and tail[0] == 'arms':
            raise ProtocolError(
                f'{run_dir} looks like an arm run but no `repeat<r>` component '
                f'follows `arms/<arm_name>/`; ADR-019 run directories are '
                f'`<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/`.')

    candidates = [os.path.join(governing, 'partition.json'),
                  os.path.join(governing, 'partition.dev.json')]
    present = [path for path in candidates if os.path.isfile(path)]
    if len(present) > 1:
        raise ProtocolError(
            f'{governing} contains BOTH partition.json and partition.dev.json. '
            f'A dev partition and a production partition must never share a '
            f'directory; remove the stale one.')
    if not present:
        raise ProtocolError(
            f'no partition record for {run_dir}: looked for '
            f'{candidates[0]} and {candidates[1]}. Materialize it with '
            f'`runners/run_partition.py --emit_repeats` (sweep) or '
            f'`runners/run_partition.py` (ADR-001 fold).')
    return present[0]


def repeat_index_from_path(path: str) -> int:
    """``…/repeat<r>/partition[.dev].json`` -> ``r`` (else `ProtocolError`)."""
    directory = os.path.dirname(os.path.realpath(os.path.abspath(str(path))))
    match = _REPEAT_RE.match(os.path.basename(directory))
    if not match:
        raise ProtocolError(
            f'{path} is not inside a `repeat<r>/` directory, so it is not an '
            f'ADR-019 repeat partition. Under a sweep only '
            f'`repeat<r>/partition[.dev].json` records are valid; the canonical '
            f'fold-level record is ADR-001\'s and cannot be paired with a '
            f'sweep.')
    index = int(match.group(1))
    if not 0 <= index < DEV_REPEATS:
        raise ProtocolError(
            f'{path} names repeat {index}; ADR-019 defines R={DEV_REPEATS} '
            f'repeats (0 .. {DEV_REPEATS - 1}).')
    return index


def parse_repeat_arm_from_path(path: str,
                               manifest_path: Optional[str] = None) -> Tuple[str, int]:
    """``…/arms/<arm_name>/repeat<r>/stage2/…`` -> ``(arm_name, r)``.

    The decomposition is purely path-based (plus a digest check by the caller),
    so it stays valid for symlinked run directories after `realpath`.
    """
    drive, parts = _split_abs(path)
    fold_index = _find_fold_index(parts)
    if fold_index < 0:
        raise ProtocolError(
            f'{path} is not inside a `<exp_root>/fold<k>/` tree; an ADR-019 '
            f'artefact must live under '
            f'<exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/.')
    tail = parts[fold_index + 1:]
    if len(tail) < 3 or tail[0] != 'arms':
        raise ProtocolError(
            f'{path} is not under `fold<k>/arms/<arm_name>/repeat<r>/stage2/`; '
            f'found {os.sep.join(tail) or "(nothing)"}.')
    arm_name = tail[1]
    match = _REPEAT_RE.match(tail[2])
    if not match:
        raise ProtocolError(
            f'{path} has no `repeat<r>` component after arms/{arm_name}/; '
            f'expected <exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/.')
    repeat = int(match.group(1))
    if not 0 <= repeat < DEV_REPEATS:
        raise ProtocolError(
            f'{path} names repeat {repeat}; ADR-019 defines R={DEV_REPEATS}.')
    if len(tail) > 3 and tail[3] != 'stage2':
        raise ProtocolError(
            f'{path} is not contained in `.../repeat{repeat}/stage2/`; the '
            f'ADR-019 output contract pins per-arm artefacts under `stage2/` '
            f'(I8).')
    if manifest_path:
        manifest = load_repeats_manifest(manifest_path)
        if manifest.get('fold') is not None:
            fold_match = _FOLD_RE.match(parts[fold_index])
            if fold_match and int(fold_match.group(1)) != int(manifest['fold']):
                raise ProtocolError(
                    f'{path} is fold {fold_match.group(1)} but '
                    f'{manifest_path} describes fold {manifest["fold"]}.')
    return arm_name, repeat


def assert_output_dir_contained(path: str, allowed_root: str, *,
                                label: str = '--output_dir') -> str:
    """Refuse an output path that escapes the arm's ``stage2/`` directory (I8)."""
    real = os.path.realpath(os.path.abspath(str(path)))
    root = os.path.realpath(os.path.abspath(str(allowed_root)))
    try:
        inside = os.path.commonpath([real, root]) == root
    except ValueError:                   # different drives / mixed abs-rel
        inside = False
    if not inside:
        raise ProtocolError(
            f'{label} {path} resolves to {real}, which lies OUTSIDE the '
            f'ADR-019 arm directory {root}. Per-arm, per-repeat artefacts must '
            f'stay under <exp_root>/fold<k>/arms/<arm_name>/repeat<r>/stage2/ '
            f'(I8); pass a path inside it or omit the flag.')
    return real


def assert_role_allowed_under_repeats(manifest_path: str, role: str) -> None:
    """ADR-019 forbids ``test`` and ``corpus`` anywhere inside a sweep (I1)."""
    if str(role).strip().lower() in _ADR019_ROLES_BLOCKED:
        raise ProtocolError(
            f'--split {role} is forbidden inside an ADR-019 sweep '
            f'({manifest_path}). The 20% outer test block is locked for final '
            f'ADR-001 evaluation, and `corpus` includes it; development runs '
            f'may only read the repeat `val` role.')


def assert_not_adr019_downstream(local_path: str, *,
                                 label: str = 'this path') -> None:
    """Refuse a resolved local path that belongs to an ADR-019 sweep (I8)."""
    manifest = find_repeats_manifest(local_path)
    if manifest:
        raise ProtocolError(
            f'{label} {local_path} belongs to the ADR-019 development sweep at '
            f'{manifest}. Sweep artifacts are non-poolable and must be '
            f're-trained under ADR-001 before downstream fine-tuning, 5-fold '
            f'reporting or thesis results (I8).')


def load_plan_checked(partition_path: str, role: str) -> FoldPlan:
    """Load the partition for ``role``, enforcing the ADR-019 sweep rules.

    * Outside a sweep this is exactly `protocol.load_plan`.
    * Inside a sweep only ``repeat<r>/partition[.dev].json`` is accepted; the
      record must match the manifest digest, and ``test``/``corpus`` is refused
      before any data is touched.
    """
    path = os.path.realpath(os.path.abspath(str(partition_path)))
    manifest_path = find_repeats_manifest(os.path.dirname(path))
    if manifest_path is None:
        return load_plan(path)
    manifest = load_repeats_manifest(manifest_path)
    assert_role_allowed_under_repeats(manifest_path, role)
    repeat = repeat_index_from_path(path)
    plan = load_plan(path)
    verify_repeat_plan(manifest, repeat, plan, source=path)
    return plan
