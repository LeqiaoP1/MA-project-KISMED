"""ADR-019 pure-NumPy aggregation of repeated validation results.

This module deliberately imports **only** NumPy and the standard library: it is
the statistical core of the sweep report and must stay unit-testable without
torch, a corpus or a dataset. All I/O, provenance checks and layout rules live
in ``runners/run_aggregate_repeats.py``.

The statistics implement ADR-019 section 2.1:

* repeat-level ``mean / SD / median / min / max`` and the per-repeat vector;
* the sign-aligned paired gain ``Δ_r`` against the baseline arm and the win
  count ``W`` out of ``R``;
* a co-primary unique-subject paired bootstrap CI (every subject enters with
  weight 1, never once per repeat it appears in);
* the Nadeau & Bengio (2003) resampled paired t-statistic with ``R - 1``
  degrees of freedom, using *realized* validation counts.

Sign convention: ``Δ_r > 0`` always means "arm ``a`` is better than the
baseline", whatever the metric's direction. The direction is declared by the
study protocol (``'higher'`` or ``'lower'``); this module never guesses it.
"""
import math
from typing import Dict, List, Mapping, Optional, Sequence

import numpy as np

__all__ = ['AggregationError', 'repeat_summary', 'paired_gain',
           'unique_subject_bootstrap', 'nadeau_bengio', 'aggregate_repeats']


class AggregationError(ValueError):
    """An aggregation input that cannot produce a well-defined statistic."""


def _finite(value: float, *, arm: str, repeat: int,
            subject: Optional[str] = None) -> float:
    """Coerce to ``float`` and refuse ``NaN``/``Inf`` (ADR-019 I6)."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        where = f' ({subject})' if subject is not None else ''
        raise AggregationError(
            f'arm {arm!r} repeat {repeat}{where}: metric is not a number '
            f'({value!r}); a non-numeric score cannot be aggregated.') from None
    if not math.isfinite(number):
        where = f' subject {subject!r}' if subject is not None else ''
        raise AggregationError(
            f'arm {arm!r} repeat {repeat}{where}: metric is {number!r}. '
            f'Non-finite scores make median, SD, and t_corr undefined, so the '
            f'comparison is refused (ADR-019 I6).')
    return number


def _check_direction(direction: str) -> str:
    text = str(direction or '').strip().lower()
    if text not in ('higher', 'lower'):
        raise AggregationError(
            f'metric_direction must be "higher" or "lower"; got {direction!r}. '
            f'A study declares its direction in the pre-registered protocol.')
    return text


def repeat_summary(values: Sequence[float], *, arm: str = '') -> Dict:
    """``mean / SD / median / min / max`` plus the per-repeat vector."""
    arr = np.asarray([_finite(v, arm=arm, repeat=r)
                      for r, v in enumerate(values)], dtype=np.float64)
    if arr.size == 0:
        raise AggregationError(f'arm {arm!r}: no repeats to summarise.')
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        'per_repeat': [float(v) for v in arr],
        'mean': float(arr.mean()),
        'sd': sd,
        'median': float(np.median(arr)),
        'min': float(arr.min()),
        'max': float(arr.max()),
        'n_repeats': int(arr.size),
    }


def paired_gain(arm_values: Sequence[float], baseline_values: Sequence[float],
                direction: str, *, arm: str = '') -> Dict:
    """Sign-aligned paired gain ``Δ_r`` (positive = improvement)."""
    if len(arm_values) != len(baseline_values):
        raise AggregationError(
            f'arm {arm!r} has {len(arm_values)} repeat(s) but the baseline has '
            f'{len(baseline_values)}; a paired comparison needs one value per '
            f'repeat.')
    sign = 1.0 if _check_direction(direction) == 'higher' else -1.0
    deltas = []
    for repeat, (value, base) in enumerate(zip(arm_values, baseline_values)):
        arm_value = _finite(value, arm=arm, repeat=repeat)
        base_value = _finite(base, arm='baseline', repeat=repeat)
        deltas.append(sign * (arm_value - base_value))
    arr = np.asarray(deltas, dtype=np.float64)
    sd = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        'delta_per_repeat': [float(v) for v in arr],
        'mean_delta': float(arr.mean()),
        'sd_delta': sd,
        'win_count': int((arr > 0).sum()),
        'n_repeats': int(arr.size),
    }


def unique_subject_bootstrap(arm_subject_metrics: Sequence[Mapping[str, float]],
                             baseline_subject_metrics: Sequence[Mapping[str, float]],
                             direction: str, *, arm: str = '',
                             seed: int = 0, n_boot: int = 2000) -> Optional[Dict]:
    """Co-primary unique-subject paired bootstrap over Δ of subject means.

    Each subject is averaged over the repeats in which it was scored, then
    enters the bootstrap exactly once (weight 1). Returns ``None`` when no
    subject is scored in both arms.
    """
    if len(arm_subject_metrics) != len(baseline_subject_metrics):
        raise AggregationError(
            f'arm {arm!r}: {len(arm_subject_metrics)} repeat(s) of per-subject '
            f'scores vs {len(baseline_subject_metrics)} for the baseline.')
    sign = 1.0 if _check_direction(direction) == 'higher' else -1.0
    arm_pool: Dict[str, List[float]] = {}
    base_pool: Dict[str, List[float]] = {}
    for repeat, (arm_rows, base_rows) in enumerate(
            zip(arm_subject_metrics, baseline_subject_metrics)):
        for subject, value in (arm_rows or {}).items():
            arm_pool.setdefault(str(subject), []).append(
                _finite(value, arm=arm, repeat=repeat, subject=str(subject)))
        for subject, value in (base_rows or {}).items():
            base_pool.setdefault(str(subject), []).append(
                _finite(value, arm='baseline', repeat=repeat,
                        subject=str(subject)))
    common = sorted(set(arm_pool) & set(base_pool))
    if not common:
        return None
    deltas = np.asarray([
        sign * (float(np.mean(arm_pool[u])) - float(np.mean(base_pool[u])))
        for u in common], dtype=np.float64)
    overlap = {
        'n_unique_subjects': int(len(common)),
        'n_subject_repeat_pairs': int(sum(len(arm_pool[u]) for u in common)),
        'max_repeats_per_subject': int(max(len(arm_pool[u]) for u in common)),
    }
    if deltas.size < 2:
        return {'median_delta': float(deltas[0]), 'lo': float('nan'),
                'hi': float('nan'), 'n_boot': 0,
                **overlap, 'note': 'one subject: no bootstrap interval'}
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, deltas.size, size=(int(n_boot), deltas.size))
    boot = np.median(deltas[idx], axis=1)
    return {
        'median_delta': float(np.median(deltas)),
        'lo': float(np.percentile(boot, 2.5)),
        'hi': float(np.percentile(boot, 97.5)),
        'n_boot': int(n_boot),
        **overlap,
    }


def nadeau_bengio(deltas: Sequence[float], val_counts: Sequence[float],
                  train_counts: Sequence[float]) -> Dict:
    """Approximate overlap-corrected paired t-statistic (df = R - 1)."""
    if not (len(deltas) == len(val_counts) == len(train_counts)):
        raise AggregationError(
            f'Nadeau-Bengio needs one delta, one realized validation count and '
            f'one training count per repeat; got {len(deltas)}, '
            f'{len(val_counts)}, {len(train_counts)}.')
    if len(deltas) < 2:
        raise AggregationError('Nadeau-Bengio needs at least 2 repeats.')
    arr = np.asarray([float(v) for v in deltas], dtype=np.float64)
    if not np.isfinite(arr).all():
        raise AggregationError('Nadeau-Bengio deltas must be finite.')
    ratios = []
    for repeat, (n_val, n_train) in enumerate(zip(val_counts, train_counts)):
        if float(n_train) <= 0 or float(n_val) < 0:
            raise AggregationError(
                f'repeat {repeat}: n_val={n_val}, n_train={n_train} cannot '
                f'form the overlap ratio.')
        ratios.append(float(n_val) / float(n_train))
    rho = float(np.mean(ratios))
    var = float(arr.var(ddof=1))
    mean = float(arr.mean())
    # A spread below float noise is a ZERO between-repeat spread: the statistic
    # is then mathematically infinite, which must not be reported as a huge
    # finite 1e16.
    if var <= (1e-12 * max(1.0, abs(mean))) ** 2:
        t_corr = (math.copysign(math.inf, mean) if mean != 0.0
                  else float('nan'))
    else:
        denom = math.sqrt((1.0 / len(arr) + rho) * var)
        t_corr = mean / denom
    return {
        't_corr': float(t_corr),
        'df': int(len(arr) - 1),
        'rho_nb': rho,
        'mean_delta': mean,
        'sd_delta': math.sqrt(var),
        'approximate': True,
    }


def aggregate_repeats(*, metric: str, direction: str, baseline: str,
                      arm_repeat_metrics: Mapping[str, Sequence[float]],
                      arm_repeat_subject_metrics: Optional[
                          Mapping[str, Sequence[Mapping[str, float]]]] = None,
                      val_counts: Optional[Mapping[str, Sequence[float]]] = None,
                      train_counts: Optional[Sequence[float]] = None,
                      unscored_val_subjects: Optional[
                          Mapping[str, Sequence[Sequence[str]]]] = None,
                      seed: int = 0, n_boot: int = 2000) -> Dict:
    """Full ADR-019 comparison block for every arm against ``baseline``.

    :param arm_repeat_metrics: ``{arm: [M_0, ..., M_{R-1}]}``.
    :param arm_repeat_subject_metrics: optional ``{arm: [{subject: m}, ...]}``
        (``stage2_probe`` only); enables the co-primary bootstrap.
    :param val_counts: optional ``{arm: [n_val_realized_r]}``; defaults to the
        manifest's per-repeat validation counts.
    :param train_counts: manifest ``n_train`` per repeat (overlap correction).
    """
    direction = _check_direction(direction)
    if baseline not in arm_repeat_metrics:
        raise AggregationError(
            f'baseline arm {baseline!r} has no metrics; compared arms are '
            f'{sorted(arm_repeat_metrics)}.')
    lengths = {arm: len(values) for arm, values in arm_repeat_metrics.items()}
    if len(set(lengths.values())) != 1:
        raise AggregationError(
            f'every arm must contribute the same number of repeats; got '
            f'{lengths}. An incomplete sweep is not comparable (ADR-019 I5).')
    n_repeats = max(lengths.values())

    base_values = list(arm_repeat_metrics[baseline])
    base_subjects = (list(arm_repeat_subject_metrics[baseline])
                     if arm_repeat_subject_metrics and
                     baseline in arm_repeat_subject_metrics else None)

    arms_block: Dict[str, Dict] = {}
    comparisons: Dict[str, Dict] = {}
    for arm in sorted(arm_repeat_metrics):
        values = list(arm_repeat_metrics[arm])
        block = repeat_summary(values, arm=arm)
        block['val_subjects_realized'] = (
            [float(v) for v in val_counts[arm]] if val_counts and
            arm in val_counts else None)
        block['unscored_val_subjects'] = (
            [list(subjects) for subjects in unscored_val_subjects[arm]]
            if unscored_val_subjects and arm in unscored_val_subjects else None)
        arms_block[arm] = block
        if arm == baseline:
            continue
        comparison = paired_gain(values, base_values, direction, arm=arm)
        counts = (val_counts[arm] if val_counts and arm in val_counts
                  else [float('nan')] * n_repeats)
        trains = list(train_counts) if train_counts else [float('nan')] * n_repeats
        if all(math.isfinite(float(c)) for c in counts) and \
                all(math.isfinite(float(c)) for c in trains):
            comparison['nadeau_bengio'] = nadeau_bengio(
                comparison['delta_per_repeat'], counts, trains)
        else:
            comparison['nadeau_bengio'] = None
        if arm_repeat_subject_metrics and base_subjects is not None and \
                arm in arm_repeat_subject_metrics:
            comparison['unique_subject_bootstrap'] = unique_subject_bootstrap(
                list(arm_repeat_subject_metrics[arm]), base_subjects, direction,
                arm=arm, seed=seed, n_boot=n_boot)
        else:
            comparison['unique_subject_bootstrap'] = None
        comparisons[arm] = {'against': baseline, **comparison}
    return {
        'metric': str(metric),
        'direction': direction,
        'baseline': baseline,
        'n_repeats': int(n_repeats),
        'arms': arms_block,
        'comparisons': comparisons,
        'seed': int(seed),
        'n_boot': int(n_boot),
    }
