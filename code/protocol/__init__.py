"""ADR-001 implementation: the only place a train/val/test role is computed.

Public API (see `code/notes/plan/features/ADR-001-subject-kfold-plan.md`)::

    from protocol import build_plan, load_plan, save_plan, FoldPlan

Consumers receive a `FoldPlan` and a role name — never a seed, a fold index or a
ratio — so two stages, two arms or a resume cannot disagree about who is held
out. Everything here is pure Python + NumPy: no torch, no dataset import.
"""
from .constants import (CRITERIA, DEFAULT_VAL_SEED, DEFAULT_VAL_SEED_STRIDE,
                        DEV_REPEATS, K, MIN_EVAL_FREQ, PROBE_METRIC_DIRECTIONS,
                        ROLES, ROLE_SHARE, SCHEMA_EVAL, SCHEMA_PARTITION,
                        SCHEMA_REPEATS_COMPARISON, SCHEMA_REPEATS_MANIFEST,
                        SCHEMA_SELECTION, SELECTION_RULES, SHARE_TOLERANCE,
                        SPLIT_STRATEGIES)
from .guards import LeakGuard, assert_roles_disjoint
from .partition import allocate_strata, split_universe, subject_stratum
from .plan import (FoldPlan, ProtocolError, build_plan, canonical_json,
                   load_plan, partition_digest, plan_from_record, save_plan,
                   to_record, validate_plan)
from .records import (append_jsonl, make_eval_record, read_json, read_jsonl,
                      read_selection, write_json, write_selection)
from .repeats import (assert_not_adr019_downstream,
                      assert_output_dir_contained,
                      assert_role_allowed_under_repeats, build_repeat_plans,
                      discover_partition_path, find_repeats_manifest,
                      load_plan_checked, load_repeat_plan, manifest_digest,
                      parse_repeat_arm_from_path, repeat_arm_stage2_dir,
                      repeat_index_from_path, repeat_partition_path,
                      repeats_manifest_path, repeats_report_path,
                      save_repeats_manifest, test_role_digest, to_manifest,
                      val_seed_for_repeat, verify_checkpoint_partition,
                      verify_repeat_plan, load_repeats_manifest)
from .selection import SelectionTracker, val_mask_seed

__all__ = [
    # constants
    'K', 'ROLES', 'ROLE_SHARE', 'SHARE_TOLERANCE', 'MIN_EVAL_FREQ',
    'SPLIT_STRATEGIES', 'CRITERIA', 'SELECTION_RULES', 'DEFAULT_VAL_SEED',
    'SCHEMA_PARTITION', 'SCHEMA_EVAL', 'SCHEMA_SELECTION',
    'DEV_REPEATS', 'DEFAULT_VAL_SEED_STRIDE', 'SCHEMA_REPEATS_MANIFEST',
    'SCHEMA_REPEATS_COMPARISON', 'PROBE_METRIC_DIRECTIONS',
    # plan
    'ProtocolError', 'FoldPlan', 'build_plan', 'validate_plan', 'save_plan',
    'load_plan', 'to_record', 'plan_from_record', 'partition_digest',
    'canonical_json',
    # partition
    'split_universe', 'subject_stratum', 'allocate_strata',
    # selection
    'SelectionTracker', 'val_mask_seed',
    # records
    'write_json', 'read_json', 'append_jsonl', 'read_jsonl',
    'make_eval_record', 'write_selection', 'read_selection',
    # guards
    'assert_roles_disjoint', 'LeakGuard',
    # repeats (ADR-019)
    'repeat_partition_path', 'repeats_manifest_path', 'repeat_arm_stage2_dir',
    'repeats_report_path', 'val_seed_for_repeat', 'test_role_digest',
    'build_repeat_plans', 'to_manifest', 'manifest_digest',
    'save_repeats_manifest', 'load_repeats_manifest', 'verify_repeat_plan',
    'load_repeat_plan', 'find_repeats_manifest', 'discover_partition_path',
    'parse_repeat_arm_from_path', 'repeat_index_from_path',
    'assert_output_dir_contained', 'verify_checkpoint_partition',
    'assert_role_allowed_under_repeats', 'assert_not_adr019_downstream',
    'load_plan_checked',
]
