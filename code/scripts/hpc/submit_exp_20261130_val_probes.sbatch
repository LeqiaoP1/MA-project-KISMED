#!/usr/bin/env bash
# EXP-20261130-01 — Fold-0 `val` probe matrix (Layer 1 of the protocol of record:
# code/notes/plan/experiments/exp_20261130_adr017_low_sigweight_flat_masked_span.md).
#
# WHY A BATCH JOB: the zero-shot probes are GPU work. They must NOT run on a
# login node -- the `log*` hosts share ONE communal T4 with other tenants and
# kill terminal-attached processes on session teardown with no traceback
# (notes/spec/04_configs_and_execution.md §4.2.1).
#
# Scores the SAME five conditions on the SAME 14 `val` subjects for every arm, so
# `scripts/project/compare_recon_arms.py` gets a per-clip PAIRED comparison:
#
#   respmax_masked_span   --resp_probe masked_span --kept_tir 0.111 --kept_resp 0.40
#   mid_masked_span       --resp_probe masked_span --kept_tir 0.139 --kept_resp 0.30
#   mode1                 --resp_probe hidden      --kept_tir 1.0   --kept_resp 0.0
#   remote_sensing        --resp_probe hidden      --kept_tir 1.0   --exempt_budget
#   remote_sensing_tir_rolled   … plus --ablate_stream tir --ablate_mode roll
#
# ROLE. `run_eval_recon.py --split` accepts only {test, corpus}, so the `val` role
# is expressed as `--split corpus --subjects <14 val ids>` read from the fold-0
# partition. `--subjects` refuses ids outside the evaluated role, so this cannot
# leak a train/test subject (ADR-001).
#
# MASK IDENTITY. `--gap_min_tokens 63 --gap_max_tokens 125` are passed EXPLICITLY
# so the masked_span probes are the same masks for every arm, including arms whose
# checkpoint did not record bounds (a `scattered` arm refuses the probe without
# them). `--batch_size 16 --seed 0` pin the clip order and the placement draws.
#
# Env overrides:
#   ARMS      arms to score, space separated (default: "N1 M0 C1")
#   CKPT_N1   new arm endpoint      (default: the EXP-20261130-01 fold-0 run)
#   CKPT_M0   ADR-017 anchor        (default: exp_20261127_adr017_tir_resp fold 0)
#   CKPT_C1   flat-E_warm scattered (default: exp_20261129_adr007_curric_c1_ewarm0 fold 0)
#   CKPT_D1   decomposition arm D1   (default: exp_20261130_adr017_d1_ewarm0 fold 0)
#   CKPT_D2   decomposition arm D2   (default: exp_20261130_adr017_d2_lam02 fold 0)
#   PARTITION_JSON  fold-0 partition.json the 14 `val` ids are read from (NOT
#                   `PARTITION`, which is an ambient site variable = the queue name)
#   OUT_DIR   results root          (default: $PROJ_DIR/output/eval/exp_20261130_adr017_lowsigw_fold0/val)
#   REPEATS   mask draws per clip   (default: 5)
#   BATCH     eval batch size       (default: 16)
#   SMOKE     1 = plumbing check only: 8 clips, one arm (default: 0)
#   CONDS     conditions to score, space separated (default: all five). Split
#             them across two jobs when one arm cannot finish in a 25-min slot
#             (measured: M0 24:10, C1 23:01 for all five on 1,194 val clips).
#
# Submit FROM code/:
#   sbatch scripts/hpc/submit_exp_20261130_val_probes.sbatch
#   sbatch --dependency=afterany:<last-chain-job> scripts/hpc/submit_exp_20261130_val_probes.sbatch
#SBATCH --job-name=e1130_val
#SBATCH --partition=acc_short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/e1130_val_%j.out
#SBATCH --error=logs/e1130_val_%j.err

set -euo pipefail

if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/scripts/env_hpc.sh" ]; then
    ENV_SH="$SLURM_SUBMIT_DIR/scripts/env_hpc.sh"
else
    ENV_SH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env_hpc.sh"
fi
# shellcheck disable=SC1090
source "$ENV_SH"
activate_project_env
cd "$CODE_DIR"

mkdir -p logs

SCRATCH="${WORK_SCRATCH:-/work/scratch/ne95ocyg}"
# NOTE: `PARTITION` is an AMBIENT site variable here (measured: PARTITION=gpu in
# the job environment) and is also the Slurm queue name, so the fold partition
# path must NOT be read from it -- use PARTITION_JSON.
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
    ARMS="${SMOKE_ARMS:-M0}"
    EXTRA=(--max_clips 8)
else
    ARMS="${ARMS:-N1 M0 C1}"
    EXTRA=(--max_clips 0)
fi
CKPT_N1="${CKPT_N1:-$SCRATCH/exp_20261130_adr017_lowsigw_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth}"
CKPT_M0="${CKPT_M0:-$SCRATCH/exp_20261127_adr017_tir_resp/fold0/stage2/checkpoints/checkpoint-0149.pth}"
CKPT_C1="${CKPT_C1:-$SCRATCH/exp_20261129_adr007_curric_c1_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth}"
CKPT_D1="${CKPT_D1:-$SCRATCH/exp_20261130_adr017_d1_ewarm0/fold0/stage2/checkpoints/checkpoint-0149.pth}"
CKPT_D2="${CKPT_D2:-$SCRATCH/exp_20261130_adr017_d2_lam02/fold0/stage2/checkpoints/checkpoint-0149.pth}"
PARTITION_JSON="${PARTITION_JSON:-$SCRATCH/pretrain/adr008_2stream_fold0/fold0/partition.json}"
# ROLE selects the ADR-001 role: `val` = the selection role (repeated looks allowed);
# `test` = the report-time role (protocol: ONE read of the single winning arm --
# scoring it for several arms turns it into a selection set and must be recorded
# as a protocol deviation in the eval record).
ROLE="${ROLE:-val}"
case "$ROLE" in
    val|test) : ;;
    *) echo "[e1130] ROLE must be 'val' or 'test', got '$ROLE'" >&2; exit 2 ;;
esac
OUT_DIR="${OUT_DIR:-${PROJ_DIR}/output/eval/exp_20261130_adr017_lowsigw_fold0/$ROLE}"
REPEATS="${REPEATS:-5}"
BATCH="${BATCH:-16}"
GAP_MIN="${GAP_MIN:-63}"
GAP_MAX="${GAP_MAX:-125}"
ALL_CONDS="respmax_masked_span mid_masked_span mode1 remote_sensing remote_sensing_tir_rolled"
CONDS="${CONDS:-$ALL_CONDS}"

echo "[e1130] job ${SLURM_JOB_ID:-local} on $(hostname) at $(date +%T)"
echo "[e1130] role    : $ROLE"
echo "[e1130] arms    : $ARMS"
echo "[e1130] conds   : $CONDS"
echo "[e1130] out     : $OUT_DIR"
echo "[e1130] smoke   : $SMOKE  extra=${EXTRA[*]}"
echo "[e1130] partition.json: $PARTITION_JSON"
python -c "import torch;print('[e1130] cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

# ---- role-scoped subject selection -------------------------------------------
# val  : the 14 ids are read from the fold-0 partition (never hand-typed) and passed
#        through --subjects under --split corpus (the runner has no 'val' choice).
# test : no --subjects filter; the runner scores the weight checkpoint's held-out role.
[ -f "$PARTITION_JSON" ] || { echo "[e1130] partition json not found: $PARTITION_JSON" >&2; exit 2; }
if [ "$ROLE" = "val" ]; then
    VAL_SUBJECTS=$(python - "$PARTITION_JSON" <<'PY'
import json, sys
roles = json.load(open(sys.argv[1]))['roles']
val = list(roles['val'])
print(','.join(val))
PY
)
    N_VAL=$(printf '%s' "$VAL_SUBJECTS" | tr ',' '\n' | grep -c .)
    echo "[e1130] val subjects: $N_VAL -> $VAL_SUBJECTS"
    [ "$N_VAL" -eq 14 ] || { echo "[e1130] expected 14 val subjects, got $N_VAL" >&2; exit 2; }
    SELECT_ARGS=(--split corpus --subjects "$VAL_SUBJECTS")
else
    echo "[e1130] role=test: --split test, no --subjects filter (held-out test subjects only)"
    SELECT_ARGS=(--split test)
fi

# ---- per-arm checkpoint resolution -------------------------------------------
ckpt_for() {
    case "$1" in
        N1) printf '%s' "$CKPT_N1" ;;
        M0) printf '%s' "$CKPT_M0" ;;
        C1) printf '%s' "$CKPT_C1" ;;
        D1) printf '%s' "$CKPT_D1" ;;
        D2) printf '%s' "$CKPT_D2" ;;
        *)  echo "[e1130] unknown arm '$1'" >&2; return 1 ;;
    esac
}

if [ "$SMOKE" = "1" ]; then
    echo "[e1130] SMOKE mode: ${ARMS} with --max_clips 8 (plumbing check only)"
fi

rc_total=0
for ARM in $ARMS; do
    CKPT=$(ckpt_for "$ARM") || exit 2
    if [ ! -f "$CKPT" ]; then
        echo "[e1130] ARM $ARM: checkpoint missing -> $CKPT" >&2
        echo "[e1130] (the chain has not reached epoch 149 yet; resubmit later)" >&2
        exit 3
    fi
    ARM_OUT="$OUT_DIR/${ROLE}_$ARM"
    mkdir -p "$ARM_OUT"
    echo "================ arm $ARM ($ROLE) ================"
    echo "[e1130] ckpt: $CKPT"
    sha256sum "$CKPT" | tee "$ARM_OUT/checkpoint.sha256"

    COMMON=(--checkpoint "$CKPT" "${SELECT_ARGS[@]}"
            --repeats "$REPEATS" --batch_size "$BATCH"
            --preload --seed 0 --device cuda --pretext_metrics "${EXTRA[@]}")

    run() {  # run <log-name> <label> <out.json> [extra args...]
        local name="$1" label="$2" out="$3"; shift 3
        echo "[e1130] $(date +%T) START $ARM/$name"
        python -u runners/run_eval_recon.py "${COMMON[@]}" "$@" \
            --label "$label" --out "$ARM_OUT/$out" > "$ARM_OUT/$name.log" 2>&1
        local rc=$?
        echo "[e1130] $(date +%T) END   $ARM/$name rc=$rc -> $ARM_OUT/$name.log"
        return $rc
    }

    MASKED=(--resp_probe masked_span --gap_min_tokens "$GAP_MIN" --gap_max_tokens "$GAP_MAX")
    rc=0
    for COND in $CONDS; do
        case "$COND" in
            respmax_masked_span)
                run respmax_masked_span "e1130_${ARM}_val_respmax" respmax_masked_span_fold0.json \
                    "${MASKED[@]}" --interp_baseline --kept_tir 0.111 --kept_resp 0.40 || rc=$? ;;
            mid_masked_span)
                run mid_masked_span "e1130_${ARM}_val_mid" mid_masked_span_fold0.json \
                    "${MASKED[@]}" --interp_baseline --kept_tir 0.139 --kept_resp 0.30 || rc=$? ;;
            mode1)
                run mode1 "e1130_${ARM}_val_mode1" mode1_fold0.json \
                    --resp_probe hidden --kept_tir 1.0 --kept_resp 0.0 || rc=$? ;;
            remote_sensing)
                run remote_sensing "e1130_${ARM}_val_remote" remote_sensing_fold0.json \
                    --resp_probe hidden --kept_tir 1.0 --exempt_budget || rc=$? ;;
            remote_sensing_tir_rolled)
                run remote_sensing_tir_rolled "e1130_${ARM}_val_rolled" remote_sensing_tir_rolled_fold0.json \
                    --resp_probe hidden --kept_tir 1.0 --exempt_budget \
                    --ablate_stream tir --ablate_mode roll || rc=$? ;;
            *)
                echo "[e1130] unknown COND '$COND' (allowed: $ALL_CONDS)" >&2; rc=4 ;;
        esac
        [ $rc -eq 0 ] || { echo "[e1130] stopping arm $ARM after rc=$rc on $COND"; break; }
    done

    echo "[e1130] arm $ARM finished rc=$rc"
    rc_total=$(( rc_total + rc ))
done

echo "[e1130] DONE rc=$rc_total at $(date +%T)"
ls -l "$OUT_DIR"/*/ 2>/dev/null || true
exit $rc_total
