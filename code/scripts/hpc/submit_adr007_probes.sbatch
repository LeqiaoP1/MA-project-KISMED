#!/usr/bin/env bash
# ADR-007 matched two-stream pure-MSE fold-0 zero-shot probe matrix (EXP-20261128-01).
#
# WHY A BATCH JOB: zero-shot probes are GPU work and must NOT run on a login
# node (AGENTS.md §2; notes/spec/04_configs_and_execution.md §4.2.1).
#
# SUBMIT FROM code/ (so `#SBATCH --output=logs/...` resolves to `code/logs/`
# and `scripts/env_hpc.sh` is found relative to the submit directory):
#     mkdir -p logs && sbatch scripts/hpc/submit_adr007_probes.sbatch
#
# Runs runners/run_eval_recon.py over the exact same five probe conditions
# scored for the ADR-008 fold-0 baseline (multimae_style_panel.md §4),
# sequentially in ONE allocation, each writing its own JSON + log:
#
#   respmax                   --kept_tir 0.111 --kept_resp 0.40 random  (100/100)
#   mid                       --kept_tir 0.139 --kept_resp 0.30 random  (125/75)
#   mode1                     --kept_tir 1.0   --kept_resp 0.0  hidden  (TIR-200)
#   remote_sensing            --kept_tir 1.0   hidden --exempt_budget   (TIR-900)
#   remote_sensing_tir_rolled TIR-900 with TIR rolled 16 frames (content control)
#
# All conditions share --split test --repeats 5 --batch_size 16 --seed 0 --preload
# --pretext_metrics --interp_baseline. Mask identity across arms depends on
# --batch_size and clip ordering (placement_generator is re-seeded per batch in
# run_eval_recon.py), so keep BATCH=16 and optionally set DCKPT to pin the exact
# clip inventory via --data_checkpoint.
#
# Env overrides:
#   CKPT      Stage-2 checkpoint   (default: EXP-20261128-01 fold-0 checkpoint-0149)
#   DCKPT     Optional data ckpt   (if set, passed as --data_checkpoint to pin clip order)
#   OUT_DIR   results directory    (default: output/eval/exp_20261128_adr007_fold0)
#   REPEATS   mask draws per clip  (default: 5)
#   BATCH     eval batch size      (default: 16; must match ADR-008 for paired masks)
#   SEED      RNG seed             (default: 0)
#
#SBATCH --job-name=adr007_probe
#SBATCH --partition=acc_short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/adr007_probe_%j.out
#SBATCH --error=logs/adr007_probe_%j.err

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
CKPT="${CKPT:-${WORK_SCRATCH:-$OUTPUT_DIR}/exp_20261128_adr007_tir_resp_pure_mse/fold0/stage2/checkpoints/checkpoint-0149.pth}"
DCKPT="${DCKPT:-}"
OUT_DIR="${OUT_DIR:-${PROJ_DIR}/output/eval/exp_20261128_adr007_fold0}"
REPEATS="${REPEATS:-5}"
BATCH="${BATCH:-16}"
SEED="${SEED:-0}"
mkdir -p "$OUT_DIR"

[ -f "$CKPT" ] || { echo "[adr007] checkpoint not found: $CKPT" >&2; exit 1; }
if [ -n "$DCKPT" ] && [ ! -f "$DCKPT" ]; then
    echo "[adr007] data_checkpoint not found: $DCKPT" >&2
    exit 1
fi

echo "[adr007] job      : ${SLURM_JOB_ID:-local} on $(hostname)"
echo "[adr007] git HEAD : $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "[adr007] python   : $(command -v python)"
echo "[adr007] ckpt     : $CKPT"
echo "[adr007] sha256   : $(sha256sum "$CKPT" | awk '{print $1}')"
echo "[adr007] dckpt    : ${DCKPT:-<none (checkpoint own dataset args)>}"
echo "[adr007] out      : $OUT_DIR"
echo "[adr007] eval cfg : repeats=$REPEATS batch_size=$BATCH seed=$SEED"
python -c "import torch;print('[adr007] cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

COMMON=(--checkpoint "$CKPT" --split test --repeats "$REPEATS" --batch_size "$BATCH"
        --preload --seed "$SEED" --device cuda --pretext_metrics --interp_baseline)
if [ -n "$DCKPT" ]; then
    COMMON+=(--data_checkpoint "$DCKPT")
fi

# NOTE: `run` is intentionally called on the LHS of `||`, which disables `set -e`
# inside the function body so all five probe conditions execute and log even if
# one fails; `rc` below is sticky (retains the first non-zero exit status) and
# all five output JSONs are asserted non-empty before exit.
run() {  # run <log-name> <label> <out.json> [extra args...]
    local name="$1" label="$2" out="$3"; shift 3
    echo "[adr007] $(date +%T) START $name"
    local sub_rc=0
    python -u runners/run_eval_recon.py "${COMMON[@]}" "$@" \
        --label "$label" --out "$OUT_DIR/$out" > "$OUT_DIR/$name.log" 2>&1 || sub_rc=$?
    echo "[adr007] $(date +%T) END   $name rc=$sub_rc -> $OUT_DIR/$name.log"
    return "$sub_rc"
}

rc=0
record_rc() {
    local sub_rc="$1"
    if [ "$sub_rc" -ne 0 ] && [ "$rc" -eq 0 ]; then
        rc="$sub_rc"
    fi
}

run respmax adr007_fold0_respmax respmax_fold0.json \
    --kept_tir 0.111 --kept_resp 0.40 --resp_probe random || record_rc $?
run mid adr007_fold0_mid mid_fold0.json \
    --kept_tir 0.139 --kept_resp 0.30 --resp_probe random || record_rc $?
run mode1 adr007_fold0_mode1 mode1_fold0.json \
    --kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden || record_rc $?
run remote_sensing adr007_fold0_remote_sensing remote_sensing_fold0.json \
    --kept_tir 1.0 --resp_probe hidden --exempt_budget || record_rc $?
run remote_sensing_tir_rolled adr007_fold0_remote_sensing_tir_rolled \
    remote_sensing_tir_rolled_fold0.json \
    --kept_tir 1.0 --resp_probe hidden --exempt_budget \
    --ablate_stream tir --ablate_mode roll || record_rc $?

EXPECTED_JSONS=(
    respmax_fold0.json
    mid_fold0.json
    mode1_fold0.json
    remote_sensing_fold0.json
    remote_sensing_tir_rolled_fold0.json
)
MISSING=0
for f in "${EXPECTED_JSONS[@]}"; do
    if [ ! -s "$OUT_DIR/$f" ]; then
        echo "[adr007] ERROR: missing or empty report: $OUT_DIR/$f" >&2
        MISSING=$((MISSING + 1))
    fi
done
if [ "$MISSING" -gt 0 ] && [ "$rc" -eq 0 ]; then
    rc=1
fi

echo "[adr007] $(date +%T) DONE rc=$rc missing=$MISSING"
ls -l "$OUT_DIR"/*.json 2>/dev/null || true
exit "$rc"
