#!/usr/bin/env bash
# Fold-0 Mode-2 zero-shot probes at TIR 150 / RESP 50 (6 TIR tubes + 20% kept resp)
# for ADR-008 (scattered) and ADR-017 (masked_span[63,125]).
#
# WHY A BATCH JOB: zero-shot probes are GPU work and must NOT run on a login
# node (AGENTS.md §2; notes/spec/04_configs_and_execution.md §4.2.1).
#
# SUBMIT FROM code/ (so `#SBATCH --output=logs/...` resolves to `code/logs/`):
#     mkdir -p logs && sbatch scripts/hpc/submit_tir150_resp50_probes.sbatch
#
# Token arithmetic (ADR-007/008/017 geometry, n_budget=200):
#   round(0.167 * 36) = 6 TIR tubes * 25 = 150 TIR tokens
#   round(0.20  * 250) = 50 RESP tokens  (M = 200 masked tokens)
#
#SBATCH --job-name=tir150_r50
#SBATCH --partition=acc_short
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/tir150_resp50_%j.out
#SBATCH --error=logs/tir150_resp50_%j.err

set -euo pipefail

if [ -f "$PWD/scripts/env_hpc.sh" ]; then
    ENV_SH="$PWD/scripts/env_hpc.sh"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/scripts/env_hpc.sh" ]; then
    ENV_SH="$SLURM_SUBMIT_DIR/scripts/env_hpc.sh"
elif [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/code/scripts/env_hpc.sh" ]; then
    ENV_SH="$SLURM_SUBMIT_DIR/code/scripts/env_hpc.sh"
else
    ENV_SH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/env_hpc.sh"
fi
# shellcheck disable=SC1090
source "$ENV_SH"
activate_project_env
cd "$CODE_DIR"

mkdir -p logs
ADR008_CKPT="${ADR008_CKPT:-${WORK_SCRATCH:-$OUTPUT_DIR}/pretrain/adr008_2stream_fold0/fold0/stage2/checkpoints/checkpoint-0149.pth}"
ADR017_CKPT="${ADR017_CKPT:-${WORK_SCRATCH:-$OUTPUT_DIR}/exp_20261127_adr017_tir_resp/fold0/stage2/checkpoints/checkpoint-0149.pth}"
OUT_DIR="${OUT_DIR:-${PROJ_DIR}/output/eval/tir150_resp50_fold0}"
REPEATS="${REPEATS:-5}"
BATCH="${BATCH:-16}"
SEED="${SEED:-0}"
mkdir -p "$OUT_DIR"

[ -f "$ADR008_CKPT" ] || { echo "[probe] ADR-008 ckpt not found: $ADR008_CKPT" >&2; exit 1; }
[ -f "$ADR017_CKPT" ] || { echo "[probe] ADR-017 ckpt not found: $ADR017_CKPT" >&2; exit 1; }

echo "[probe] job         : ${SLURM_JOB_ID:-local} on $(hostname)"
echo "[probe] git HEAD    : $(git rev-parse HEAD 2>/dev/null || echo unavailable)"
echo "[probe] python      : $(command -v python)"
echo "[probe] adr008 ckpt : $ADR008_CKPT"
echo "[probe] adr008 sha  : $(sha256sum "$ADR008_CKPT" | awk '{print $1}')"
echo "[probe] adr017 ckpt : $ADR017_CKPT"
echo "[probe] adr017 sha  : $(sha256sum "$ADR017_CKPT" | awk '{print $1}')"
echo "[probe] out         : $OUT_DIR"
echo "[probe] eval cfg    : repeats=$REPEATS batch_size=$BATCH seed=$SEED"
python -c "import torch;print('[probe] cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

COMMON=(--split test --repeats "$REPEATS" --batch_size "$BATCH" --seed "$SEED"
        --preload --device cuda --pretext_metrics --interp_baseline
        --data_checkpoint "$ADR008_CKPT")

# NOTE: `run` is intentionally called on the LHS of `||`, which disables `set -e`
# inside the function body so both conditions execute and log even if one fails;
# `rc` is sticky and both output JSONs are asserted non-empty before exit.
run() {  # run <log-name> <label> <ckpt> <out.json> [extra args...]
    local name="$1" label="$2" ckpt="$3" out="$4"; shift 4
    echo "[probe] $(date +%T) START $name"
    local sub_rc=0
    python -u runners/run_eval_recon.py --checkpoint "$ckpt" "${COMMON[@]}" "$@" \
        --label "$label" --out "$OUT_DIR/$out" > "$OUT_DIR/$name.log" 2>&1 || sub_rc=$?
    echo "[probe] $(date +%T) END   $name rc=$sub_rc -> $OUT_DIR/$name.log"
    return "$sub_rc"
}

rc=0
record_rc() {
    local sub_rc="$1"
    if [ "$sub_rc" -ne 0 ] && [ "$rc" -eq 0 ]; then
        rc="$sub_rc"
    fi
}

run adr008_tir150_resp50 adr008_fold0_tir150_resp50_scattered "$ADR008_CKPT" \
    adr008_tir150_resp50_fold0.json \
    --kept_tir 0.167 --kept_resp 0.20 --resp_probe random || record_rc $?

run adr017_tir150_resp50 adr017_fold0_tir150_resp50_masked_span "$ADR017_CKPT" \
    adr017_tir150_resp50_fold0.json \
    --kept_tir 0.167 --kept_resp 0.20 --resp_probe masked_span || record_rc $?

EXPECTED_JSONS=(
    adr008_tir150_resp50_fold0.json
    adr017_tir150_resp50_fold0.json
)
MISSING=0
for f in "${EXPECTED_JSONS[@]}"; do
    if [ ! -s "$OUT_DIR/$f" ]; then
        echo "[probe] ERROR: missing or empty report: $OUT_DIR/$f" >&2
        MISSING=$((MISSING + 1))
    fi
done
if [ "$MISSING" -gt 0 ] && [ "$rc" -eq 0 ]; then
    rc=1
fi

echo "[probe] $(date +%T) DONE rc=$rc missing=$MISSING"
ls -l "$OUT_DIR"/*.json 2>/dev/null || true
exit "$rc"
