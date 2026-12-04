#!/usr/bin/env bash
#SBATCH --job-name=adr019_probe
#SBATCH --partition=acc_short
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem-per-cpu=8G
#SBATCH --time=00:30:00
#SBATCH --array=0-4
#SBATCH --output=logs/adr019_probe_%A_%a.out
#SBATCH --error=logs/adr019_probe_%A_%a.err
#
# ADR-019 -- Zero-shot val probes for ONE Stage-2 arm across repeats 0..4.
#
# Must NOT run on a login node (AGENTS.md §2). Submit from code/:
#   ARM=pure_mse_sw1 EXP_ROOT=$WORK_SCRATCH/exp_20261203_adr007_tir_resp_pure_mse \
#       sbatch --export=ALL scripts/hpc/submit_repeat_probes.sbatch
#
# Output files inside <exp_root>/fold<k>/arms/<arm>/repeat<r>/stage2/:
#   mode1                     -> recon_val.json (canonical for run_aggregate_repeats.py)
#   remote_sensing            -> recon_val_remote_sensing.json
#   remote_sensing_tir_rolled -> recon_val_remote_sensing_tir_rolled.json
#   respmax                   -> recon_val_respmax.json
#   mid                       -> recon_val_mid.json
set -euo pipefail

mkdir -p logs
if [ -n "${SLURM_SUBMIT_DIR:-}" ] && [ -f "$SLURM_SUBMIT_DIR/scripts/env_hpc.sh" ]; then
    ENV_SH="$SLURM_SUBMIT_DIR/scripts/env_hpc.sh"
elif [ -f scripts/env_hpc.sh ]; then
    ENV_SH="scripts/env_hpc.sh"
else
    echo "ERROR: submit from code/: scripts/env_hpc.sh not found in $PWD" >&2
    exit 1
fi
# shellcheck disable=SC1090
source "$ENV_SH"
activate_project_env
cd "$CODE_DIR"

FOLD="${FOLD:-0}"
ARM="${ARM:?ARM is required (e.g. pure_mse_sw1)}"
REPEAT="${SLURM_ARRAY_TASK_ID:-${REPEAT:-0}}"
SCRATCH="${WORK_SCRATCH:-/work/scratch/ne95ocyg}"
EXP_ROOT="${EXP_ROOT:?EXP_ROOT is required}"
CKPT_NAME="${CKPT_NAME:-checkpoint-0149.pth}"
REPEATS="${REPEATS:-5}"
BATCH="${BATCH:-16}"
SEED="${SEED:-0}"
GAP_MIN="${GAP_MIN:-63}"
GAP_MAX="${GAP_MAX:-125}"
CONDS="${CONDS:-mode1 remote_sensing remote_sensing_tir_rolled respmax mid}"

STAGE2_DIR="${EXP_ROOT}/fold${FOLD}/arms/${ARM}/repeat${REPEAT}/stage2"
CKPT="${STAGE2_DIR}/checkpoints/${CKPT_NAME}"
[ -f "$CKPT" ] || { echo "[adr019_probe] checkpoint not found: $CKPT" >&2; exit 1; }

echo "[adr019_probe] job ${SLURM_JOB_ID:-local} (array ${SLURM_ARRAY_JOB_ID:-?}) on $(hostname) at $(date +%T)"
echo "[adr019_probe] arm=${ARM} fold=${FOLD} repeat=${REPEAT} conds=${CONDS}"
echo "[adr019_probe] ckpt=${CKPT}"
sha256sum "$CKPT" | tee "${STAGE2_DIR}/checkpoint_${CKPT_NAME}.sha256"
python -c "import torch; print('[adr019_probe] cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"

COMMON=(
    --checkpoint "$CKPT"
    --split val
    --repeat "$REPEAT"
    --arm_name "$ARM"
    --repeats "$REPEATS"
    --batch_size "$BATCH"
    --preload
    --seed "$SEED"
    --device cuda
    --pretext_metrics
    --interp_baseline
)

run_cond() {
    local name="$1" label="$2" out="$3"; shift 3
    echo "[adr019_probe] $(date +%T) START ${name} -> ${out}"
    python -u runners/run_eval_recon.py "${COMMON[@]}" "$@" \
        --label "$label" --out "${STAGE2_DIR}/${out}" \
        > "${STAGE2_DIR}/probe_${name}.log" 2>&1
    local rc=$?
    echo "[adr019_probe] $(date +%T) END   ${name} rc=${rc}"
    return "$rc"
}

rc=0
for COND in $CONDS; do
    case "$COND" in
        mode1)
            run_cond mode1 "${ARM}_r${REPEAT}_val_mode1" recon_val.json \
                --kept_tir 1.0 --kept_resp 0.0 --resp_probe hidden || rc=$? ;;
        remote_sensing)
            run_cond remote_sensing "${ARM}_r${REPEAT}_val_remote" recon_val_remote_sensing.json \
                --kept_tir 1.0 --resp_probe hidden --exempt_budget || rc=$? ;;
        remote_sensing_tir_rolled)
            run_cond remote_sensing_tir_rolled "${ARM}_r${REPEAT}_val_rolled" recon_val_remote_sensing_tir_rolled.json \
                --kept_tir 1.0 --resp_probe hidden --exempt_budget \
                --ablate_stream tir --ablate_mode roll || rc=$? ;;
        respmax)
            run_cond respmax "${ARM}_r${REPEAT}_val_respmax" recon_val_respmax.json \
                --kept_tir 0.111 --kept_resp 0.40 --resp_probe random || rc=$? ;;
        mid)
            run_cond mid "${ARM}_r${REPEAT}_val_mid" recon_val_mid.json \
                --kept_tir 0.139 --kept_resp 0.30 --resp_probe random || rc=$? ;;
        respmax_masked_span)
            run_cond respmax_masked_span "${ARM}_r${REPEAT}_val_respmax_span" recon_val_respmax_masked_span.json \
                --kept_tir 0.111 --kept_resp 0.40 --resp_probe masked_span \
                --gap_min_tokens "$GAP_MIN" --gap_max_tokens "$GAP_MAX" || rc=$? ;;
        mid_masked_span)
            run_cond mid_masked_span "${ARM}_r${REPEAT}_val_mid_span" recon_val_mid_masked_span.json \
                --kept_tir 0.139 --kept_resp 0.30 --resp_probe masked_span \
                --gap_min_tokens "$GAP_MIN" --gap_max_tokens "$GAP_MAX" || rc=$? ;;
        *)
            echo "[adr019_probe] unknown COND: $COND" >&2
            rc=4 ;;
    esac
    [ "$rc" -eq 0 ] || break
done

echo "[adr019_probe] DONE repeat=${REPEAT} rc=${rc} at $(date +%T)"
exit "$rc"
