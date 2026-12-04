#!/usr/bin/env bash
#SBATCH --job-name=adr019_repeat
#SBATCH --partition=acc
#SBATCH --nodes=1
#SBATCH --gres=gpu:a100:4
#SBATCH --ntasks=4
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem-per-cpu=4G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=logs/adr019_repeat_%A_%a.out
#SBATCH --error=logs/adr019_repeat_%A_%a.err
#
# ADR-019 -- ONE Stage-2 arm across the five repeat partitions of ONE outer fold.
#
# The manifest must already exist (run_partition.py --emit_repeats wrote the
# five repeat<r>/partition.json records and repeats_manifest.json last). This
# job is LOAD-ONLY: each array task verifies its repeat against the manifest and
# never re-derives a partition (ADR-019 I3).
#
# Usage (from code/):
#   ARM=baseline EXP_ROOT=$WORK_SCRATCH/dev_repeats/exp \
#       sbatch scripts/hpc/submit_repeats.sbatch
#   # one repeat only (debug):
#   ARM=arm_a sbatch --array=0 scripts/hpc/submit_repeats.sbatch
#
# After all five tasks finish, aggregate (CPU only, any node):
#   python runners/run_aggregate_repeats.py --exp_root "$EXP_ROOT" --fold "$FOLD" \
#       --mode stage2_probe --metric r_masked --baseline baseline --arms baseline,arm_a
#
# Resumability: auto_resume_model continues from
# <exp_root>/fold<k>/arms/<arm>/repeat<r>/stage2/checkpoints, so a re-submission
# with the SAME --epochs picks up where the wall clock stopped. The output
# directory is routed automatically (ambient $OUTPUT_DIR is ignored) so two arms
# can never share a directory (I8).
set -euo pipefail

mkdir -p logs
if [ ! -f scripts/env_hpc.sh ]; then
  echo "ERROR: submit from code/: scripts/env_hpc.sh not found in $PWD" >&2
  exit 1
fi
# shellcheck disable=SC1091
source scripts/env_hpc.sh
activate_project_env

CFG="${CFG:-configs/pretrain/stage2_budget_tir_resp_2stream_anatomy_adr008.yaml}"
FOLD="${FOLD:-0}"
ARM="${ARM:?ARM is required (the arm name, e.g. baseline)}"
REPEAT="${SLURM_ARRAY_TASK_ID:-${REPEAT:-0}}"
NTASKS="${SLURM_NTASKS:-1}"
SRUN="${SRUN:-srun}"
PY="${PY:-python}"
SCRATCH="${WORK_SCRATCH:-/tmp}"
EXP_ROOT="${EXP_ROOT:-${SCRATCH}/dev_repeats/adr019_fold${FOLD}}"

if [ ! -f "${EXP_ROOT}/fold${FOLD}/repeats_manifest.json" ]; then
  echo "ERROR: no repeats_manifest.json under ${EXP_ROOT}/fold${FOLD}." >&2
  echo "       Materialize it first (CPU only):" >&2
  echo "       python runners/run_partition.py --exp_root ${EXP_ROOT} \\" >&2
  echo "           --fold ${FOLD} --emit_repeats --data_set tir_roi \\" >&2
  echo "           --raw_root \"\$RAW_DATA_PATH\"" >&2
  exit 1
fi

# DDP launch guard (matching submit_pretrain_sweep.sh): utils/dist.py derives
# world_size from SLURM_NTASKS, so spawning plain python under NTASKS > 1 hangs
# in init_process_group(). Also assign an array-unique MASTER_PORT so parallel
# array tasks sharing a node never collide.
if [ "${NTASKS}" -gt 1 ] && ! command -v "${SRUN}" >/dev/null 2>&1; then
  echo "ERROR: SLURM_NTASKS=${NTASKS} but '${SRUN}' is unavailable." >&2
  exit 2
fi
if [ -n "${SLURM_JOB_NODELIST:-}" ] && command -v scontrol >/dev/null 2>&1; then
  export MASTER_ADDR="${MASTER_ADDR:-$(scontrol show hostname "${SLURM_JOB_NODELIST}" | sed -n '1p')}"
fi
ARRAY_BASE="${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-0}}"
export MASTER_PORT="${MASTER_PORT:-$((29500 + (ARRAY_BASE % 1000) * 10 + REPEAT))}"

EXTRA_ARGS=()
[ -n "${EPOCHS:-}" ] && EXTRA_ARGS+=(--epochs "${EPOCHS}")
[ -n "${WARMUP:-}" ] && EXTRA_ARGS+=(--warmup_epochs "${WARMUP}")
[ -n "${BATCH_SIZE:-}" ] && EXTRA_ARGS+=(--batch_size "${BATCH_SIZE}")
[ -n "${NUM_WORKERS:-}" ] && EXTRA_ARGS+=(--num_workers "${NUM_WORKERS}")
if [ -n "${ROI_CACHE:-}" ] && [ -d "${ROI_CACHE}" ]; then
  EXTRA_ARGS+=(--roi_cache "${ROI_CACHE}")
fi
if [ -n "${RGB2D_CACHE:-}" ] && [ -d "${RGB2D_CACHE}" ]; then
  EXTRA_ARGS+=(--rgb2d_cache "${RGB2D_CACHE}")
fi
if [ -n "${RESP_CACHE:-}" ] && [ -d "${RESP_CACHE}" ]; then
  EXTRA_ARGS+=(--resp_cache "${RESP_CACHE}" --min_signal_spread 0 --rail_touch_v 0)
fi

echo "[sbatch] job ${SLURM_JOB_ID:-local} (array ${SLURM_ARRAY_JOB_ID:-?}) on $(hostname)"
echo "[sbatch] config   : ${CFG}"
echo "[sbatch] exp_root : ${EXP_ROOT}   fold ${FOLD}"
echo "[sbatch] arm      : ${ARM}   repeat ${REPEAT}"
echo "[sbatch] world    : ${NTASKS} task(s), MASTER_PORT=${MASTER_PORT}"

CMD=(
  "${PY}" -u runners/run_pretrain.py
  -c "${CFG}"
  --exp_root "${EXP_ROOT}" --fold "${FOLD}"
  --repeat "${REPEAT}" --arm_name "${ARM}"
  "${EXTRA_ARGS[@]}"
  "$@"
)
if [ "${NTASKS}" -gt 1 ]; then
  exec "${SRUN}" --ntasks="${NTASKS}" --ntasks-per-node="${NTASKS}" "${CMD[@]}"
else
  exec "${CMD[@]}"
fi
