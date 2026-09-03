#!/bin/bash
# One Slurm job per expanded experiment grid point.
#
# The scheduler supplies CONFIG, EXPERIMENT_NAME, ARRAY_INDEX, TIME_MULTIPLIER,
# and optionally EXTRA_OVERRIDES through the environment.  For timeout retries
# it rewrites the --time directive in the generated immutable copy.  Batch-size
# recovery is injected as a normal training.batch_size entry in EXTRA_OVERRIDES.
# Unlike train_array.sbatch this file intentionally has no #SBATCH --array
# directive: each submission owns exactly one point in the sweep.

#SBATCH -J lpde-train
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# P03 checkpoints can be resumed by an explicit retry.  Do not assume that a
# batch-shell signal reaches the Python child process or auto-requeues it.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs
source scripts/slurm/env.sh
export LPDE_REQUIRE_CUDA=1

GPU_STATS="${GPU_STATS:-1}"
GPU_STATS_PID=""

cleanup_gpu_stats() {
  if [ -n "${GPU_STATS_PID:-}" ] && kill -0 "$GPU_STATS_PID" 2>/dev/null; then
    kill "$GPU_STATS_PID" 2>/dev/null || true
    wait "$GPU_STATS_PID" 2>/dev/null || true
  fi
}
trap cleanup_gpu_stats EXIT

CONFIG="${CONFIG:?CONFIG must be supplied by the experiment scheduler}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:?EXPERIMENT_NAME must be supplied by the experiment scheduler}"
ARRAY_INDEX="${ARRAY_INDEX:?ARRAY_INDEX must be supplied by the experiment scheduler}"
EXTRA_OVERRIDES="${EXTRA_OVERRIDES:-}"
INIT_FROM="${INIT_FROM:-}"
TIME_MULTIPLIER="${TIME_MULTIPLIER:-1.0}"

# Scheduler-provided overrides are newline-delimited `key=value` records.
# Turn them into an argument array so spaces in a value never undergo shell
# word splitting.  (The existing array template uses a shell fragment here;
# these one-point generated jobs can be stricter.)
override_args=()
while IFS= read -r override; do
  if [ -n "$override" ]; then
    override_args+=(--override "$override")
  fi
done <<< "$EXTRA_OVERRIDES"

init_from_args=()
if [ -n "$INIT_FROM" ]; then
  init_from_args+=(--init-from "$INIT_FROM")
fi

echo "Scheduler time multiplier: $TIME_MULTIPLIER"

if [ "$GPU_STATS" = "1" ]; then
  GPU_STATS_PATH="slurm_logs/gpu-${SLURM_JOB_ID}_${ARRAY_INDEX}.csv"
  (nvidia-smi --id="${CUDA_VISIBLE_DEVICES:-0}" \
    --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
    --format=csv,noheader -l 30 || true) > "$GPU_STATS_PATH" &
  GPU_STATS_PID=$!
  echo "GPU stats sidecar started: $GPU_STATS_PATH (pid=$GPU_STATS_PID)"
fi

python scripts/train.py \
  --config "$CONFIG" \
  --skip-if-complete \
  --override "name=$EXPERIMENT_NAME" \
  "${init_from_args[@]}" \
  "${override_args[@]}"
