#!/bin/bash
# Immutable-manifest training array.  Submit only through scripts/campaign.py.

#SBATCH -J lpde-campaign
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
#SBATCH --error=slurm_logs/%x-%A_%a.err

# P03 checkpoint resume is preserved by the logical output directory.  This
# wrapper intentionally does not claim that SIGUSR1/exit 3 automatically
# requeues: retry through `scripts/campaign.py retry` after evidence capture.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs
source scripts/slurm/env.sh
export LPDE_REQUIRE_CUDA=1

: "${CAMPAIGN_MANIFEST:?CAMPAIGN_MANIFEST is required; submit via scripts/campaign.py}"
: "${CAMPAIGN_BATCH:?CAMPAIGN_BATCH is required; submit via scripts/campaign.py}"
: "${SLURM_ARRAY_TASK_ID:?This template must be submitted as a Slurm array}"

GPU_STATS="${GPU_STATS:-1}"
GPU_STATS_PID=""

cleanup_gpu_stats() {
  if [ -n "${GPU_STATS_PID:-}" ] && kill -0 "$GPU_STATS_PID" 2>/dev/null; then
    kill "$GPU_STATS_PID" 2>/dev/null || true
    wait "$GPU_STATS_PID" 2>/dev/null || true
  fi
}
trap cleanup_gpu_stats EXIT

if [ "$GPU_STATS" = "1" ]; then
  GPU_STATS_PATH="slurm_logs/gpu-${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}.csv"
  # Query only devices granted to this allocation. CUDA_VISIBLE_DEVICES is
  # normally a numeric/UUID list accepted by nvidia-smi --id.
  (
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES:-0}" \
      --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader -l 30 || true
  ) > "$GPU_STATS_PATH" &
  GPU_STATS_PID=$!
  echo "GPU stats sidecar started: $GPU_STATS_PATH (pid=$GPU_STATS_PID)"
fi

python scripts/run_campaign_task.py \
  --manifest "$CAMPAIGN_MANIFEST" \
  --index "$SLURM_ARRAY_TASK_ID"
