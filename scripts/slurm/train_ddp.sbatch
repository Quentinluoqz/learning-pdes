#!/bin/bash
# Controlled single-node DDP scaling launch.
#
# This template defaults to one GPU and requires the allocated/visible GPU
# count to equal the requested worker count exactly. Adjust the generic
# partition and service-class directives for the target cluster.

#SBATCH -J lpde-ddp
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:1
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

# Checkpoint resume remains available through training.resume=auto.  This
# wrapper deliberately does not promise automatic signal/requeue behaviour;
# explicitly resubmit an interrupted scaling point instead.

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs
source scripts/slurm/env.sh

: "${CONFIG:?Set CONFIG, e.g. configs/experiments/exp_f_scaling.yaml}"
: "${EXPERIMENT_NAME:?Set an explicit experiment result namespace}"
: "${SCALING_SEED:?Set SCALING_SEED (0, 1, or 2)}"
: "${NPROC_PER_NODE:?Set NPROC_PER_NODE to the intended GPU/rank count}"
: "${PER_GPU_BATCH:?Set PER_GPU_BATCH}"
: "${GLOBAL_BATCH:?Set GLOBAL_BATCH; it must equal PER_GPU_BATCH × NPROC_PER_NODE}"

CANONICAL_CONFIG="configs/experiments/exp_f_scaling.yaml"
if [ "$CONFIG" != "$CANONICAL_CONFIG" ]; then
  echo "train_ddp.sbatch is reserved for $CANONICAL_CONFIG; got $CONFIG" >&2
  exit 2
fi

for numeric in NPROC_PER_NODE PER_GPU_BATCH GLOBAL_BATCH SCALING_SEED; do
  value="${!numeric}"
  case "$value" in
    ''|*[!0-9]*) echo "$numeric must be a non-negative integer" >&2; exit 2 ;;
  esac
done
if [ "$NPROC_PER_NODE" -lt 1 ] || [ "$PER_GPU_BATCH" -lt 1 ] || [ "$GLOBAL_BATCH" -lt 1 ]; then
  echo "NPROC_PER_NODE, PER_GPU_BATCH, and GLOBAL_BATCH must be >= 1" >&2
  exit 2
fi
case "$NPROC_PER_NODE" in
  1|2|4) ;;
  *) echo "Canonical exp_f scaling accepts only NPROC_PER_NODE in {1,2,4}" >&2; exit 2 ;;
esac
case "$SCALING_SEED" in
  0|1|2) ;;
  *) echo "Canonical exp_f scaling accepts only SCALING_SEED in {0,1,2}" >&2; exit 2 ;;
esac
if [ "$GLOBAL_BATCH" -ne 32 ]; then
  echo "Canonical exp_f scaling requires GLOBAL_BATCH=32, got $GLOBAL_BATCH" >&2
  exit 2
fi
if [ "$GLOBAL_BATCH" -ne $((PER_GPU_BATCH * NPROC_PER_NODE)) ]; then
  echo "GLOBAL_BATCH must equal PER_GPU_BATCH × NPROC_PER_NODE" >&2
  exit 2
fi
EXPECTED_PER_GPU_BATCH=$((32 / NPROC_PER_NODE))
if [ "$PER_GPU_BATCH" -ne "$EXPECTED_PER_GPU_BATCH" ]; then
  echo "Canonical exp_f g$NPROC_PER_NODE requires PER_GPU_BATCH=$EXPECTED_PER_GPU_BATCH" >&2
  exit 2
fi

if [ -n "${RUN_TAG:-}" ] && [ "$RUN_TAG" != "g$NPROC_PER_NODE" ]; then
  echo "Canonical exp_f scaling requires RUN_TAG=g$NPROC_PER_NODE" >&2
  exit 2
fi
RUN_TAG="g$NPROC_PER_NODE"

# Extra config changes would make an otherwise complete g1/g2/g4 matrix an
# incomparable protocol.  Run a separate, explicitly named experiment for
# exploratory changes instead of reusing this controlled wrapper.
if [ -n "${DDP_EXTRA_OVERRIDES:-}" ]; then
  echo "DDP_EXTRA_OVERRIDES is disabled for canonical exp_f scaling" >&2
  exit 2
fi

# This marker makes every launcher and scripts/train.py fail rather than
# silently falling back to CPU when an allocation or CUDA runtime is wrong.
export LPDE_REQUIRE_CUDA=1
VISIBLE_GPU_COUNT=$(python - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)
if [ "$VISIBLE_GPU_COUNT" -ne "$NPROC_PER_NODE" ]; then
  echo "Controlled exp_f scaling requires exactly $NPROC_PER_NODE allocated/visible CUDA device(s), found $VISIBLE_GPU_COUNT" >&2
  exit 2
fi

# When Slurm exposes a count, cross-check it too.  CUDA visibility remains the
# authoritative runtime check because some Slurm versions encode this field in
# vendor-specific formats that cannot be parsed reliably.
if [ -n "${SLURM_GPUS_ON_NODE:-}" ]; then
  SLURM_GPU_COUNT=$(python - "$SLURM_GPUS_ON_NODE" <<'PY'
import re
import sys

raw = sys.argv[1].strip()
match = re.fullmatch(r"(?:gpu(?::[^:(),]+)*:)?(\d+)(?:\(.*\))?", raw)
print(match.group(1) if match else "")
PY
)
  if [ -n "$SLURM_GPU_COUNT" ] && [ "$SLURM_GPU_COUNT" -ne "$NPROC_PER_NODE" ]; then
    echo "Slurm allocated $SLURM_GPU_COUNT GPU(s) (SLURM_GPUS_ON_NODE=$SLURM_GPUS_ON_NODE), expected $NPROC_PER_NODE" >&2
    exit 2
  fi
fi

export OMP_NUM_THREADS="$(( ${SLURM_CPUS_PER_TASK:-8} / NPROC_PER_NODE ))"
if [ "$OMP_NUM_THREADS" -lt 1 ]; then
  export OMP_NUM_THREADS=1
fi
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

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
  GPU_STATS_PATH="slurm_logs/gpu-${SLURM_JOB_ID}_0.csv"
  (
    nvidia-smi --id="${CUDA_VISIBLE_DEVICES:-0}" \
      --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
      --format=csv,noheader -l 30 || true
  ) > "$GPU_STATS_PATH" &
  GPU_STATS_PID=$!
  echo "GPU stats sidecar started: $GPU_STATS_PATH (pid=$GPU_STATS_PID)"
fi

srun torchrun \
  --standalone \
  --nproc_per_node="$NPROC_PER_NODE" \
  scripts/train.py \
  --config "$CONFIG" \
  --override "name=$EXPERIMENT_NAME" \
  --override "seed=$SCALING_SEED" \
  --override "device=cuda" \
  --override "training.batch_size=$PER_GPU_BATCH" \
  --override "training.expected_world_size=$NPROC_PER_NODE" \
  --override "training.global_batch_size=$GLOBAL_BATCH" \
  --override "training.run_tag=$RUN_TAG" \
  --override "training.compile=false"
