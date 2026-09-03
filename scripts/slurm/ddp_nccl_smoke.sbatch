#!/bin/bash
# Compute-node NCCL all-reduce smoke for the controlled exp_f g2/g4 protocol.
#
# The directive requests g2 by default.  A g4 smoke must be submitted with an
# explicit Slurm GPU override that grants four GPUs; the runtime check below
# rejects both under- and over-allocation rather than silently measuring a
# different topology.

#SBATCH -J lpde-nccl-smoke
#SBATCH -p gpu
#SBATCH --qos=normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --gres=gpu:2
#SBATCH --mem=32G
#SBATCH --time=00:20:00
#SBATCH --output=slurm_logs/%x-%j.out
#SBATCH --error=slurm_logs/%x-%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p slurm_logs results/platform_preflight
source scripts/slurm/env.sh

: "${NPROC_PER_NODE:?Set NPROC_PER_NODE to 2 or 4}"
case "$NPROC_PER_NODE" in
  2|4) ;;
  *) echo "NPROC_PER_NODE must be 2 or 4 for an NCCL smoke" >&2; exit 2 ;;
esac

export LPDE_REQUIRE_CUDA=1
VISIBLE_GPU_COUNT=$(python - <<'PY'
import torch
print(torch.cuda.device_count())
PY
)
if [ "$VISIBLE_GPU_COUNT" -ne "$NPROC_PER_NODE" ]; then
  echo "NCCL smoke requires exactly $NPROC_PER_NODE allocated/visible CUDA devices, found $VISIBLE_GPU_COUNT" >&2
  exit 2
fi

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

PREFLIGHT_OUTPUT="${PREFLIGHT_OUTPUT:-results/platform_preflight/ddp-nccl-${SLURM_JOB_ID}.json}"
srun torchrun \
  --standalone \
  --nproc_per_node="$NPROC_PER_NODE" \
  scripts/platform_preflight.py \
  --output "$PREFLIGHT_OUTPUT" \
  --ddp-world-size "$NPROC_PER_NODE"

echo "NCCL smoke artifact: $PREFLIGHT_OUTPUT"
