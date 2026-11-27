#!/usr/bin/env bash
# segment.sbatch - one series per array task: every model it still needs, then its analysis.
#SBATCH --job-name=cll-seg
set -euo pipefail
: "${ENV:?}" "${OUT:?}" "${HERE:?}"
# shellcheck disable=SC1090
. "$ENV/activate.sh"
export TMPDIR=${TMPDIR:-/scratch/${SLURM_JOB_ID:-$$}}
mkdir -p "$TMPDIR" 2>/dev/null || export TMPDIR=/tmp
echo "== $(date -u) host=$(hostname) partition=${SLURM_JOB_PARTITION:-?} task=${SLURM_ARRAY_TASK_ID:-?} cpus=${SLURM_CPUS_PER_TASK:-?}"
nvidia-smi --query-gpu=name,memory.used,memory.total,driver_version --format=csv,noheader 2>/dev/null || true
python "$HERE/segment.py" --out "$OUT" --index "${SLURM_ARRAY_TASK_ID:?}" --haversack "$ENV/bin/haversack"
