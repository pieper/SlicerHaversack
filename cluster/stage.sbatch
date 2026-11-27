#!/usr/bin/env bash
# stage.sbatch - DICOM -> one folder per eligible series (ct.nrrd + series.json) + manifest/series.tsv.
#SBATCH --job-name=cll-stage
set -euo pipefail
: "${ENV:?}" "${DICOM:?}" "${OUT:?}" "${HERE:?}"
# shellcheck disable=SC1090
. "$ENV/activate.sh"
echo "== $(date -u) host=$(hostname) cpus=${SLURM_CPUS_PER_TASK:-?} dicom=$DICOM out=$OUT"
python "$HERE/stage.py" --dicom "$DICOM" --out "$OUT" --workers "${SLURM_CPUS_PER_TASK:-4}"
echo "== $(date -u) staged; next: run.sh segment --limit 2 (a first look), then run.sh segment"
