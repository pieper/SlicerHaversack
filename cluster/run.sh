#!/usr/bin/env bash
# run.sh - the LNQ-CLL batch (Haversack Segment's Batch tab, without Slicer) on the MLSC cluster.
#
#   run.sh [--conf FILE] [--dry-run] <command> [options]
#
#   setup                   haversack's environment + every model's weights (basic partition, ~1 h)
#   stage                   DICOM -> ct.nrrd + series.json per eligible series, manifest/series.tsv (basic)
#   segment [--limit N] [--partition P[,P2]] [--concurrency K] [--retry-failed]
#                           GPU array, one series per task, only series with models still to run;
#                           with several partitions each task starts on whichever has a GPU free
#   status                  per-model progress, failures, GPU-hours left and the ETA
#   push --remote R         copy the batch folder to an rclone remote (e.g. dropbox:LNQ-CLL/results), as a job
#   log [JOBID]             follow the log of the job submitted last (or JOBID), waiting while it is queued
#
# Everything heavy is a job; only sbatch/squeue and a read of the series' state run here.
set -euo pipefail
# run.sh may be a link (<top>/scripts/run.sh -> SlicerHaversack/cluster/run.sh): the jobs live next
# to the real file; cluster.conf is found next to the link, or beside the checkout
SELF="${BASH_SOURCE[0]}"
CALLED_FROM="$(cd "$(dirname "$SELF")" && pwd)"
while [ -L "$SELF" ]; do
  d="$(cd "$(dirname "$SELF")" && pwd)"
  SELF="$(readlink "$SELF")"
  case "$SELF" in /*) ;; *) SELF="$d/$SELF";; esac
done
HERE="$(cd "$(dirname "$SELF")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
DRY_RUN=0
CONF="${CLUSTER_CONF:-}"
while [ $# -gt 0 ]; do
  case "$1" in
    --conf) CONF="$2"; shift 2;;
    --dry-run) DRY_RUN=1; shift;;
    -h|--help) sed -n '2,/^set -e/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0;;
    *) break;;
  esac
done
CMD="${1:-}"; shift || true
[ -n "$CMD" ] || { sed -n '2,/^set -e/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 2; }
for candidate in "$CONF" "$PWD/cluster.conf" "$CALLED_FROM/cluster.conf" "$(dirname "$REPO")/cluster.conf" "$HERE/cluster.conf"; do
  if [ -n "$candidate" ] && [ -f "$candidate" ]; then CONF="$candidate"; break; fi
done
[ -f "${CONF:-}" ] || { echo "no cluster.conf found (copy cluster.conf.example; pass --conf)" >&2; exit 2; }
set -a
# shellcheck disable=SC1090
. "$CONF"
HERE="$HERE"; REPO="$REPO"
set +a
mkdir -p "$OUT/logs" "$OUT/manifest"
common=(-A "$ACCOUNT" --mail-type "${MAIL_TYPE:-END,FAIL}" --export=ALL)
ts() { date '+%H:%M:%S'; }

submit() {  # submit <sbatch flags...> -- script ; echoes the job id
  local flags=() script
  while [ "$1" != "--" ]; do flags+=("$1"); shift; done
  shift; script="$1"
  echo "$(ts) sbatch ${common[*]} ${flags[*]} $script" >&2
  if [ "$DRY_RUN" = 1 ]; then echo "DRY"; return; fi
  sbatch --parsable "${common[@]}" "${flags[@]}" "$script" | cut -d';' -f1
}

remember() {  # remember <job id> <its log, or a glob for an array's logs>: what `run.sh log` follows
  [ "$1" = DRY ] || printf '%s\t%s\n' "$1" "$2" > "$OUT/logs/.last"
}

py() {  # the environment's python once setup has run, else whatever python3 there is
  if [ -x "$ENV/bin/python" ]; then "$ENV/bin/python" "$@"; else python3 "$@"; fi
}

cmd_setup() {
  jid=$(submit -p "$CPU_PARTITION" --cpus-per-task 4 --mem 16G --time "$SETUP_TIME" --job-name cll-setup \
        --output "$OUT/logs/setup-%j.out" -- "$HERE/setup.sbatch")
  remember "$jid" "$OUT/logs/setup-$jid.out"
  echo "setup job $jid -> $OUT/logs/setup-$jid.out  (run.sh log)"
}

cmd_stage() {
  jid=$(submit -p "$CPU_PARTITION" --cpus-per-task "$STAGE_CPUS" --mem "$STAGE_MEM" --time "$STAGE_TIME" \
        --job-name cll-stage --output "$OUT/logs/stage-%j.out" -- "$HERE/stage.sbatch")
  remember "$jid" "$OUT/logs/stage-$jid.out"
  echo "stage job $jid -> $OUT/logs/stage-$jid.out  (run.sh log)"
}

cmd_segment() {
  local limit=0 part="$GPU_PARTITION" k="$GPU_CONCURRENCY" retry=""
  while [ $# -gt 0 ]; do
    case "$1" in
      --limit) limit="$2"; shift 2;;
      --partition) part="$2"; shift 2;;
      --concurrency) k="$2"; shift 2;;
      --retry-failed) retry="--retry-failed"; shift;;
      *) echo "segment: unknown option $1" >&2; exit 2;;
    esac
  done
  [ -f "$OUT/manifest/series.tsv" ] || { echo "nothing staged yet: run.sh stage" >&2; exit 2; }
  if command -v squeue >/dev/null && [ -n "$(squeue -h -u "$USER" -n cll-stage 2>/dev/null)" ]; then
    echo "a stage job is still queued or running (squeue -n cll-stage): submit segment once it has finished," >&2
    echo "so the array is built from the new manifest" >&2
    exit 2
  fi
  spec=$(py "$HERE/status.py" --out "$OUT" --tasks "${TASKS:-}" --pending $retry --limit "$limit")
  [ -n "$spec" ] || { echo "every series is done (run.sh status)"; return; }
  export RETRY_FAILED=${retry:+1}
  jid=$(submit -p "$part" --gpus=1 --cpus-per-task "$SEG_CPUS" --mem "$SEG_MEM" --time "$SEG_TIME" \
        --array "${spec}%${k}" --job-name cll-seg --output "$OUT/logs/seg-%A_%a.out" -- "$HERE/segment.sbatch")
  remember "$jid" "$OUT/logs/seg-${jid}_*.out"
  echo "segment array $jid on $part, at most $k at a time: rows $spec  (run.sh status; run.sh log)"
}

cmd_status() {
  local running=0
  if command -v squeue >/dev/null; then
    running=$(squeue -h -u "$USER" -n cll-seg -t R 2>/dev/null | wc -l | tr -d ' ')
    echo "queue: $running running, $(squeue -h -u "$USER" -n cll-seg -t PD -r 2>/dev/null | wc -l | tr -d ' ') pending segment tasks"
  fi
  py "$HERE/status.py" --out "$OUT" --tasks "${TASKS:-}" --running "$running" --concurrency "$GPU_CONCURRENCY"
}

cmd_push() {
  local remote=""
  while [ $# -gt 0 ]; do case "$1" in --remote) remote="$2"; shift 2;; *) echo "push: unknown option $1" >&2; exit 2;; esac; done
  [ -n "$remote" ] || { echo "push: --remote R required (e.g. dropbox:LNQ-CLL/results)" >&2; exit 2; }
  echo "$(ts) sbatch push $OUT -> $remote" >&2
  [ "$DRY_RUN" = 1 ] && return
  jid=$(sbatch --parsable "${common[@]}" -p "$CPU_PARTITION" --cpus-per-task 2 --mem 4G --time 0-08:00:00 \
        --job-name cll-push --output "$OUT/logs/push-%j.out" \
        --wrap "rclone copy '$OUT' '$remote' --exclude 'logs/**' --exclude '*.partial*' --exclude .segment.lock --transfers 8 --checkers 16 \
                --dropbox-chunk-size 128M --check-first --retries 5 --low-level-retries 20 \
                --stats 30s --stats-one-line-date --stats-log-level NOTICE")
  remember "$jid" "$OUT/logs/push-$jid.out"
  echo "push job $jid -> $OUT/logs/push-$jid.out  (run.sh log)"
}

cmd_log() {  # the job submitted last (or the one named), waiting while it is still in the queue
  local jid pattern f state last=""
  if [ -n "${1:-}" ]; then
    jid="$1"; pattern="$OUT/logs/*-${jid}.out $OUT/logs/*-${jid}_*.out"
  elif [ -f "$OUT/logs/.last" ]; then
    IFS=$'\t' read -r jid pattern < "$OUT/logs/.last"
  else
    f=$(ls -t "$OUT"/logs/*.out 2>/dev/null | head -1)
    [ -n "$f" ] || { echo "no logs yet" >&2; exit 1; }
    echo "== $f"; exec tail -n 40 -f "$f"
  fi
  while :; do
    # shellcheck disable=SC2086
    f=$(ls -t $pattern 2>/dev/null | head -1 || true)
    [ -n "$f" ] && break
    state=$(squeue -h -j "$jid" -o '%T %R' 2>/dev/null | head -1 || true)
    [ -n "$state" ] || { echo "job $jid is not in the queue and wrote no log ($pattern)" >&2; exit 1; }
    [ "$state" = "$last" ] || echo "$(ts) job $jid: $state - waiting for it to start (Ctrl-C to stop waiting)"
    last="$state"; sleep 10
  done
  echo "== $f"; exec tail -n 40 -f "$f"
}

case "$CMD" in
  setup) cmd_setup "$@";;
  stage) cmd_stage "$@";;
  segment) cmd_segment "$@";;
  status) cmd_status "$@";;
  push) cmd_push "$@";;
  log) cmd_log "$@";;
  *) echo "unknown command: $CMD (run.sh --help)" >&2; exit 2;;
esac
