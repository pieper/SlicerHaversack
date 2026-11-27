"""Where the cluster batch stands, and when it will finish.

    python status.py --out /vast/lnq/LNQ-CLL/results [--running N] [--concurrency 6]

Per model: series done / failed / still to run, and the measured cost (seconds = a + b x litres,
fitted to that model's own runs in ``manifest/timing``; until a model has run, a prior from the
PDAC runs on the same cluster). The remaining GPU time is the sum over every series' pending
models; the ETA divides it by the jobs running now (``--running``, which run.sh takes from
squeue), or by ``--concurrency`` when none are.
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HaversackSegment"))

from HaversackSegmentLib import batch  # noqa: E402

#: seconds = a + b x litres on an RTX 6000, before a model has its own measurements. LNQ: the
#: PDAC run on MLSC (lnq-segmenter, ~210 volumes); the organ models scaled from PanTS (one fold,
#: 0.8 s/L) by resolution and part count; plus haversack loading each model per call.
PRIOR = {"lnq:mediastinal-v1": (45, 5.17), "lnq:axillary-v1": (40, 5.05), "lnq:inguinal-v1": (20, 6.27),
         "lnq:abdominopelvic-v1": (30, 6.56), "ts.v3:total": (90, 1.5), "ts.v2:total": (90, 1.5),
         "moose:clin_ct_organs": (30, 0.5), "cads:organs": (30, 0.5), "totalvibe:ct_bones": (30, 1.6),
         "mrsegmentator:base": (30, 0.3), "ts.v2:total_fast": (30, 0.4)}


def series_rows(out):
    rows = []
    path = Path(out) / "manifest" / "series.tsv"
    for line in path.read_text().splitlines() if path.is_file() else []:
        c = line.split("\t")
        rows.append({"index": int(c[0]), "series_dir": c[1], "patient_id": c[2], "litres": float(c[4])})
    return rows


def timings(out) -> list:
    recs = []
    for p in glob.glob(str(Path(out) / "manifest" / "timing" / "*.jsonl")):
        for line in open(p, encoding="utf-8"):
            try:
                recs.append(json.loads(line))
            except ValueError:
                pass
    return recs


def fit(records):
    """``(a, b)`` of seconds = a + b x litres; least squares when the sizes vary enough, else the
    mean seconds-per-litre."""
    xs = [r["litres"] for r in records]
    ys = [r["seconds"] for r in records]
    n = len(xs)
    if n >= 4 and max(xs) > 1.5 * min(xs):
        mx, my = sum(xs) / n, sum(ys) / n
        sxx = sum((x - mx) ** 2 for x in xs)
        b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
        a = my - b * mx
        if b > 0 and a > -60:
            return max(a, 0.0), b
    return 0.0, sum(ys) / max(sum(xs), 1e-6)


def report(out, profile, tasks, running=0, concurrency=6, now=None) -> str:
    out = Path(out)
    now = now or datetime.datetime.now()
    rows = series_rows(out)
    if not rows:
        return f"nothing staged under {out} yet (run.sh stage)"
    recs = [r for r in timings(out) if r.get("ok")]
    by_task = defaultdict(list)
    for r in recs:
        by_task[r["task"]].append(r)
    cost = {t: (fit(by_task[t]) if by_task[t] else PRIOR.get(t, (60, 2.0))) for t in tasks}
    counts = {t: {"done": 0, "failed": 0, "pending": 0} for t in tasks}
    remaining, analysed, complete, failures = 0.0, 0, 0, []
    per_patient = defaultdict(lambda: [0, 0])
    for row in rows:
        sdir = out / row["series_dir"]
        state = batch.load_state(sdir) or {"models": {}}
        todo = 0
        for t in tasks:
            e = state["models"].get(t) or {}
            if batch.model_done(state, sdir, t):
                counts[t]["done"] += 1
            elif e.get("status") == "failed":
                counts[t]["failed"] += 1
                failures.append((row["series_dir"], t, (e.get("message") or "")[:160]))
            else:
                counts[t]["pending"] += 1
                a, b = cost[t]
                remaining += a + b * row["litres"]
                todo += 1
        analysed += (state.get("analysis") or {}).get("status") == "ok"
        complete += todo == 0
        per_patient[row["patient_id"]][0] += todo == 0
        per_patient[row["patient_id"]][1] += 1
    total_l = sum(r["litres"] for r in rows)
    spent = sum(r["seconds"] for r in timings(out))
    lines = [f"{out}  ·  {now:%a %Y-%m-%d %H:%M}",
             f"series: {len(rows)} staged, {total_l:.0f} L, {len(per_patient)} patients; "
             f"{complete} with every model done, {analysed} analyzed",
             "", f"{'model':24}{'done':>6}{'failed':>8}{'to run':>8}   cost per series"]
    for t in tasks:
        a, b = cost[t]
        n = len(by_task[t])
        src = f"measured, {n} runs" if n else "estimate"
        lines.append(f"{t:24}{counts[t]['done']:>6}{counts[t]['failed']:>8}{counts[t]['pending']:>8}   "
                     f"{a:.0f} s + {b:.2f} s/L  ({src})")
    lines.append("")
    lines.append("patients: " + ", ".join(f"{p or '?'} {d}/{n}" for p, (d, n) in sorted(per_patient.items())))
    lines.append(f"GPU time used: {spent / 3600:.1f} h; still to run: {remaining / 3600:.1f} GPU-hours")
    if remaining > 0:
        k = running if running > 0 else concurrency
        eta = now + datetime.timedelta(seconds=remaining / max(k, 1))
        lines.append(f"ETA with {k} {'running' if running else 'concurrent'} jobs: {remaining / max(k, 1) / 3600:.1f} h "
                     f"-> {eta:%a %H:%M}" + ("" if running else "  (none running now)"))
    if failures:
        lines.append("")
        lines.append(f"failed ({len(failures)}; run.sh segment --retry-failed tries them again):")
        lines += [f"  {s}  {t}: {m}" for s, t, m in failures[:20]]
    return "\n".join(lines)


def pending_spec(out, profile, tasks, retry=False, limit=0) -> str:
    """The manifest rows with work left (models to run, or analysis), as a Slurm array spec."""
    idx = []
    for row in series_rows(out):
        sdir = Path(out) / row["series_dir"]
        state = batch.load_state(sdir)
        if state and (batch.pending_models(state, sdir, tasks, retry) or batch.analysis_needed(state, sdir, profile)):
            idx.append(row["index"])
    if limit:
        idx = idx[:limit]
    spans, start = [], None
    for k, i in enumerate(idx):
        if start is None:
            start = i
        if k + 1 == len(idx) or idx[k + 1] != i + 1:
            spans.append(f"{start}-{i}" if i > start else str(i))
            start = None
    return ",".join(spans)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default=str(batch.PROFILE))
    ap.add_argument("--tasks", default="")
    ap.add_argument("--running", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--pending", action="store_true", help="print the array spec of the rows with work left")
    ap.add_argument("--retry-failed", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args(argv)
    profile = batch.load_profile(args.profile)
    if args.pending:
        print(pending_spec(args.out, profile, args.tasks.split() or batch.default_tasks(profile),
                           args.retry_failed, args.limit))
        return 0
    print(report(args.out, profile, args.tasks.split() or batch.default_tasks(profile), args.running,
                 args.concurrency))
    return 0


if __name__ == "__main__":
    sys.exit(main())
