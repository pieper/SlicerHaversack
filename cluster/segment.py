"""Segment one staged series with every model it still needs, then analyze it: one Slurm array task.

    python segment.py --out /vast/lnq/LNQ-CLL/results --index $SLURM_ARRAY_TASK_ID

``--index`` is a row of ``manifest/series.tsv`` (``stage.py``). For each of the profile's models
that is not yet done on the series (``batch.pending_models``) it runs
``haversack segment ct.nrrd --task T -o <task>.seg.nrrd --device cuda --json-progress`` and
records the outcome in ``series.json`` as the Slicer module does, so either side can carry on
where the other stopped. A model that fails is recorded and the next one runs; ``--retry-failed``
tries failed ones again. Each run's timing goes to ``manifest/timing/<job>_<task>.jsonl``, which
``status.py`` turns into an ETA.

Interruptions are cheap: a model is recorded only when it has finished, so a job killed (by its
time limit, or by the power going off) loses only the model it was running; submitting the array
again redoes just that.

A result is recorded only if ``ct.nrrd`` is still the file the model read: if ``stage.py`` staged
the series again meanwhile (its download was still running), the task stops and records nothing,
and the next ``segment`` runs the new volume.

When the models are done, ``analyze.py`` runs in-process (nodes, their neighbours, organ/node
overlap, organ-model agreement). Segment Statistics and the tracking need Slicer and run on the
workstation.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HaversackSegment"))

from HaversackSegmentLib import analyze, batch  # noqa: E402


def series_row(out, index):
    for line in (Path(out) / "manifest" / "series.tsv").read_text().splitlines():
        cols = line.split("\t")
        if cols and cols[0] == str(index):
            return {"index": int(cols[0]), "series_dir": cols[1], "patient_id": cols[2],
                    "study_date": cols[3], "litres": float(cols[4]), "mvox": float(cols[5])}
    raise SystemExit(f"no row {index} in manifest/series.tsv")


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True,
                              text=True, timeout=20).stdout.strip().splitlines()[0]
    except Exception:
        return ""


def run_model(haversack, ct, task, out_file, device, folds=None):
    """Run one model, streaming haversack's output to the job log. ``(ok, done event, last error)``."""
    cmd = [haversack, "segment", str(ct), "--task", task, "-o", str(out_file), "--device", device, "--json-progress"]
    if folds:
        cmd += ["--folds", str(folds)]
    print("$ " + " ".join(cmd), flush=True)
    done, error, last_progress = None, "", 0.0
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in proc.stdout:
        line = line.rstrip("\n")
        if line.startswith("haversack>"):
            try:
                ev = json.loads(line.split(">", 1)[1])
            except ValueError:
                continue
            if ev.get("event") == "done":
                done = ev
            elif ev.get("event") == "error":
                error = ev.get("message") or error
            elif ev.get("event") == "progress" and time.time() - last_progress > 30:
                last_progress = time.time()                 # a line every 30 s, not every patch
                print(f"   {ev.get('stage', '')} {ev.get('detail', '')} {100 * float(ev.get('fraction') or 0):.0f}%",
                      flush=True)
            continue
        print("   " + line, flush=True)
        if "error" in line.lower():
            error = line.strip()[-500:]
    code = proc.wait()
    return code == 0 and Path(out_file).is_file(), done, error or f"exit {code}"


def slurm_job_alive(job_id) -> bool:
    if not job_id or job_id == "local":
        return False
    try:
        r = subprocess.run(["squeue", "-h", "-j", str(job_id)], capture_output=True, text=True, timeout=30)
        return r.returncode == 0 and bool(r.stdout.strip())
    except Exception:
        return False


def lock_holder(sdir):
    """The Slurm job segmenting a series right now, or None (no lock, or its job has ended)."""
    try:
        held = json.loads((Path(sdir) / ".segment.lock").read_text())
    except (OSError, ValueError):
        return None
    job = held.get("job")
    return job if job != os.environ.get("SLURM_JOB_ID", "local") and slurm_job_alive(job) else None


def ct_identity(sdir):
    """What identifies the ``ct.nrrd`` a task started from (None once it is gone)."""
    try:
        st = (Path(sdir) / "ct.nrrd").stat()
    except OSError:
        return None
    return st.st_ino, st.st_size, st.st_mtime_ns


def take_lock(sdir) -> bool:
    """Claim a series for this task: two arrays (say one on rtx6000, one on dgx-a100) must not
    segment the same series at once. A lock whose job is no longer in the queue - killed by its
    time limit or the power going off - is stale and taken over."""
    me = os.environ.get("SLURM_JOB_ID", "local")
    lock = Path(sdir) / ".segment.lock"
    try:
        held = json.loads(lock.read_text())
    except (OSError, ValueError):
        held = None
    if held and held.get("job") != me and slurm_job_alive(held.get("job")):
        print(f"== {sdir.name}: job {held.get('job')} on {held.get('host')} has it; skipping", flush=True)
        return False
    batch.write_json(lock, {"job": me, "host": socket.gethostname(), "when": batch.now_iso()})
    return True


def segment_series(out, index, profile, tasks, *, device="cuda", retry_failed=False, haversack="haversack"):
    out = Path(out)
    row = series_row(out, index)
    sdir = out / row["series_dir"]
    state = batch.load_state(sdir)
    if state is None or not (sdir / "ct.nrrd").is_file():
        raise SystemExit(f"{row['series_dir']}: not staged (no series.json / ct.nrrd)")
    if not take_lock(sdir):
        return 0
    try:
        return _segment(out, index, row, sdir, state, profile, tasks, device, retry_failed, haversack)
    finally:
        try:
            (sdir / ".segment.lock").unlink()
        except OSError:
            pass


def _segment(out, index, row, sdir, state, profile, tasks, device, retry_failed, haversack):
    pending = batch.pending_models(state, sdir, tasks, retry_failed)
    print(f"== series {index}: {row['series_dir']} ({row['litres']:.0f} L, {row['mvox']:.0f} Mvox): "
          f"{len(pending)} of {len(tasks)} models to run", flush=True)
    job = f"{os.environ.get('SLURM_ARRAY_JOB_ID', os.environ.get('SLURM_JOB_ID', 'local'))}_{index}"
    timing = out / "manifest" / "timing" / f"{job}.jsonl"
    timing.parent.mkdir(parents=True, exist_ok=True)
    gpu, host = gpu_name(), socket.gethostname()
    models = batch.models_by_task(profile)
    ct = ct_identity(sdir)

    def restaged():
        if ct_identity(sdir) == ct:
            return False
        print("== ct.nrrd was staged again while this task ran (its download was still going): "
              "nothing more recorded here; the next run.sh segment runs the new volume", flush=True)
        return True

    for task in pending:
        if restaged():
            return 0
        t0 = time.time()
        ok, done, error = run_model(haversack, sdir / "ct.nrrd", task, sdir / batch.task_file(task), device,
                                    (models.get(task) or {}).get("folds"))
        seconds = time.time() - t0
        if restaged():
            return 0
        state = batch.load_state(sdir)
        if ok:
            batch.record_model(state, task, "ok", done=done, seconds=seconds)
        else:
            batch.record_model(state, task, "failed", seconds=seconds, message=error)
        state["models"][task]["host"] = host
        batch.save_state(sdir, state)
        with open(timing, "a", encoding="utf-8") as f:
            f.write(json.dumps({"series_dir": row["series_dir"], "task": task, "ok": ok, "seconds": round(seconds, 1),
                                "litres": row["litres"], "mvox": row["mvox"], "host": host, "gpu": gpu,
                                "partition": os.environ.get("SLURM_JOB_PARTITION", ""),
                                "when": batch.now_iso()}) + "\n")
        print(f"== {task}: {'ok' if ok else 'FAILED'} in {seconds:.0f} s" + ("" if ok else f": {error}"), flush=True)
    state = batch.load_state(sdir)
    if not restaged() and batch.analysis_needed(state, sdir, profile):
        t0 = time.time()
        try:
            a = analyze.analyze_series(sdir, profile)
            state["analysis"] = {"status": "ok", "when": batch.now_iso(), "inputs": a.get("inputs"),
                                 "nodes": len(a.get("nodes") or []), "warnings": a.get("warnings")}
            print(f"== analysis: {len(a.get('nodes') or [])} nodes in {time.time() - t0:.0f} s", flush=True)
        except Exception as exc:
            state["analysis"] = {"status": "failed", "when": batch.now_iso(), "message": str(exc)}
            print(f"== analysis FAILED: {exc}", flush=True)
        if restaged():
            return 0
        batch.save_state(sdir, state)
    failed = [t for t in tasks if (state["models"].get(t) or {}).get("status") == "failed"]
    return 1 if failed and len(failed) == len(pending) and pending else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("--index", type=int, default=int(os.environ.get("SLURM_ARRAY_TASK_ID", "-1")))
    ap.add_argument("--profile", default=str(batch.PROFILE))
    ap.add_argument("--tasks", default=os.environ.get("TASKS", ""),
                    help="space-separated tasks; default: the profile's default models")
    ap.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    ap.add_argument("--retry-failed", action="store_true", default=bool(os.environ.get("RETRY_FAILED")))
    ap.add_argument("--haversack", default=os.environ.get("HAVERSACK", "haversack"))
    args = ap.parse_args(argv)
    profile = batch.load_profile(args.profile)
    tasks = args.tasks.split() or batch.default_tasks(profile)
    return segment_series(args.out, args.index, profile, tasks, device=args.device,
                          retry_failed=args.retry_failed, haversack=args.haversack)


if __name__ == "__main__":
    sys.exit(main())
