"""Stage a folder of DICOM files for the batch, without Slicer: one folder per series, as the
Haversack Segment module's Batch tab lays them out.

    python stage.py --dicom /vast/lnq/LNQ-CLL/Data --out /vast/lnq/LNQ-CLL/results [--workers 4]

1. Reads every file's header (pydicom, no pixels) and groups them by series.
2. Applies the batch's series rule (``batch.classify_series``: axial CT only; localizers,
   reconstructions such as sagittal/coronal reformats and MIPs, and spectral maps skipped).
3. For each eligible series writes ``ct.nrrd`` (SimpleITK/GDCM, slices sorted along the normal)
   and ``series.json`` into ``batch.series_dir(out, rec)`` - the same folder Slicer's scan of the
   same files names, so the module later finds these results as its own.
4. Writes ``manifest/series.tsv`` (the eligible series, in patient and study-date order, with
   their size in litres: what ``segment`` runs over) and ``manifest/series_index.csv`` (every
   series, with why it is skipped).

Safe to re-run, including while the download is still going and while segment jobs run:
- an existing ``ct.nrrd`` and a series' recorded results are kept, and newly arrived series are
  added (with new rows at the end of ``series.tsv``: a row's number never changes, so an array
  already submitted still runs the series it was submitted for);
- files rclone is still writing (``*.partial``) are ignored;
- a series whose files changed since it was staged (count or total bytes: it was still arriving)
  is staged again, and everything computed from the incomplete volume is deleted;
- a series a running segment job holds is left as it is until a later run.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "HaversackSegment"))

from HaversackSegmentLib import batch  # noqa: E402

TAGS = {"patient_id": "PatientID", "study_date": "StudyDate", "study_time": "StudyTime",
        "accession": "AccessionNumber", "study_description": "StudyDescription",
        "series_number": "SeriesNumber", "series_description": "SeriesDescription", "modality": "Modality",
        "sop_class": "SOPClassUID", "slice_thickness": "SliceThickness", "kernel": "ConvolutionKernel",
        "contrast_agent": "ContrastBolusAgent", "kvp": "KVP", "manufacturer": "Manufacturer",
        "frame_of_reference_uid": "FrameOfReferenceUID"}


#: rclone writes each file under a temporary name ending in .partial and renames it when complete
PARTIAL = (".partial",)

#: what a series' folder holds besides results: kept when the series is staged again
KEEP = ("series.json", ".segment.lock")


def _text(v) -> str:
    if v is None:
        return ""
    if isinstance(v, (list, tuple)) or type(v).__name__ == "MultiValue":
        return "\\".join(str(x) for x in v)
    return str(v).strip()


def read_headers(dicom_dir, log=print):
    """``{series_uid: [(path, header), ...]}`` for every DICOM file under ``dicom_dir``."""
    import pydicom
    series = defaultdict(list)
    n, t0 = 0, time.time()
    for root, _dirs, files in os.walk(dicom_dir):
        for name in files:
            if name.startswith(".") or name.endswith((".json", ".txt", ".csv", ".xml") + PARTIAL):
                continue                    # PARTIAL: rclone's name for a file still being written
            path = os.path.join(root, name)
            try:
                ds = pydicom.dcmread(path, stop_before_pixels=True, force=True,
                                     specific_tags=list(TAGS.values()) + [
                                         "SeriesInstanceUID", "StudyInstanceUID", "ImageType",
                                         "ImageOrientationPatient", "ImagePositionPatient", "PixelSpacing",
                                         "Rows", "Columns", "NumberOfFrames", "SpacingBetweenSlices"])
            except Exception:
                continue
            uid = getattr(ds, "SeriesInstanceUID", None)
            if uid:
                series[str(uid)].append((path, ds))
            n += 1
            if n % 5000 == 0:
                log(f"  {n} headers read ({time.time() - t0:.0f} s)")
    log(f"read {n} headers in {time.time() - t0:.0f} s: {len(series)} series")
    return series


def record(uid, items) -> dict:
    """The batch's series record (the fields ``batchrun.scan_database`` reads in Slicer)."""
    _path, ds = items[0]
    rec = {k: _text(getattr(ds, tag, None)) for k, tag in TAGS.items()}
    rec["image_type"] = [t for t in _text(getattr(ds, "ImageType", "")).split("\\") if t]
    rec["series_uid"] = uid
    rec["study_uid"] = _text(getattr(ds, "StudyInstanceUID", ""))

    def iop(d):
        try:
            return [float(x) for x in d.ImageOrientationPatient]
        except Exception:
            return None
    rec["iop"] = iop(ds)
    rec["iop_last"] = iop(items[-1][1])
    frames = _text(getattr(ds, "NumberOfFrames", ""))
    rec["n_instances"] = max(len(items), int(frames) if frames.isdigit() else 0)
    rec["pixel_spacing"] = _text(getattr(ds, "PixelSpacing", ""))
    return rec


def sorted_files(items) -> list:
    """The files of a series in order along the slice normal (GDCM's own order would need one
    directory per series)."""
    import numpy as np

    def key(item):
        ds = item[1]
        try:
            o = np.array([float(x) for x in ds.ImageOrientationPatient])
            n = np.cross(o[:3], o[3:])
            return float(np.dot(n, [float(x) for x in ds.ImagePositionPatient]))
        except Exception:
            return 0.0
    return [p for p, _ in sorted(items, key=key)]


def files_stamp(items) -> tuple:
    """``(files, bytes)`` of a series: either changes while its download is still running."""
    total = 0
    for path, _ds in items:
        try:
            total += os.path.getsize(path)
        except OSError:
            pass
    return len(items), total


def drop_results(sdir, state):
    """Delete everything computed from a series' volume (it is about to be staged again)."""
    for p in Path(sdir).iterdir():
        if p.is_file() and p.name not in KEEP:
            p.unlink()
    for k in ("models", "analysis", "stats"):
        state[k] = {}
    state["staged_files"] = state["staged_bytes"] = None
    state["warnings"] = [w for w in state.get("warnings") or [] if not w.startswith("could not convert")]


def stable_rows(out, rows) -> list:
    """Number the manifest rows: a series keeps the row it had, new series go at the end."""
    path = Path(out) / "manifest" / "series.tsv"
    before = {}
    for line in path.read_text().splitlines() if path.is_file() else []:
        c = line.split("\t")
        if len(c) > 1:
            before[c[1]] = int(c[0])
    nxt = max(before.values(), default=-1) + 1
    for r in rows:
        if r["series_dir"] in before:
            r["index"] = before[r["series_dir"]]
        else:
            r["index"], nxt = nxt, nxt + 1
    return sorted(rows, key=lambda r: r["index"])


def convert(args):
    """Write one series' ``ct.nrrd``; returns ``(sdir, litres, Mvoxels, warning or None)``."""
    files, sdir, _stamp = args
    import SimpleITK as sitk
    ct = Path(sdir) / "ct.nrrd"
    warning = None
    if not ct.is_file():
        reader = sitk.ImageSeriesReader()
        reader.SetFileNames(files)
        img = reader.Execute()
        if img.GetPixelID() != sitk.sitkInt16:
            arr = sitk.GetArrayViewFromImage(img)
            if float(arr.min()) >= -32768 and float(arr.max()) <= 32767:
                img = sitk.Cast(sitk.Round(img) if img.GetPixelID() in (sitk.sitkFloat32, sitk.sitkFloat64) else img,
                                sitk.sitkInt16)
            else:
                warning = f"kept pixel type {img.GetPixelIDTypeAsString()}"
        partial = ct.with_name("ct.partial.nrrd")
        sitk.WriteImage(img, str(partial), True)
        os.replace(partial, ct)
    info = sitk.ImageFileReader()
    info.SetFileName(str(ct))
    info.ReadImageInformation()
    size, spacing = info.GetSize(), info.GetSpacing()
    litres = size[0] * spacing[0] * size[1] * spacing[1] * size[2] * spacing[2] / 1e6
    return str(sdir), litres, size[0] * size[1] * size[2] / 1e6, warning


def stage(dicom_dir, out, profile, workers=4, log=print, holder=None) -> dict:
    """``holder(sdir)``: the running job that holds a series, if any (default: its segment lock)."""
    if holder is None:
        from segment import lock_holder as holder
    out = Path(out)
    rule = profile["series_rule"]
    series = read_headers(dicom_dir, log)
    recs, todo, index, held = [], [], [], []
    for uid, items in series.items():
        rec = record(uid, items)
        ok, reasons, notes = batch.classify_series(rec, rule)
        rec.update(eligible=ok, reasons=reasons, notes=notes)
        recs.append(rec)
        index.append({k: rec.get(k) for k in ("patient_id", "study_date", "accession", "series_number",
                                              "series_description", "slice_thickness", "n_instances")}
                     | {"decision": "run" if ok else "skip", "why": "; ".join(reasons or notes),
                        "image_type": "\\".join(rec["image_type"]), "series_uid": uid})
        if not ok:
            continue
        sdir = batch.series_dir(out, rec)
        sdir.mkdir(parents=True, exist_ok=True)
        state = batch.load_state(sdir)
        if state is None or state.get("eligible") != ok:
            fresh = batch.new_state(rec, ok, reasons, notes)
            for k in ("models", "analysis", "stats", "warnings", "staged_files", "staged_bytes"):
                if state and state.get(k):
                    fresh[k] = state[k]
            state = fresh
            batch.save_state(sdir, state)
        stamp = files_stamp(items)
        was = (state.get("staged_files"), state.get("staged_bytes"))
        changed = (was[0] not in (None, stamp[0])) or (was[1] not in (None, stamp[1]))
        if changed and (sdir / "ct.nrrd").exists():
            job = holder(sdir)
            if job:
                # being segmented right now: leave it; the next stage run (after that job) redoes it
                log(f"  {sdir.relative_to(out)}: its files changed, but job {job} is segmenting it; "
                    f"left for the next stage run")
                held.append(str(sdir.relative_to(out)))
                todo.append((sorted_files(items), str(sdir), None))
                continue
            # more (or fewer) files, or bytes, than when it was staged - a download that was still
            # running: stage it again, and delete whatever was computed from the incomplete volume
            log(f"  {sdir.relative_to(out)}: {was[0]} -> {stamp[0]} files, {was[1]} -> {stamp[1]} bytes; "
                f"staging it again")
            drop_results(sdir, state)
            batch.save_state(sdir, state)
        todo.append((sorted_files(items), str(sdir), stamp))
    log(f"{sum(r['eligible'] for r in recs)} of {len(recs)} series eligible; converting into {out}")
    sizes, failed = {}, []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(convert, t): t[1] for t in todo}
        stamps = {t[1]: t[2] for t in todo}
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            sdir = futures[fut]
            try:
                sdir, litres, mvox, warning = fut.result()
                sizes[sdir] = (litres, mvox)
                st = batch.load_state(sdir) or {}
                stamp = stamps[sdir]
                if stamp and (st.get("staged_files"), st.get("staged_bytes")) != stamp:
                    st["staged_files"], st["staged_bytes"] = stamp
                    batch.save_state(sdir, st)
                if warning:
                    log(f"  {Path(sdir).relative_to(out)}: {warning}")
            except Exception as exc:
                failed.append(sdir)
                st = batch.load_state(sdir) or {}
                st.setdefault("warnings", []).append(f"could not convert: {exc}")
                batch.save_state(sdir, st)
                log(f"  FAILED {Path(sdir).relative_to(out)}: {exc}")
            if k % 10 == 0 or k == len(futures):
                log(f"  converted {k}/{len(futures)}")
    order = sorted((r for r in recs if r["eligible"]),
                   key=lambda r: (r.get("patient_id") or "", r.get("study_date") or "", r.get("study_time") or "",
                                  batch._float(r.get("series_number"), 9999.0)))
    rows = []
    for r in order:
        sdir = str(batch.series_dir(out, r))
        if sdir in sizes:
            litres, mvox = sizes[sdir]
            rows.append({"series_dir": str(Path(sdir).relative_to(out)), "patient_id": r.get("patient_id"),
                         "study_date": r.get("study_date"), "litres": round(litres, 2), "mvox": round(mvox, 1)})
    rows = stable_rows(out, rows)
    man = out / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    batch.atomic_write_text(man / "series.tsv", "".join(
        f"{r['index']}\t{r['series_dir']}\t{r['patient_id']}\t{r['study_date']}\t{r['litres']}\t{r['mvox']}\n"
        for r in rows))
    batch.write_csv(man / "series_index.csv", index, ["patient_id", "study_date", "decision", "why"])
    log(f"manifest/series.tsv: {len(rows)} series, {sum(r['litres'] for r in rows):.0f} L "
        f"({len({r['patient_id'] for r in rows})} patients); {len(failed)} failed to convert")
    if held:
        log(f"{len(held)} series changed while a job was segmenting them; run stage again once it is done")
    return {"series": len(rows), "failed": len(failed), "held": len(held)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--dicom", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--profile", default=str(batch.PROFILE))
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = ap.parse_args(argv)
    res = stage(args.dicom, args.out, batch.load_profile(args.profile), args.workers,
                log=lambda m: print(m, flush=True))
    return 1 if res["failed"] and not res["series"] else 0


if __name__ == "__main__":
    sys.exit(main())
