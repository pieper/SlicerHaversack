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

Safe to re-run: an existing ``ct.nrrd`` is kept, a series' recorded model results are kept, and
newly arrived series are added.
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
            if name.startswith(".") or name.endswith((".json", ".txt", ".csv", ".xml")):
                continue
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


def convert(args):
    """Write one series' ``ct.nrrd``; returns ``(sdir, litres, Mvoxels, warning or None)``."""
    files, sdir, _n = args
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


def stage(dicom_dir, out, profile, workers=4, log=print) -> dict:
    out = Path(out)
    rule = profile["series_rule"]
    series = read_headers(dicom_dir, log)
    recs, todo, index = [], [], []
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
            for k in ("models", "analysis", "stats", "warnings", "staged_files"):
                if state and state.get(k):
                    fresh[k] = state[k]
            state = fresh
            batch.save_state(sdir, state)
        if state.get("staged_files") not in (None, len(items)) and (sdir / "ct.nrrd").exists():
            # more (or fewer) files than when it was staged - a download that was still running:
            # stage it again, and drop whatever was computed from the incomplete volume
            log(f"  {sdir.relative_to(out)}: {state['staged_files']} -> {len(items)} files; staging it again")
            (sdir / "ct.nrrd").unlink()
            for k in ("models", "analysis", "stats"):
                state[k] = {}
            batch.save_state(sdir, state)
        todo.append((sorted_files(items), str(sdir), len(items)))
    log(f"{sum(r['eligible'] for r in recs)} of {len(recs)} series eligible; converting into {out}")
    sizes, failed = {}, []
    with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(convert, t): t[1] for t in todo}
        futures_n = {t[1]: t[2] for t in todo}
        for k, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            sdir = futures[fut]
            try:
                sdir, litres, mvox, warning = fut.result()
                sizes[sdir] = (litres, mvox)
                st = batch.load_state(sdir) or {}
                if st.get("staged_files") != futures_n[sdir]:
                    st["staged_files"] = futures_n[sdir]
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
    man = out / "manifest"
    man.mkdir(parents=True, exist_ok=True)
    batch.atomic_write_text(man / "series.tsv", "".join(
        f"{i}\t{r['series_dir']}\t{r['patient_id']}\t{r['study_date']}\t{r['litres']}\t{r['mvox']}\n"
        for i, r in enumerate(rows)))
    batch.write_csv(man / "series_index.csv", index, ["patient_id", "study_date", "decision", "why"])
    log(f"manifest/series.tsv: {len(rows)} series, {sum(r['litres'] for r in rows):.0f} L "
        f"({len({r['patient_id'] for r in rows})} patients); {len(failed)} failed to convert")
    return {"series": len(rows), "failed": len(failed)}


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
