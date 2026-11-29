"""The batch, inside Slicer: the DICOM database in, the batch folder (``batch.py``) out.

For every eligible CT series, in patient and study-date order:

1. **Prepare** (Slicer): load the series with the scalar-volume DICOM plugin and save
   ``ct.nrrd`` into its folder (once).
2. **Segment** (background): one ``haversack segment`` per model still to run. A model that
   fails is recorded and the next one runs.
3. **Analyze** (background): ``analyze.py`` in haversack's environment - the nodes, their
   neighbours, organ/node overlap, organ-model agreement.
4. **Measure** (Slicer): Segment Statistics (every label-map measurement and the default
   intensity ones) of each lymph-node category, liver and spleen per organ model, and every node.
5. When the batch moves on to the next patient: **track** (background, ``track.py``) that
   patient's nodes through their time points, if anything of theirs changed.

The summaries are rebuilt after every series, so the CSVs and the dashboard are current while a
run of several days goes on. The background steps go through the widget's step queue (one queue,
one Cancel); Slicer only does the short parts in between.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from pathlib import Path

import qt
import slicer

from . import batch

LIB = Path(__file__).resolve().parent

TAGS = {"patient_id": "0010,0020", "study_date": "0008,0020", "study_time": "0008,0030",
        "accession": "0008,0050", "study_description": "0008,1030", "series_number": "0020,0011",
        "series_description": "0008,103E", "modality": "0008,0060", "sop_class": "0008,0016",
        "image_type": "0008,0008", "iop": "0020,0037", "slice_thickness": "0018,0050",
        "pixel_spacing": "0028,0030", "kernel": "0018,1210", "contrast_agent": "0018,0010",
        "kvp": "0018,0060", "manufacturer": "0008,0070", "frame_of_reference_uid": "0020,0052",
        "frames": "0028,0008"}


# ------------------------------------------------------------------------------------------------
# the DICOM database
# ------------------------------------------------------------------------------------------------


def scan_database(rule, db=None) -> list:
    """Every series in the database, with what one of its instances says and whether it runs."""
    db = db or slicer.dicomDatabase
    out = []
    for patient in db.patients():
        for study in db.studiesForPatient(patient):
            for series in db.seriesForStudy(study):
                files = db.filesForSeries(series)
                if not files:
                    continue
                f = files[0]
                rec = {k: (db.fileValue(f, tag) or "").strip() for k, tag in TAGS.items()}
                rec["image_type"] = [t for t in rec["image_type"].split("\\") if t]
                try:
                    rec["iop"] = [float(x) for x in rec["iop"].split("\\")]
                except ValueError:
                    rec["iop"] = None
                try:                                         # a series mixing orientations is out
                    rec["iop_last"] = [float(x) for x in (db.fileValue(files[-1], TAGS["iop"]) or "").split("\\")]
                except ValueError:
                    rec["iop_last"] = None
                frames = rec.pop("frames", "")
                rec["n_instances"] = max(len(files), int(frames) if frames.isdigit() else 0)   # enhanced CT
                rec["study_uid"], rec["series_uid"] = study, series
                ok, reasons, notes = batch.classify_series(rec, rule)
                rec.update(eligible=ok, reasons=reasons, notes=notes)
                out.append(rec)
    out.sort(key=lambda r: (r.get("patient_id") or "", r.get("study_date") or "", r.get("study_time") or "",
                            r["study_uid"], batch._float(r.get("series_number"), 9999.0)))
    return out


class FolderImport:
    """Index a folder into the DICOM database in the background (the indexer works in its own C++
    thread), polled from a timer so Slicer keeps answering. Files are referenced where they are,
    not copied: keep the folder (``rclone copy``, never ``sync``, which deletes)."""

    def __init__(self, folder, done, db=None):
        import ctk
        self.folder, self.done = str(folder), done
        self.db = db or slicer.dicomDatabase
        self.indexer = ctk.ctkDICOMIndexer()
        self.started = time.monotonic()
        try:
            self.indexer.backgroundImportEnabled = True
        except AttributeError:
            pass
        self.before = len(self.db.patients()), sum(len(self.db.studiesForPatient(p)) for p in self.db.patients())
        self.indexer.addDirectory(self.db, self.folder, False)
        self.timer = qt.QTimer()
        self.timer.setInterval(500)
        self.timer.connect("timeout()", self._poll)
        self.timer.start()

    def _poll(self):
        importing = getattr(self.indexer, "importing", False)
        if callable(importing):
            importing = importing()
        if importing:
            return
        self.timer.stop()
        self.indexer.waitForImportFinished()
        patients = self.db.patients()
        studies = sum(len(self.db.studiesForPatient(p)) for p in patients)
        self.done(f"indexed {self.folder} in {time.monotonic() - self.started:.0f} s: "
                  f"{len(patients)} patients ({len(patients) - self.before[0]:+d}), "
                  f"{studies} studies ({studies - self.before[1]:+d})")


def load_series(rec) -> tuple:
    """``(volume node, messages)``: the series as a scalar volume, with any transform the DICOM
    plugin made for irregular geometry hardened in."""
    from DICOMLib import DICOMUtils
    messages = []
    ids = DICOMUtils.loadSeriesByUID([rec["series_uid"]], messages=messages,
                                     enabledPluginClassNames=["DICOMScalarVolumePlugin"])
    volumes = [slicer.mrmlScene.GetNodeByID(i) for i in ids or []]
    volumes = [v for v in volumes if v is not None and v.IsA("vtkMRMLScalarVolumeNode")]
    if not volumes:
        raise RuntimeError(f"the series did not load as a volume{': ' + '; '.join(messages) if messages else ''}")
    for extra in volumes[1:]:
        slicer.mrmlScene.RemoveNode(extra)
    volume = volumes[0]
    if volume.GetParentTransformNode() is not None:
        messages.append("irregular geometry: the DICOM plugin's acquisition transform was hardened")
        transform = volume.GetParentTransformNode()
        volume.HardenTransform()
        slicer.mrmlScene.RemoveNode(transform)
    return volume, [str(m) for m in messages]


def save_ct(volume, path):
    path = Path(path)
    partial = path.with_name("ct.partial.nrrd")
    if not slicer.util.saveNode(volume, str(partial), {"useCompression": True}):
        raise RuntimeError(f"could not save {path}")
    os.replace(partial, path)
    volume.SetName("ct")


def load_segmentation(path):
    seg = slicer.util.loadSegmentation(str(path))
    if seg is None:
        raise RuntimeError(f"could not load {path}")
    return seg


def remove_nodes(*nodes):
    for n in nodes:
        if n is not None and slicer.mrmlScene.IsNodePresent(n):
            slicer.mrmlScene.RemoveNode(n)


def _plain(v):
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    try:
        return float(v)
    except (TypeError, ValueError):
        return v


def segment_statistics(seg, volume, segment_ids, feret=True) -> dict:
    """Segment Statistics for ``segment_ids`` of ``seg``: every label-map measurement (volume,
    centroid, Feret diameter, surface area, roundness, flatness, elongation, oriented bounding
    box, principal moments and axes) and, with ``volume``, the default intensity ones (as
    ``hu_*``). ``{segment id: {key: value}}``.

    ``feret=False`` leaves out the Feret diameter. ITK finds it by comparing every pair of
    boundary voxels: seconds for a node, but minutes for a liver on a 5 mm series and hours on a
    1 mm one."""
    import SegmentStatistics
    logic = SegmentStatistics.SegmentStatisticsLogic()
    pn = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScriptedModuleNode", "_HaversackSegmentStatistics")
    try:
        logic.setParameterNode(pn)
        pn.SetParameter("Segmentation", seg.GetID())
        pn.SetParameter("ScalarVolume", volume.GetID() if volume is not None else "")
        pn.SetParameter("visibleSegmentsOnly", "False")
        for plugin in logic.plugins:
            name = plugin.__class__.__name__
            want = {"LabelmapSegmentStatisticsPlugin": [k for k in plugin.keys
                                                        if feret or k != "feret_diameter_mm"],
                    "ScalarVolumeSegmentStatisticsPlugin": plugin.defaultKeys if volume is not None else []
                    }.get(name, [])
            pn.SetParameter(name + ".enabled", str(bool(want)))
            for key in plugin.keys:
                pn.SetParameter(plugin.toLongKey(key) + ".enabled", str(key in want))
        logic.reset()
        for sid in segment_ids:
            logic.updateStatisticsForSegment(sid)
            slicer.app.processEvents()
        stats = logic.getStatistics()
        out = {}
        for sid in stats["SegmentIDs"]:
            row = {}
            for key, value in stats.items():
                if not (isinstance(key, tuple) and key[0] == sid) or "." not in key[1]:
                    continue
                plugin, short = key[1].split(".", 1)
                if plugin.startswith("ScalarVolume"):
                    if short in ("voxel_count", "volume_mm3", "volume_cm3"):
                        continue
                    short = "hu_" + short
                row[short] = _plain(value)
            out[sid] = row
        return out
    finally:
        slicer.mrmlScene.RemoveNode(pn)


def _segments(seg):
    s = seg.GetSegmentation()
    return [(s.GetNthSegmentID(i), s.GetNthSegment(i)) for i in range(s.GetNumberOfSegments())]


def measure_series(sdir, state, profile, volume) -> tuple:
    """Segment Statistics for one series: ``(rows, node_rows)``, also written to ``stats.csv``
    and ``nodes.csv``."""
    sdir = Path(sdir)
    base = batch.series_columns(state["series"])
    analysis = batch.read_json(sdir / "analysis.json") or {}
    meta = {n["node_id"]: n for n in analysis.get("nodes") or []}
    rows, node_rows = [], []
    for m in profile["models"]:
        task = m["task"]
        if not batch.model_done(state, sdir, task):
            continue
        seg = load_segmentation(sdir / batch.task_file(task))
        try:
            wanted = {}
            for sid, segment in _segments(seg):
                name = segment.GetName()
                if m["role"] == "nodes":
                    if not m.get("label") or name.lower() == m["label"].lower() or len(_segments(seg)) == 1:
                        segment.SetName(m["category"])
                        wanted[sid] = (m["category"], name)
                elif name.lower() in profile["organs"]:
                    wanted[sid] = (name.lower(), name)
            stats = segment_statistics(seg, volume, list(wanted), feret=False)   # whole organs, categories
            for sid, (structure, name) in wanted.items():
                rows.append({**base, "model": task, "role": m["role"], "structure": structure, "segment": name,
                             **batch.flatten_stats(stats.get(sid, {}))})
        finally:
            remove_nodes(seg)
        slicer.app.processEvents()
    for cat in profile["categories"]:
        path = sdir / batch.nodes_file(cat)
        if not path.is_file():
            continue
        seg = load_segmentation(path)
        try:
            segs = _segments(seg)
            stats = segment_statistics(seg, volume, [sid for sid, _ in segs])
            for sid, segment in segs:
                n = meta.get(sid, {})
                node_rows.append({**base, "node_id": sid, "segment": segment.GetName(), "category": cat,
                                  "model": n.get("model"), "adjacent": n.get("adjacent"),
                                  "adjacent_mm": n.get("adjacent_mm"), "adjacent_fraction": n.get("adjacent_fraction"),
                                  **batch.flatten_stats(stats.get(sid, {}))})
        finally:
            remove_nodes(seg)
        slicer.app.processEvents()
    first = batch.BASE_COLUMNS + ["model", "role", "structure", "segment"]
    batch.write_csv(sdir / "stats.csv", rows, first)
    batch.write_csv(sdir / "nodes.csv", node_rows, batch.BASE_COLUMNS + ["node_id", "segment", "category", "model"])
    return rows, node_rows


# ------------------------------------------------------------------------------------------------
# the run
# ------------------------------------------------------------------------------------------------


class BatchRun:
    """One pass over the database. ``widget`` provides the step queue (``runSteps``), the
    environment (``logic.env``) and the log; ``on_update(text, table_changed)`` is told about
    progress."""

    def __init__(self, widget, out, profile, tasks, *, device="auto", retry_failed=False,
                 workers=None, clinical=None, on_update=None, profile_path=None):
        self.widget, self.out, self.profile = widget, Path(out), profile
        self.tasks = list(tasks)
        self.device, self.retry_failed = device, retry_failed
        self.workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
        self.clinical = clinical
        self.profile_path = str(profile_path or batch.PROFILE)
        self.on_update = on_update or (lambda text, changed=False: None)
        self.active = False
        self.todo, self.index = [], 0
        self.current_patient = None
        self.touched = set()
        self.durations = []
        self.started = 0.0
        self._caffeinate = None
        self._volume = None
        self._seriesStarted = 0.0

    # -- life cycle --

    def _interpreter(self):
        """``(python, clean environment)`` for analyze.py and track.py: haversack's environment
        when it is installed, else Slicer's own Python (numpy, scipy, SimpleITK are bundled), so
        a workstation that cannot run haversack - an Intel Mac - still analyzes, measures and
        tracks what the cluster segmented."""
        env = self.widget.logic.env
        if env.python.exists():
            return str(env.python), True
        # python-real itself, in Slicer's own environment (PYTHONHOME and the rest, which the
        # launcher that started Slicer set): the PythonSlicer launcher refuses to start it in a
        # quarantined macOS bundle, and macOS's App Management protection can keep the user from
        # clearing the flag
        bin_dir = Path(slicer.app.slicerHome) / "bin"
        names = ("python-real.exe", "PythonSlicer.exe") if sys.platform == "win32" else ("python-real", "PythonSlicer")
        for name in names:
            if (bin_dir / name).exists():
                return str(bin_dir / name), False
        return str(bin_dir / names[-1]), False

    def start(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.can_segment = self.widget.logic.env.installed()
        self.python, self.python_clean = self._interpreter()
        records = scan_database(self.profile["series_rule"])
        # series segmented elsewhere (the cluster) whose DICOM this database does not hold
        known = {r["series_uid"] for r in records}
        for sdir, st in batch.iter_series(self.out):
            s = st.get("series") or {}
            if s.get("series_uid") and s["series_uid"] not in known and st.get("eligible"):
                records.append(dict(s, eligible=True, reasons=st.get("reasons") or [], notes=st.get("notes") or [],
                                    image_type=s.get("image_type") or []))
        records.sort(key=lambda r: (r.get("patient_id") or "", r.get("study_date") or "", r.get("study_time") or "",
                                    r.get("study_uid") or "", batch._float(r.get("series_number"), 9999.0)))
        self.todo = []
        for rec in records:
            sdir = batch.series_dir(self.out, rec)
            state = batch.load_state(sdir)
            if state is None or state.get("eligible") != rec["eligible"] or state.get("reasons") != rec["reasons"]:
                old = state or {}
                state = batch.new_state(rec, rec["eligible"], rec["reasons"], rec["notes"])
                for k in ("models", "analysis", "stats", "warnings"):
                    if old.get(k):
                        state[k] = old[k]
                batch.save_state(sdir, state)
            if rec["eligible"]:
                self.todo.append(rec)
        batch.write_json(self.out / "batch.json", {
            "profile": self.profile.get("id"), "profile_version": self.profile.get("version"),
            "tasks": self.tasks, "device": self.device, "last_started": batch.now_iso(),
            "haversack_source": self.widget.logic.haversackSource(), "slicer": slicer.app.applicationVersion})
        self.index, self.touched, self.durations = 0, set(), []
        self.current_patient = None
        self.active = True
        self.started = time.monotonic()
        self._keepAwake(True)
        self.widget._log(f"Batch: {len(self.todo)} eligible series of {len(records)}; output {self.out}")
        if not self.can_segment:
            self.widget._log("  haversack is not installed here: nothing is segmented. Series already segmented "
                             f"(on the cluster) are analyzed, measured and tracked with {self.python}.")
        self.on_update(self.text(), True)
        self._next()

    def stopped(self, message):
        """The queue stopped early (Cancel, or a step without a fallback failed)."""
        if not self.active:
            return
        self.active = False
        self._keepAwake(False)
        self._clearScene()
        self.widget._log(f"Batch stopped: {message}")
        self.on_update(f"Stopped after {self.index} of {len(self.todo)} series: {message}", True)

    def _finish(self):
        self.active = False
        self._keepAwake(False)
        counts = self._rebuild()
        took = time.monotonic() - self.started
        self.on_update(f"Batch done in {took / 3600:.1f} h: {counts.get('series', 0)} series of "
                       f"{counts.get('subjects', 0)} subjects, {counts.get('tracks', 0)} node tracks. "
                       f"Summaries in {self.out}.", True)
        self.widget._status("Batch done.")
        self.widget._refreshRunButton()

    def text(self) -> str:
        n, done = len(self.todo), self.index
        eta = ""
        if self.durations:
            per = sum(self.durations) / len(self.durations)
            eta = f" · about {per / 60:.0f} min per series, {per * max(0, n - done) / 3600:.1f} h left at most"
        return f"Series {min(done, n)}/{n} · {len(self.touched)} subjects updated{eta}"

    # -- series by series --

    def _next(self):
        if not self.active:
            return
        while self.index < len(self.todo):
            rec = self.todo[self.index]
            if self.current_patient is not None and rec.get("patient_id") != self.current_patient:
                previous = self.current_patient
                self.current_patient = rec.get("patient_id")
                if self._trackNeeded(previous):
                    self._track(previous)
                    return
            self.current_patient = rec.get("patient_id")
            self.index += 1
            sdir = batch.series_dir(self.out, rec)
            state = batch.load_state(sdir)
            pending = batch.pending_models(state, sdir, self.tasks, self.retry_failed) if self.can_segment else []
            if pending or batch.analysis_needed(state, sdir, self.profile) or batch.stats_needed(state, sdir, self.profile):
                self._runSeries(rec, sdir, state, pending)
                return
        if self.current_patient is not None and self._trackNeeded(self.current_patient):
            previous, self.current_patient = self.current_patient, None
            self._track(previous)
            return
        self._finish()

    def _runSeries(self, rec, sdir, state, pending):
        env = self.widget.logic.env
        self._seriesStarted = time.monotonic()
        where = f"{rec.get('patient_id')} {rec.get('study_date')} #{rec.get('series_number')} {rec.get('series_description')}"
        self.widget._log(f"Batch [{self.index}/{len(self.todo)}] {where}: "
                         + (f"{len(pending)} models to run" if pending else "measuring"))
        self.on_update(self.text())
        ct = sdir / "ct.nrrd"
        if pending and not ct.is_file():
            try:
                self.widget._status(f"Batch: loading {where}…")
                slicer.app.processEvents()
                self._volume, messages = load_series(rec)
                state["warnings"] = sorted(set((state.get("warnings") or []) + messages))
                save_ct(self._volume, ct)
                batch.save_state(sdir, state)
            except Exception as exc:
                logging.exception("batch: prepare")
                for task in pending:
                    batch.record_model(state, task, "failed", message=f"could not prepare the input: {exc}")
                batch.save_state(sdir, state)
                self._clearScene()
                qt.QTimer.singleShot(0, self._next)
                return
        steps = []
        for task in pending:
            out_file = sdir / batch.task_file(task)
            m = batch.models_by_task(self.profile).get(task, {})
            command = env.segment_command(ct, task, out_file, device=self.device, folds=m.get("folds"))
            steps.append((f"Batch: {task} on {where}", command, True,
                          self._modelOk(sdir, state, task), self._modelFailed(sdir, state, task)))
        if steps:
            self.widget.runSteps(steps, lambda: self._afterModels(rec, sdir, state))
        else:
            self._afterModels(rec, sdir, state)

    def _modelOk(self, sdir, state, task):
        def ok():
            batch.record_model(state, task, "ok", done=self.widget._lastDone,
                               seconds=time.monotonic() - self.widget._stepStarted)
            batch.save_state(sdir, state)
        return ok

    def _modelFailed(self, sdir, state, task):
        def failed():
            batch.record_model(state, task, "failed", message=self.widget._lastError().lstrip(": ") or "failed",
                               seconds=time.monotonic() - self.widget._stepStarted)
            batch.save_state(sdir, state)
            self.widget._log(f"  {task} failed; recorded, and the batch goes on")
        return failed

    def _afterModels(self, rec, sdir, state):
        if not self.active:
            return
        if batch.analysis_needed(state, sdir, self.profile):
            command = [self.python, str(LIB / "analyze.py"), str(sdir), "--profile", self.profile_path,
                       "--json-progress"]

            def ok():
                a = batch.read_json(sdir / "analysis.json") or {}
                state["analysis"] = {"status": "ok", "when": batch.now_iso(), "inputs": a.get("inputs"),
                                     "nodes": len(a.get("nodes") or []), "warnings": a.get("warnings")}
                batch.save_state(sdir, state)

            def failed():
                state["analysis"] = {"status": "failed", "when": batch.now_iso(),
                                     "message": self.widget._lastError().lstrip(": ")}
                batch.save_state(sdir, state)
            self.widget.runSteps([("Batch: finding the nodes and their neighbours", command, self.python_clean, ok,
                                   failed)],
                                 lambda: self._measure(rec, sdir, state))
        else:
            self._measure(rec, sdir, state)

    def _measure(self, rec, sdir, state):
        if not self.active:
            return
        try:
            if batch.stats_needed(state, sdir, self.profile):
                self.widget._status("Batch: Segment Statistics…")
                slicer.app.processEvents()
                if self._volume is None and (sdir / "ct.nrrd").is_file():
                    self._volume = slicer.util.loadVolume(str(sdir / "ct.nrrd"))
                rows, nodes = measure_series(sdir, state, self.profile, self._volume)
                batch.record_stats(sdir, state, {
                    "status": "ok", "when": batch.now_iso(), "rows": len(rows), "nodes": len(nodes),
                    "inputs": batch.file_signature(batch.stats_inputs(sdir, self.profile))})
        except Exception as exc:
            logging.exception("batch: measure")
            batch.record_stats(sdir, state, {"status": "failed", "when": batch.now_iso(), "message": str(exc)})
            self.widget._log(f"  Segment Statistics failed: {exc}")
        self._clearScene()
        self.touched.add(rec.get("patient_id"))
        self.durations.append(time.monotonic() - self._seriesStarted)
        self._rebuild()
        self.on_update(self.text(), True)
        qt.QTimer.singleShot(0, self._next)

    # -- tracking --

    def _trackNeeded(self, patient_id) -> bool:
        """When a patient's series changed in this run, or they have two measured studies and no
        tracks yet."""
        if not patient_id:
            return False
        tdir = batch.tracking_dir(self.out, patient_id)
        root = batch.subject_dir(self.out, patient_id)
        measured = {p.parent.parent.name for p in root.glob("*/*/nodes.csv")}
        if len(measured) < 2:
            return False
        tracks = tdir / "regions.json"                   # written once every region is tracked
        if not tracks.is_file():
            return True
        newest = max((p.stat().st_mtime for p in root.glob("*/*/nodes.csv")), default=0)
        return patient_id in self.touched or newest > tracks.stat().st_mtime

    def _track(self, patient_id):
        command = [self.python, str(LIB / "track.py"), str(self.out), str(patient_id), "--profile",
                   self.profile_path, "--workers", str(self.workers), "--json-progress"]
        self.widget._log(f"Batch: tracking {patient_id}'s nodes through their time points")

        def done():
            self._rebuild()
            self.on_update(self.text(), True)
            qt.QTimer.singleShot(0, self._next)
        self.widget.runSteps([(f"Batch: registering and tracking {patient_id}", command, self.python_clean, None,
                               lambda: self.widget._log(f"  tracking {patient_id} failed; the batch goes on"))],
                             done)

    # -- helpers --

    def _rebuild(self) -> dict:
        try:
            counts = batch.rebuild_summaries(self.out, self.profile, self.clinical or None)
            for p in counts.get("problems") or []:
                self.widget._log(f"  clinical sheet: {p}")
            return counts
        except Exception as exc:
            logging.exception("batch: summaries")
            self.widget._log(f"  could not rebuild the summaries: {exc}")
            return {}

    def _clearScene(self):
        remove_nodes(self._volume)
        self._volume = None

    def _keepAwake(self, on):
        """macOS: ``caffeinate -i -w <Slicer>`` while the batch runs, so a run of several days is
        not stopped by the machine sleeping."""
        if sys.platform != "darwin":
            return
        if on and self._caffeinate is None:
            self._caffeinate = qt.QProcess()
            self._caffeinate.start("/usr/bin/caffeinate", ["-i", "-w", str(slicer.app.applicationPid())])
        elif not on and self._caffeinate is not None:
            self._caffeinate.kill()
            self._caffeinate = None
