"""Haversack Segment - run haversack's segmentation models on a volume in the scene.

One module for every model haversack runs: its own catalog (TotalSegmentator, MOOSE,
MRSegmentator, CADS, the LNQ lymph-node models, ...), and extra models whose license the user
accepts before the weights are fetched (PanTS). Inference runs as a subprocess - `haversack segment ... --json-progress` - in an
environment the module keeps apart from Slicer's Python (HaversackSegmentLib.environment), with
progress streamed into the panel and a cancel that kills the process.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import qt
import slicer
from slicer.ScriptedLoadableModule import (
    ScriptedLoadableModule,
    ScriptedLoadableModuleLogic,
    ScriptedLoadableModuleTest,
    ScriptedLoadableModuleWidget,
)

from HaversackSegmentLib import batch, batchrun, benchmark, catalog, dashboard, environment, fetch_model, review, stepprogress
from HaversackSegmentLib.remover import TreeRemover
from HaversackSegmentLib.runner import CommandRunner

SETTINGS = "HaversackSegment"


# =============================================================================
# Module
# =============================================================================

class HaversackSegment(ScriptedLoadableModule):
    def __init__(self, parent):
        ScriptedLoadableModule.__init__(self, parent)
        parent.title = "Haversack Segment"
        parent.categories = ["Segmentation"]
        parent.dependencies = []
        parent.contributors = ["Steve Pieper (Isomics)"]
        parent.helpText = (
            "Segment a volume with haversack: TotalSegmentator, MOOSE, MRSegmentator, CADS and "
            "the rest of haversack's catalog, the LNQ lymph-node models, and extra models such as "
            "PanTS whose license you accept before download. Models run in a separate Python "
            "environment the module installs (button at the top), on the GPU when there is one. "
            "The Batch tab runs a profile of models (the LNQ-CLL study's: four lymph-node models and "
            "every liver/spleen model) over the DICOM database, measures the results with Segment "
            "Statistics, and follows each node through a patient's time points; the Review tab shows "
            "them node by node, and Results opens the dashboard."
        )
        parent.acknowledgementText = (
            "haversack: https://github.com/mhalle/haversack. LNQ: https://lnqproject.org. "
            "Each model's own license and citation apply to its results."
        )


# =============================================================================
# Logic
# =============================================================================

class HaversackSegmentLogic(ScriptedLoadableModuleLogic):
    def __init__(self):
        ScriptedLoadableModuleLogic.__init__(self)

    # ----- settings -----

    @staticmethod
    def setting(key, default=""):
        return str(qt.QSettings().value(f"{SETTINGS}/{key}", default) or default)

    @staticmethod
    def setSetting(key, value):
        qt.QSettings().setValue(f"{SETTINGS}/{key}", value)

    @property
    def env(self) -> environment.Environment:
        return environment.Environment.at(self.setting("Home", str(environment.DEFAULT_HOME)))

    def haversackSource(self) -> str:
        return self.setting("HaversackSource", environment.DEFAULT_HAVERSACK)

    # ----- environment -----

    @staticmethod
    def uvBinary() -> str:
        """uv, pip-installed into Slicer's Python on first use (one binary wheel)."""
        try:
            import uv
        except ImportError:
            slicer.util.pip_install("uv")
            import uv
        return uv.find_uv_bin()

    def probeEnvironment(self) -> dict:
        """What the environment's Python runs as (machine, version), or raises."""
        return environment.parse_json_line(self._run(self.env.probe_command(), timeout=60).splitlines())

    def removeEnvironment(self):
        shutil.rmtree(self.env.venv, ignore_errors=True)

    @staticmethod
    def uvBinaryIfPresent():
        """uv if Slicer's Python has it already, else None (installs nothing)."""
        try:
            import uv
            return uv.find_uv_bin()
        except Exception:
            return None

    def diagnosticsHeader(self) -> list:
        """The lines of the diagnosis that need no subprocess (instant): this process and the
        hardware, uv's location, the paths. The rest - uv's version, the environment's Python,
        torch and haversack - are background steps (the widget's Diagnose)."""
        e = self.env
        host = environment.host_info()
        lines = [f"Slicer {slicer.app.applicationVersion}; its Python {host['python']} runs as "
                 f"{host['process_machine']}"
                 + (" under Rosetta" if host["translated"] else "")
                 + ("; hardware: Apple Silicon" if host["hardware_arm64"] and host["system"] == "Darwin" else ""),
                 f"environment wanted: Python {environment.python_request(host)}"
                 + (f" (must run as {environment.expected_machine(host)})" if environment.expected_machine(host) else "")]
        ub = self.uvBinaryIfPresent()
        lines.append(f"uv: {ub} ({environment.binary_arch(ub)})" if ub else
                     "uv: not in Slicer's Python yet; Install adds it")
        lines.append(f"uv cache: {e.uv_cache}; managed Python: {e.python_dir}; step logs: {e.logs}")
        lines.append(f"environment: {e.venv}" + ("" if e.python.exists() else " - none"))
        if e.python.exists():
            lines.append(f"haversack: {e.haversack} {'present' if e.haversack.is_file() else 'MISSING'}")
        lines.append(f"haversack source: {self.haversackSource()}")
        return lines

    def _run(self, command, timeout=120, env=None) -> str:
        """A short command in the haversack environment, its stdout returned."""
        r = subprocess.run([str(c) for c in command], capture_output=True, text=True,
                           timeout=timeout, env=env if env is not None else _clean_env())
        if r.returncode != 0:
            raise RuntimeError(f"{' '.join(map(str, command))} failed:\n{r.stderr.strip()[-2000:]}")
        return r.stdout

    def missingSegmentOptions(self) -> list:
        return environment.missing_segment_options(self._run(self.env.segment_help_command()))

    # ----- models -----

    @staticmethod
    def extraManifest() -> dict:
        return fetch_model.load_manifest()

    def listModels(self) -> list:
        """Every model the module offers, haversack's catalog first. A source that cannot be
        listed is skipped rather than hiding the others; why is kept in ``listProblems``."""
        entries, self.listProblems = [], []
        try:
            entries += catalog.haversack_entries(
                catalog.parse_json_output(self._run(self.env.tasks_command())))
        except Exception as exc:
            self.listProblems.append(f"haversack's catalog could not be listed: {exc}")
        for problem in self.listProblems:
            logging.warning(problem)
        entries += catalog.extra_entries(self.extraManifest(), self.env.models)
        return entries

    # ----- one run's files -----

    def newWorkDir(self) -> Path:
        d = self.env.work / time.strftime("run-%Y%m%d-%H%M%S")
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def saveInput(volumeNode, path) -> str:
        if not slicer.util.saveNode(volumeNode, str(path), {"useCompression": False}):
            raise RuntimeError(f"failed to save {volumeNode.GetName()} to {path}")
        return str(path)

    @staticmethod
    def loadResult(path, entry: dict, volumeNode):
        """Load a haversack ``.seg.nrrd`` as a segmentation on ``volumeNode``'s geometry, with
        the entry's renames (PanTS's leftover ``pancreas`` is ``pancreas_other``)."""
        seg = slicer.util.loadSegmentation(str(path))
        if seg is None:
            raise RuntimeError(f"failed to load segmentation from {path}")
        seg.SetName(slicer.mrmlScene.GenerateUniqueName(catalog.output_name(entry, volumeNode.GetName())))
        seg.SetReferenceImageGeometryParameterFromVolumeNode(volumeNode)
        segmentation = seg.GetSegmentation()
        renames = (entry["data"].get("segment_renames") or {}) if entry["kind"] == "extra" else {}
        for i in range(segmentation.GetNumberOfSegments()):
            segment = segmentation.GetNthSegment(i)
            if segment.GetName() in renames:
                segment.SetName(renames[segment.GetName()])
        seg.SetAttribute("Haversack.model", entry["key"])
        return seg


def _clean_env() -> dict:
    env = dict(slicer.util.startupEnvironment())
    for key in ("PYTHONHOME", "PYTHONPATH", "PYTHONNOUSERSITE"):
        env.pop(key, None)
    return env


# =============================================================================
# Widget
# =============================================================================

class HaversackSegmentWidget(ScriptedLoadableModuleWidget):
    """The panel. Nothing slow runs on Slicer's main thread: installs, downloads, segmentations,
    Diagnose's checks and the model listing are QProcess steps (:class:`CommandRunner`), Uninstall
    deletes a little at a time from a timer (:class:`TreeRemover`), and a one-second heartbeat
    keeps the status line moving while any of them works. No Python threads: Slicer's main thread
    holds the GIL while it idles, so a thread hardly runs."""

    def __init__(self, parent=None):
        ScriptedLoadableModuleWidget.__init__(self, parent)
        self.logic = HaversackSegmentLogic()
        self._runner: Optional[CommandRunner] = None
        self._steps: list = []          # (label, command, clean_env, on_ok[, on_fail[, echo]]) still to run
        self._entries: list = []
        self._workDir: Optional[Path] = None
        self._task = None               # what `haversack segment --task` gets for this run
        self._lastDone: Optional[dict] = None
        self._uv = None                 # stepprogress.UvProgress while a uv step runs
        self._stepLabel = ""
        self._stepText = ""
        self._stepStarted = 0.0
        self._stepCount = (0, 0)        # (this step, steps in the job)
        self._setupJob = None           # "Installing" / "Diagnosing" / "Uninstalling": shown under Setup too
        self._remover = None            # TreeRemover while Uninstall deletes
        self._removerStarted = 0.0
        self._onRemoved = None
        self._quiet: list = []          # runners listing models, alive until they finish
        self._bench = None
        self._recent: list = []
        self._batchRun = None           # batchrun.BatchRun while a batch runs
        self._folderImport = None       # batchrun.FolderImport while a folder is indexed
        self._dashboardWindow = None
        self._profile = batch.load_profile()

    # ----- UI construction -----

    def setup(self):
        ScriptedLoadableModuleWidget.setup(self)
        self.layout.addWidget(self._buildSetupSection())
        self._tabs = qt.QTabWidget()
        segmentTab = qt.QWidget()
        col = qt.QVBoxLayout(segmentTab)
        col.addWidget(self._buildInputSection())
        col.addWidget(self._buildModelSection())
        col.addWidget(self._buildRunSection())
        self._tabs.addTab(segmentTab, "Segment")
        self._tabs.addTab(self._buildBatchTab(), "Batch")
        self._review = review.ReviewPanel(self._batchOutput, self._log)
        self._review.frameListener = self._onReviewFrame
        self._tabs.addTab(self._review.widget, "Review")
        self._tabs.addTab(self._buildResultsTab(), "Results")
        self._tabs.connect("currentChanged(int)", self._onTabChanged)
        self.layout.addWidget(self._tabs)
        self.layout.addWidget(self._buildProgressSection(), 1)
        self._runner = self._newRunner()
        self._runner.progressEvent.connect(self._onEvent)
        self._runner.logLine.connect(self._onLogLine)
        self._runner.finished.connect(self._onStepFinished)
        self._heartbeat = qt.QTimer(self.parent)
        self._heartbeat.setInterval(1000)
        self._heartbeat.connect("timeout()", self._onHeartbeat)
        self._heartbeat.start()
        self._refreshEnvironmentState()

    def _newRunner(self) -> CommandRunner:
        return CommandRunner(self.parent, log_dir=str(self.logic.env.logs),
                             output_mode=self.logic.setting("OutputMode", "pipe"))

    def _buildSetupSection(self):
        box = ctk_collapsible("Setup")
        form = qt.QFormLayout(box)
        self._envStatus = qt.QLabel("checking…")
        self._envStatus.wordWrap = True
        form.addRow(self._envStatus)
        row = qt.QHBoxLayout()
        self._installButton = qt.QPushButton("Install")
        self._installButton.toolTip = ("Create the haversack environment (Python 3.12, uv) and "
                                       "install haversack into it; again to update.")
        self._installButton.connect("clicked()", self._onInstallClicked)
        self._uninstallButton = qt.QPushButton("Uninstall…")
        self._uninstallButton.toolTip = ("Remove the environment, and optionally what it downloaded, so that "
                                         "Install starts from nothing. Model weights are kept.")
        self._uninstallButton.connect("clicked()", self._onUninstallClicked)
        self._diagnoseButton = qt.QPushButton("Diagnose")
        self._diagnoseButton.toolTip = ("Write what this setup is into the log below: Slicer's Python and "
                                        "its architecture, uv, the environment's Python, torch and haversack.")
        self._diagnoseButton.connect("clicked()", self._onDiagnoseClicked)
        for b in (self._installButton, self._uninstallButton, self._diagnoseButton):
            row.addWidget(b)
        form.addRow(row)
        # Install, Uninstall and Diagnose show their progress here as well as under Progress,
        # which may be scrolled out of view
        self._setupBar = qt.QProgressBar()
        self._setupBar.setRange(0, 100)
        self._setupBar.visible = False
        form.addRow(self._setupBar)

        advanced = ctk_collapsible("Advanced", collapsed=True)
        aform = qt.QFormLayout(advanced)
        self._homeEdit = qt.QLineEdit(self.logic.setting("Home", str(environment.DEFAULT_HOME)))
        self._homeEdit.toolTip = ("Holds the environment (env/), its downloads (uv-cache/, python/), extra "
                                  "models (models/), step logs (logs/) and run files (work/).")
        self._haversackEdit = qt.QLineEdit(self.logic.haversackSource())
        self._haversackEdit.toolTip = ("What `uv pip install` installs for haversack: a requirement "
                                       "(git URL, @branch) or a local checkout path (installed editable).")
        for edit, key in ((self._homeEdit, "Home"), (self._haversackEdit, "HaversackSource")):
            edit.connect("editingFinished()", lambda e=edit, k=key: self._onSettingEdited(k, e))
        self._outputCombo = qt.QComboBox()
        self._outputCombo.addItems(["pipe", "file"])
        self._outputCombo.setCurrentIndex(max(0, self._outputCombo.findText(self.logic.setting("OutputMode", "pipe"))))
        self._outputCombo.toolTip = ("How a step's output reaches this panel. pipe: the operating system "
                                     "signals each line (with a fallback check when it goes quiet). file: "
                                     "output goes to a log file that is read four times a second - try it "
                                     "if progress only appears when a step ends.")
        self._outputCombo.connect("currentIndexChanged(int)", self._onOutputModeChanged)
        aform.addRow("Home:", self._homeEdit)
        aform.addRow("haversack:", self._haversackEdit)
        aform.addRow("Output:", self._outputCombo)
        form.addRow(advanced)
        return box

    def _buildInputSection(self):
        box = ctk_collapsible("Input")
        form = qt.QFormLayout(box)
        self._inputSelector = slicer.qMRMLNodeComboBox()
        self._inputSelector.nodeTypes = ["vtkMRMLScalarVolumeNode"]
        self._inputSelector.addEnabled = False
        self._inputSelector.removeEnabled = False
        self._inputSelector.noneEnabled = True
        self._inputSelector.setMRMLScene(slicer.mrmlScene)
        self._inputSelector.connect("currentNodeChanged(vtkMRMLNode*)", lambda _n: self._refreshRunButton())
        form.addRow("Volume:", self._inputSelector)
        self._deviceCombo = qt.QComboBox()
        self._deviceCombo.addItems(["auto", "mps", "cuda", "cpu"])
        self._deviceCombo.toolTip = "auto: CUDA, then Apple Silicon (MPS), then CPU."
        form.addRow("Device:", self._deviceCombo)
        return box

    def _buildModelSection(self):
        box = ctk_collapsible("Model")
        lay = qt.QVBoxLayout(box)
        row = qt.QHBoxLayout()
        self._filterEdit = qt.QLineEdit()
        self._filterEdit.placeholderText = "filter: name, modality, description…"
        self._filterEdit.connect("textChanged(QString)", self._applyFilter)
        refresh = qt.QPushButton("Refresh")
        refresh.connect("clicked()", self._refreshEnvironmentState)
        row.addWidget(self._filterEdit, 1)
        row.addWidget(refresh, 0)
        lay.addLayout(row)
        self._modelTree = qt.QTreeWidget()
        self._modelTree.setHeaderLabels(["Model", "Modality", "Weights", "License"])
        self._modelTree.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self._modelTree.setMinimumHeight(220)
        self._modelTree.connect("itemSelectionChanged()", self._onModelSelected)
        lay.addWidget(self._modelTree)
        self._modelInfo = qt.QLabel("")
        self._modelInfo.wordWrap = True
        self._modelInfo.setStyleSheet("color: gray;")
        lay.addWidget(self._modelInfo)
        self._transposeCheck = qt.QCheckBox("Allow transposed plans (--allow-transpose)")
        self._transposeCheck.toolTip = ("Some models (dentalsegmentator:base, totalvibe:vibe_sagittal, "
                                        "totalvibe:pancreas) permute axes; haversack refuses them unless asked.")
        lay.addWidget(self._transposeCheck)
        return box

    def _buildRunSection(self):
        box = qt.QWidget()
        col = qt.QVBoxLayout(box)
        col.setContentsMargins(0, 0, 0, 0)
        row = qt.QHBoxLayout()
        col.addLayout(row)
        self._runHint = qt.QLabel("")
        self._runHint.wordWrap = True
        self._runHint.setStyleSheet("color: gray;")
        col.addWidget(self._runHint)
        self._runButton = qt.QPushButton("Segment")
        self._runButton.setDefault(True)
        self._runButton.connect("clicked()", self._onRunClicked)
        self._benchButton = qt.QPushButton("Benchmark")
        self._benchButton.toolTip = (f"Segment Slicer's {benchmark.SAMPLE} sample with {benchmark.TASK} twice and "
                                     "report the timings and this machine (OS, CPU, RAM, GPU) as a block to "
                                     "paste into a GitHub issue; it is copied to the clipboard.")
        self._benchButton.connect("clicked()", self._onBenchmarkClicked)
        self._cancelButton = qt.QPushButton("Cancel")
        self._cancelButton.enabled = False
        self._cancelButton.connect("clicked()", self._onCancelClicked)
        row.addWidget(self._runButton, 1)
        row.addWidget(self._benchButton, 0)
        row.addWidget(self._cancelButton, 0)
        return box

    def _buildBatchTab(self):
        import ctk
        tab = qt.QWidget()
        lay = qt.QVBoxLayout(tab)
        form = qt.QFormLayout()
        lay.addLayout(form)
        self._importPath = ctk.ctkPathLineEdit()
        self._importPath.filters = ctk.ctkPathLineEdit.Dirs
        self._importPath.currentPath = self.logic.setting("BatchImportFolder", "")
        self._importPath.toolTip = ("A folder of DICOM files, e.g. the cases `rclone copy` brought down from Dropbox. "
                                    "Import indexes new files into Slicer's DICOM database and leaves them where "
                                    "they are - so keep the folder, and use `rclone copy`, not `sync`.")
        self._importButton = qt.QPushButton("Import folder")
        self._importButton.connect("clicked()", self._onImportClicked)
        row = qt.QHBoxLayout()
        row.addWidget(self._importPath, 1)
        row.addWidget(self._importButton)
        form.addRow("DICOM folder:", row)
        self._outputPath = ctk.ctkPathLineEdit()
        self._outputPath.filters = ctk.ctkPathLineEdit.Dirs
        self._outputPath.currentPath = self.logic.setting("BatchOutput", "")
        self._outputPath.toolTip = ("Where every series' results, the per-subject CSVs, the summaries and the node "
                                    "tracks go. It holds patient IDs, dates and accession numbers: keep it local, "
                                    "outside any repository.")
        self._outputPath.connect("currentPathChanged(QString)",
                                 lambda p: self.logic.setSetting("BatchOutput", str(p)))
        form.addRow("Output folder:", self._outputPath)
        self._batchModels = qt.QListWidget()
        self._batchModels.setMaximumHeight(170)
        self._batchModels.toolTip = ("The profile's models (Resources/batch_lnq_cll.json). Unticking one skips it; "
                                     "ticking one later runs only it on the series already done.")
        chosen = [t for t in self.logic.setting("BatchTasks", "").split(",") if t]
        for m in self._profile["models"]:
            item = qt.QListWidgetItem(f"{m['task']}   ({m['role']}{': ' + m['category'] if m.get('category') else ''})")
            item.setFlags(item.flags() | qt.Qt.ItemIsUserCheckable)
            on = (m["task"] in chosen) if chosen else m.get("default", True)
            item.setCheckState(qt.Qt.Checked if on else qt.Qt.Unchecked)
            item.setData(qt.Qt.UserRole, m["task"])
            if m.get("note"):
                item.setToolTip(m["note"])
            self._batchModels.addItem(item)
        self._batchModels.connect("itemChanged(QListWidgetItem*)", lambda _i: self.logic.setSetting(
            "BatchTasks", ",".join(self._batchTasks())))
        form.addRow("Models:", self._batchModels)
        opts = qt.QHBoxLayout()
        self._retryCheck = qt.QCheckBox("Retry failed models")
        self._retryCheck.toolTip = "Off: a model that failed on a series is not tried again there."
        self._workersSpin = qt.QSpinBox()
        self._workersSpin.setRange(1, 64)
        self._workersSpin.setValue(int(self.logic.setting("BatchWorkers", str(max(1, min(8, (os.cpu_count() or 2) // 2))))))
        self._workersSpin.toolTip = "Processes for the per-structure registrations (CPU)."
        self._workersSpin.connect("valueChanged(int)", lambda v: self.logic.setSetting("BatchWorkers", str(v)))
        opts.addWidget(self._retryCheck)
        opts.addStretch(1)
        opts.addWidget(qt.QLabel("Registration workers:"))
        opts.addWidget(self._workersSpin)
        form.addRow(opts)
        buttons = qt.QHBoxLayout()
        self._scanButton = qt.QPushButton("Scan")
        self._scanButton.toolTip = "List the database's series, which ones run, and what is done; runs nothing."
        self._scanButton.connect("clicked()", self._onScanClicked)
        self._batchButton = qt.QPushButton("Run batch")
        self._batchButton.toolTip = ("Segment, analyze and measure every eligible series that still needs it, then "
                                     "track each patient's nodes. Safe to stop and run again: done work is skipped.")
        self._batchButton.connect("clicked()", self._onBatchClicked)
        self._batchCancel = qt.QPushButton("Cancel")
        self._batchCancel.enabled = False
        self._batchCancel.connect("clicked()", self._onCancelClicked)
        buttons.addWidget(self._scanButton)
        buttons.addWidget(self._batchButton, 1)
        buttons.addWidget(self._batchCancel)
        lay.addLayout(buttons)
        self._batchStatus = qt.QLabel("")
        self._batchStatus.wordWrap = True
        lay.addWidget(self._batchStatus)
        self._seriesTable = qt.QTableWidget(0, 9)
        self._seriesTable.setHorizontalHeaderLabels(["Patient", "Date", "Accession", "#", "Description", "mm",
                                                     "Slices", "Status", "Why / notes"])
        self._seriesTable.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self._seriesTable.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self._seriesTable.verticalHeader().setVisible(False)
        self._seriesTable.setSortingEnabled(True)
        self._seriesTable.setMinimumHeight(200)
        lay.addWidget(self._seriesTable, 1)
        return tab

    def _buildResultsTab(self):
        import ctk
        tab = qt.QWidget()
        lay = qt.QVBoxLayout(tab)
        form = qt.QFormLayout()
        lay.addLayout(form)
        self._clinicalPath = ctk.ctkPathLineEdit()
        self._clinicalPath.filters = ctk.ctkPathLineEdit.Files
        self._clinicalPath.nameFilters = ["CSV (*.csv)"]
        self._clinicalPath.currentPath = self.logic.setting("BatchClinical", "")
        self._clinicalPath.toolTip = ("The clinical sheet (iwCLL SPD, % change, liver/spleen, overall response) as "
                                      "CSV with an accession-number column; its columns are joined to "
                                      "summary_series.csv as clin_*.")
        self._clinicalPath.connect("currentPathChanged(QString)",
                                   lambda p: self.logic.setSetting("BatchClinical", str(p)))
        form.addRow("Clinical CSV:", self._clinicalPath)
        row = qt.QHBoxLayout()
        rebuild = qt.QPushButton("Rebuild summaries")
        rebuild.toolTip = "Rebuild every CSV summary from the series folders (and join the clinical sheet)."
        rebuild.connect("clicked()", self._onRebuildClicked)
        self._dashboardButton = qt.QPushButton("Open dashboard")
        self._dashboardButton.connect("clicked()", self._onDashboardClicked)
        folder = qt.QPushButton("Show folder")
        folder.connect("clicked()", lambda: qt.QDesktopServices.openUrl(qt.QUrl.fromLocalFile(self._batchOutput())))
        for b in (rebuild, self._dashboardButton, folder):
            row.addWidget(b)
        lay.addLayout(row)
        self._resultsInfo = qt.QLabel("")
        self._resultsInfo.wordWrap = True
        lay.addWidget(self._resultsInfo)
        lay.addStretch(1)
        return tab

    def _buildProgressSection(self):
        box = self._progressBox = ctk_collapsible("Progress")
        lay = qt.QVBoxLayout(box)
        self._statusLabel = qt.QLabel("idle")
        self._statusLabel.wordWrap = True
        self._progressBar = qt.QProgressBar()
        self._progressBar.setRange(0, 100)
        self._logView = qt.QPlainTextEdit()
        self._logView.setReadOnly(True)
        self._logView.setMaximumBlockCount(5000)
        self._logView.setFont(qt.QFontDatabase.systemFont(qt.QFontDatabase.FixedFont))
        lay.addWidget(self._statusLabel)
        lay.addWidget(self._progressBar)
        lay.addWidget(self._logView, 1)
        return box

    # ----- state -----

    def _busy(self) -> bool:
        return (self._runner is not None and (self._runner.isRunning() or bool(self._steps))) \
            or self._remover is not None or (self._batchRun is not None and self._batchRun.active) \
            or self._folderImport is not None

    def _refreshEnvironmentState(self):
        """The environment's status and the model list. Checking haversack and listing its catalog
        start Python in the environment, which can take seconds, so both run as background steps
        and fill the panel in when they answer."""
        if self._busy():
            return                                   # re-run when the job finishes
        env = self.logic.env
        extra = catalog.extra_entries(self.logic.extraManifest(), env.models)
        if not env.installed():
            if env.python.exists():
                self._envStatus.text = (f"{env.venv} exists, but haversack is not installed in it: the last "
                                        "Install did not finish. Click Install again; Diagnose and the log "
                                        "below say why it stopped.")
            else:
                self._envStatus.text = (environment.unsupported_reason(environment.host_info()) or
                                        f"Not installed. Install creates {env.venv} (about 2 GB with torch).")
            self._installButton.text = "Install"
            self._showModels(extra)
            return
        self._installButton.text = "Update"
        self._envStatus.text = f"Checking haversack in {env.venv}…"
        self._showModels(self._entries if any(e["kind"] == "haversack" for e in self._entries) else extra)

        def helpDone(code, status, r):
            if status == "cancelled":                # Uninstall stopped it
                return
            if status != "ok":
                self._envStatus.text = (f"Installed at {env.venv}, but haversack does not start; "
                                        "Diagnose says more. Its output:")
                for line in r.lines[-15:]:
                    self._log("  " + line)
                self._showModels(extra)
                return
            missing = environment.missing_segment_options("\n".join(r.lines))
            self._envStatus.text = (f"haversack in {env.venv} is too old for this module (no "
                                    f"{', '.join(missing)}). Update, or set its source under Advanced."
                                    if missing else f"Ready: {env.venv}")
            self._envStatus.text += " Listing models…"
            self._runQuiet(env.tasks_command(), tasksDone)

        def tasksDone(code, status, r):
            if status == "cancelled":
                return
            self._envStatus.text = self._envStatus.text.replace(" Listing models…", "")
            entries = []
            try:
                if status != "ok":
                    raise RuntimeError("\n".join(r.lines[-10:]))
                entries = catalog.haversack_entries(catalog.parse_json_output("\n".join(r.stdoutLines)))
            except Exception as exc:
                self._log(f"haversack's catalog could not be listed: {exc}")
            self._showModels(entries + extra)

        self._runQuiet(env.segment_help_command(), helpDone)

    def _runQuiet(self, command, done):
        """A short background command whose output is collected rather than shown."""
        r = self._newRunner()
        r.lines = []
        r.logLine.connect(lambda line: r.lines.append(line))
        self._quiet.append(r)

        def finished(code, status):
            self._quiet.remove(r)
            done(code, status, r)
        r.finished.connect(finished)
        r.start(command, clean_environment=True)

    def _showModels(self, entries):
        self._entries = list(entries)
        selected = self._selectedEntry()
        self._modelTree.clear()
        groups = {}
        for e in self._entries:
            parent = groups.get(e["group"])
            if parent is None:
                parent = groups[e["group"]] = qt.QTreeWidgetItem(self._modelTree, [e["group"]])
                parent.setFlags(qt.Qt.ItemIsEnabled)
                parent.setExpanded(True)
            weights = {True: "installed", False: "download", None: ""}[e["installed"]]
            item = qt.QTreeWidgetItem(parent, [e["title"], e["modality"], weights, e["license"]])
            item.setToolTip(0, e["description"])
            item.setData(0, qt.Qt.UserRole, e["key"])
            if selected and selected["key"] == e["key"]:
                item.setSelected(True)
        self._modelTree.resizeColumnToContents(0)
        self._applyFilter(self._filterEdit.text)
        self._refreshRunButton()

    def _applyFilter(self, text):
        words = str(text).lower().split()
        root = self._modelTree.invisibleRootItem()
        for g in range(root.childCount()):
            group = root.child(g)
            for i in range(group.childCount()):
                item = group.child(i)
                e = self._entry(item.data(0, qt.Qt.UserRole))
                hay = " ".join([e["title"], e["modality"], e["description"], e["key"]]).lower()
                item.setHidden(not all(w in hay for w in words))

    def _entry(self, key):
        return next((e for e in self._entries if e["key"] == key), None)

    def _selectedEntry(self):
        items = self._modelTree.selectedItems() if hasattr(self, "_modelTree") else []
        return self._entry(items[0].data(0, qt.Qt.UserRole)) if items else None

    def _onModelSelected(self):
        e = self._selectedEntry()
        self._modelInfo.text = "" if e is None else f"{e['key']} — {e['description']}"
        self._refreshRunButton()

    def _refreshRunButton(self):
        if not hasattr(self, "_cancelButton"):       # the selector signals while the panel is built
            return
        busy = self._busy()
        e = self._selectedEntry()
        installed = self.logic.env.installed()
        why = ("" if busy else
               "Segment needs the environment: click Install under Setup." if not installed else
               "Choose a model in the list above." if e is None else
               "Choose an input volume." if self._inputSelector.currentNode() is None else "")
        self._runButton.enabled = not busy and not why
        self._runHint.text = why
        for b in (self._installButton, self._uninstallButton, self._diagnoseButton):
            b.enabled = not busy
        self._benchButton.enabled = not busy and installed
        self._cancelButton.enabled = busy
        if hasattr(self, "_batchButton"):
            self._batchButton.enabled = not busy
            self._batchButton.toolTip = (
                "Segment, analyze and measure every eligible series that still needs it, then track each patient."
                if installed else
                "haversack is not installed here, so nothing is segmented: series segmented elsewhere (the cluster's "
                "batch folder) are analyzed, measured with Segment Statistics and tracked.")
            for b in (self._scanButton, self._importButton):
                b.enabled = not busy
            self._batchCancel.enabled = busy

    def _onSettingEdited(self, key, edit):
        self.logic.setSetting(key, edit.text.strip())
        self._runner.log_dir = str(self.logic.env.logs)
        self._refreshEnvironmentState()

    def _onOutputModeChanged(self, _index):
        mode = self._outputCombo.currentText
        self.logic.setSetting("OutputMode", mode)
        self._runner.output_mode = mode

    # ----- progress -----

    def _setFraction(self, fraction):
        """A real fraction moves the bar; None makes it a busy indicator (no fraction known yet).
        During Install, Uninstall and Diagnose the bar under Setup does the same."""
        bars = [self._progressBar] + ([self._setupBar] if self._setupJob else [])
        for bar in bars:
            if fraction is None:
                if bar.maximum != 0:
                    bar.setRange(0, 0)
            else:
                if bar.maximum == 0:
                    bar.setRange(0, 100)
                bar.setValue(int(100 * min(max(fraction, 0.0), 1.0)))

    def _beginSetupJob(self, name):
        """Install, Uninstall or Diagnose starts: its progress shows under Setup, and the
        Progress section opens."""
        self._setupJob = name
        self._setupBar.visible = True
        self._progressBox.collapsed = False
        self._setFraction(None)

    def _endSetupJob(self):
        self._setupJob = None
        self._setupBar.visible = False

    def _render(self):
        """The status line: the current step's own words, how long it has run, and a note when it
        has been quiet for a while (a big download or a long model load says nothing)."""
        if self._runner is not None and self._runner.isRunning():
            n, total = self._stepCount
            where = f"[{n}/{total}] " if total > 1 else ""
            elapsed = stepprogress.human_seconds(time.monotonic() - self._stepStarted)
            quiet = time.monotonic() - self._runner.lastOutput
            note = f" · no output for {stepprogress.human_seconds(quiet)}, still running" if quiet > 20 else ""
            text = f"{where}{self._stepText} · {elapsed}{note}"
        elif self._remover is not None:
            elapsed = stepprogress.human_seconds(time.monotonic() - self._removerStarted)
            text = f"Uninstalling: {self._remover.text()} · {elapsed}"
        else:
            return
        self._statusLabel.text = text
        if self._setupJob:
            self._envStatus.text = text

    def _onHeartbeat(self):
        self._render()

    def _onLogLine(self, line):
        if getattr(self, "_echo", True) or line.startswith(("$ ", "output delivery")):
            self._log(line)
        if self._uv is not None and self._uv.feed(line):
            self._stepText = f"{self._stepLabel}: {self._uv.text()}"
            frac = self._uv.fraction()
            if frac is not None:
                self._setFraction(frac)
            self._render()

    def _onEvent(self, text):
        ev = json.loads(text)
        kind = ev.get("event")
        if ev["source"] == "haversack":
            if kind == "progress":
                stage, detail = ev.get("stage") or "", ev.get("detail") or ""
                if stage == "weights" and ev.get("n_steps"):
                    # a first use's weights install: its own bytes, not the run's fraction
                    self._setFraction(ev["step"] / ev["n_steps"])
                    self._stepText = (f"{self._stepLabel}: downloading weights {detail} "
                                      f"{stepprogress.human_bytes(ev['step'])} of "
                                      f"{stepprogress.human_bytes(ev['n_steps'])}")
                else:
                    self._setFraction(float(ev.get("fraction") or 0))
                    steps = f" {ev['step']}/{ev['n_steps']}" if ev.get("n_steps") else ""
                    parts = f" [part {ev['part'] + 1}/{ev['n_parts']}]" if ev.get("n_parts", 1) > 1 else ""
                    self._stepText = f"{self._stepLabel}: {stage}{parts}{steps} {detail}".strip()
                self._render()
            elif kind == "done":
                self._lastDone = ev
            elif kind == "error":
                self._log(f"haversack error ({ev.get('kind')}): {ev.get('message')}")
            elif kind == "log":
                self._log(ev.get("message", ""))
            return
        if ev["source"] in ("analyze", "track"):        # the batch's own background steps
            if kind == "progress":
                if ev.get("fraction") is not None:
                    self._setFraction(float(ev["fraction"]))
                self._stepText = f"{self._stepLabel}: {ev.get('detail') or ''}".rstrip(": ")
                self._render()
            elif kind == "done":
                self._log(f"  {ev['source']}: " + ", ".join(f"{k} {v}" for k, v in ev.items()
                                                          if k not in ("event", "source", "warnings")))
            elif kind == "error":
                self._log(f"{ev['source']} error: {ev.get('message')}")
            return
        done = ev.get("bytes") if "bytes" in ev else ev.get("bytes_done")
        total = ev.get("total") if "total" in ev else ev.get("bytes_total")
        if done is not None and total:
            self._setFraction(done / total)
            self._stepText = (f"{self._stepLabel}: {ev.get('file') or ev.get('asset') or ''} "
                              f"{stepprogress.human_bytes(done)} of {stepprogress.human_bytes(total)}")
            self._render()
        elif kind == "error":
            self._log(f"{ev['source']} error: {ev.get('message')}")
        else:
            self._log(f"[{ev['source']}] {kind}")

    # ----- Uninstall's deleting, a little at a time from a timer -----

    def _removeInSteps(self, paths, done):
        """Delete ``paths`` with :class:`TreeRemover`, about 40 ms of work per timer tick so Slicer
        keeps answering; ``done(remover)`` when it ends (or is cancelled)."""
        self._remover = TreeRemover(paths)
        self._removerStarted = time.monotonic()
        self._onRemoved = done
        self._setFraction(None)
        self._refreshRunButton()
        self._render()
        qt.QTimer.singleShot(0, self._removeSome)

    def _removeSome(self):
        r = self._remover
        if r is None:                                    # cancelled
            return
        more = r.step(0.04)
        self._setFraction(r.fraction())
        if more:
            qt.QTimer.singleShot(10, self._removeSome)   # let Slicer handle its events between
            return
        self._render()
        self._finishRemoving()

    def _finishRemoving(self):
        r, done = self._remover, self._onRemoved
        self._remover, self._onRemoved = None, None
        self._refreshRunButton()
        if done:
            done(r)

    # ----- actions -----

    def _onDiagnoseClicked(self):
        """The instant part first, then uv, the environment's Python, torch and haversack as
        background steps; a check that fails is reported and the next one still runs."""
        env = self.logic.env
        self._beginSetupJob("Diagnosing")
        self._log("Diagnosis:")
        for line in self.logic.diagnosticsHeader():
            self._log("  " + line)
        host = environment.host_info()

        def out():
            return "\n".join(self._runner.stdoutLines)

        def failed(what):
            return lambda: self._log(f"  {what} - FAILED (its output is above)")

        def probeOk():
            probe = environment.parse_json_line(self._runner.stdoutLines)
            problem = environment.check_probe(probe, host)
            self._log(f"  environment Python {probe['version']} runs as {probe['machine']}"
                      + (f" - PROBLEM: {problem}" if problem else " - ok"))

        def verifyOk():
            v = environment.parse_json_line(self._runner.stdoutLines)
            self._log(f"  torch {v['torch']} (cuda {v['cuda']}, mps {v['mps']}), haversack {v['haversack']}")

        def helpOk():
            missing = environment.missing_segment_options(out())
            self._log("  haversack segment options: " + (
                "ok" if not missing else "MISSING " + ", ".join(missing) + " - its source is too old"))

        steps = []
        uv = self.logic.uvBinaryIfPresent()
        if uv:
            steps.append(("Diagnosing: uv's version", [uv, "--version"], True,
                          lambda: self._log("  " + out().strip()), failed("uv --version")))
        if env.python.exists():
            steps.append(("Diagnosing: the environment's Python", env.probe_command(), True, probeOk,
                          failed("the environment's Python does not run")))
            if env.haversack.is_file():
                steps.append(("Diagnosing: importing torch and haversack (can take a minute the first time)",
                              env.verify_command(), True, verifyOk, failed("importing torch and haversack")))
                steps.append(("Diagnosing: haversack segment --help", env.segment_help_command(), True, helpOk,
                              failed("haversack segment --help"), False))
        self._steps = steps

        def diagnosed():
            self._endSetupJob()
            self._setFraction(1.0)
            self._status("Diagnosis is in the log below. (Select it and copy it to share.)")
            self._refreshEnvironmentState()
        self._onAllDone = diagnosed
        self._startJob()

    def _onUninstallClicked(self):
        env = self.logic.env
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setWindowTitle("Uninstall haversack's environment")
        box.setText("Remove the environment so that Install starts again?")
        box.setInformativeText(
            f"<p><b>Environment only</b> removes {env.venv}; a reinstall reuses the downloads it "
            f"kept, so it is quick.</p><p><b>Environment and downloads</b> also removes {env.uv_cache} "
            f"and {env.python_dir}, so a reinstall downloads everything again (about 2 GB) - the way to "
            "see Install's progress from the start.</p><p>Model weights are kept either way.</p>")
        envOnly = box.addButton("Environment only", qt.QMessageBox.AcceptRole)
        everything = box.addButton("Environment and downloads", qt.QMessageBox.DestructiveRole)
        box.addButton(qt.QMessageBox.Cancel)
        box.setDefaultButton(qt.QMessageBox.Cancel)
        box.exec_()
        clicked = box.clickedButton()
        if clicked not in (envOnly, everything):
            return
        # the model listing runs the environment's Python, which Windows will not let us delete
        for r in list(self._quiet):
            r.cancel()
        paths = env.uninstall_paths(downloads=clicked == everything)
        self._logView.clear()
        self._beginSetupJob("Uninstalling")
        self._log("Uninstalling: removing " + ", ".join(str(p) for p in paths))

        def done(r):
            self._endSetupJob()
            left = [p for p in paths if p.exists()]
            if r.done and not r.failures and not left:
                self._setFraction(1.0)
                self._status(f"Uninstalled ({r.text()}). Install sets it up again.")
            else:
                for path, message in r.failed:
                    self._log(f"  could not remove {path}: {message}")
                why = ("stopped" if not r.done else
                       f"{r.failures:,} files or folders could not be removed (in use? a program from the "
                       "environment may still run - close it, or restart Slicer, and Uninstall again)")
                self._setFraction(0)
                self._status(f"Uninstall {why}; still present: {', '.join(map(str, left)) or 'nothing'}.")
            self._refreshEnvironmentState()
        self._removeInSteps(paths, done)

    def _onInstallClicked(self):
        self._logView.clear()
        env = self.logic.env
        host = environment.host_info()
        unsupported = environment.unsupported_reason(host)
        if unsupported:                                  # it would fail at torch, after a long download
            self._status(unsupported)
            return
        self._beginSetupJob("Installing")
        self._status("Installing: adding uv to Slicer's Python…")
        slicer.app.processEvents()                       # show that before pip_install blocks
        try:
            uv = self.logic.uvBinary()
        except Exception as exc:
            logging.exception("uv install failed")
            self._endSetupJob()
            bundle = Path(slicer.app.applicationDirPath()).parents[1] if sys.platform == "darwin" else None
            if bundle is not None and environment.quarantined(bundle):
                self._status(f"Could not install uv into Slicer's Python: macOS has quarantined {bundle}, so "
                             "Slicer's own Python launcher refuses to start (\"Application is NOT executable … "
                             "python-real\"). Clear the flag, restart Slicer and click Install again:\n"
                             f"  xattr -dr com.apple.quarantine '{bundle}'")
            else:
                self._status(f"Could not install uv into Slicer's Python: {exc}")
            self._refreshEnvironmentState()
            return
        for line in self.logic.diagnosticsHeader():
            self._log("  " + line)
        # --allow-existing keeps an environment as it is, so one built for the wrong architecture
        # (an x86_64 Python on Apple Silicon, from a Slicer under Rosetta), or whose Python does
        # not start, is replaced (--clear) by the create step
        replace = {"yes": False}

        def existingOk():
            problem = environment.check_probe(environment.parse_json_line(self._runner.stdoutLines), host)
            if problem:
                self._log(f"  replacing {env.venv}: {problem}")
                replace["yes"] = True

        def existingFailed():
            self._log(f"  replacing {env.venv}: its Python does not run")
            replace["yes"] = True

        def checkPython():
            probe = environment.parse_json_line(self._runner.stdoutLines)
            self._log(f"  environment Python {probe['version']} runs as {probe['machine']}")
            problem = environment.check_probe(probe, host)
            if problem:
                raise RuntimeError(problem)

        def checkInstall():
            v = environment.parse_json_line(self._runner.stdoutLines)
            self._log(f"  torch {v['torch']} (cuda {v['cuda']}, mps {v['mps']}), haversack {v['haversack']}, "
                      f"running as {v['machine']}")
            if environment.expected_machine(host) == "arm64" and not v["mps"]:
                self._log("  note: torch does not see the Apple GPU (MPS); segmentation will use the CPU")

        steps = [("Installing: checking the existing environment", env.probe_command(), True,
                  existingOk, existingFailed)] if env.python.exists() else []
        self._steps = steps + [
            (f"Installing: creating the environment (Python {environment.python_request(host)})",
             lambda: env.create_command(uv, host, clear=replace["yes"]), True, None),
            ("Installing: checking the environment's Python", env.probe_command(), True, checkPython),
            ("Installing haversack (several minutes and about 2 GB the first time)",
             env.install_command(uv, self.logic.haversackSource()), True, None),
            ("Installing: checking torch and haversack", env.verify_command(), True, checkInstall),
        ]

        def installed():
            self._endSetupJob()
            self._setFraction(1.0)
            self._status("Installed.")
            self._refreshEnvironmentState()
        self._onAllDone = installed
        self._startJob()

    def _prepareInput(self, volume) -> tuple:
        self._workDir = self.logic.newWorkDir()
        inPath = self._workDir / "input.nrrd"
        self._status(f"Saving {volume.GetName()}…")
        self.logic.saveInput(volume, inPath)
        return inPath

    def _onRunClicked(self):
        e = self._selectedEntry()
        volume = self._inputSelector.currentNode()
        if e is None or volume is None:
            return
        env = self.logic.env
        self._logView.clear()
        try:
            inPath = self._prepareInput(volume)
        except Exception as exc:
            self._status(str(exc))
            return
        outPath = self._workDir / "labels.seg.nrrd"
        extra = ["--allow-transpose"] if self._transposeCheck.checked else []
        device = self._deviceCombo.currentText
        steps = []
        folds = None              # a catalog task runs the ensemble its catalog states (lnq:*)
        if e["kind"] == "haversack":
            self._task = e["data"]["name"]
        else:
            m = e["data"]
            if not fetch_model.is_installed(m, env.models):
                if not self._askLicense(m):
                    self._status("Cancelled: the license was not accepted.")
                    return
                # the environment's Python, not PythonSlicer: a quarantined Slicer bundle's
                # launcher refuses to start python-real (seen with 5.10 and 5.12 on macOS)
                cmd = [str(env.python), str(Path(fetch_model.__file__)), m["id"], "--dest", str(env.models),
                       "--accept-license", m["license"]["id"], "--json-progress"]
                steps.append((f"Downloading {m['display_name']}", cmd, True, None))
            extra += m.get("haversack_args") or []
            self._task = fetch_model.model_folder(m, env.models)

        def segmentStep():
            return env.segment_command(inPath, self._task, outPath, device=device, folds=folds, extra=extra)

        steps.append((f"Segmenting {volume.GetName()} with {e['title']}", segmentStep, True,
                      lambda: self._loadResult(outPath, e, volume)))
        self._steps = steps
        self._onAllDone = self._finishRun
        self._startJob()

    def _onBenchmarkClicked(self):
        """CTChest + ts.v2:total_fast twice, timed, with this machine described; the report goes to
        the log, the clipboard and a file under the home directory."""
        env = self.logic.env
        self._logView.clear()
        self._status(f"Benchmark: loading the {benchmark.SAMPLE} sample…")
        try:
            import SampleData
            volume = slicer.mrmlScene.GetFirstNodeByName(benchmark.SAMPLE) or SampleData.downloadSample(benchmark.SAMPLE)
            inPath = self._prepareInput(volume)
        except Exception as exc:
            self._status(f"Benchmark: could not prepare the sample: {exc}")
            return
        self._bench = {"system": None, "device": None, "runs": [], "requested": self._deviceCombo.currentText}

        def systemRead():
            self._bench["system"] = environment.parse_json_line(self._runner.stdoutLines)
            self._bench["device"] = benchmark.device_for(self._bench["system"], self._bench["requested"])
            s = self._bench["system"]
            self._log(f"  {s.get('os')} · {s.get('cpu')} · {s.get('gpu') or 'no GPU'} · device {self._bench['device']}")

        def runStep(k):
            return lambda: env.segment_command(inPath, benchmark.TASK, self._workDir / f"bench-{k}.seg.nrrd",
                                               device=self._bench["device"])

        def runDone(k):
            def done():
                ev = self._lastDone or {}
                run = {"run": k + 1, "wall_s": round(time.monotonic() - self._stepStarted, 3),
                       "timings": {key: round(v, 3) for key, v in (ev.get("timings") or {}).items()},
                       "structures_present": len(ev.get("present") or [])}
                self._bench["runs"].append(run)
                self._log(f"  run {k + 1}: haversack total {run['timings'].get('total', 0):.2f} s, "
                          f"wall {run['wall_s']:.2f} s, {run['structures_present']} structures")
            return done

        self._steps = [("Benchmark: reading this machine", [str(env.python), "-c", benchmark.SYSTEM_INFO_CODE],
                        True, systemRead)]
        for k in range(benchmark.RUNS):
            what = "first run (includes the weights' download on first use)" if k == 0 else "warm run"
            self._steps.append((f"Benchmark: {benchmark.TASK} on {benchmark.SAMPLE}, {what}", runStep(k), True,
                                runDone(k)))
        self._onAllDone = self._finishBenchmark
        self._startJob()

    def _finishBenchmark(self):
        b, self._bench = self._bench, None
        report = benchmark.build_report(
            system=b["system"], device=b["device"], runs=b["runs"],
            slicer={"version": slicer.app.applicationVersion, "revision": slicer.app.revision,
                    "python": sys.version.split()[0]},
            module={"haversack_source": self.logic.haversackSource(),
                    "output_mode": self._runner.output_mode, "device_requested": b["requested"]},
            when=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        md = benchmark.to_markdown(report)
        out = self.logic.env.home / "benchmarks" / time.strftime("benchmark-%Y%m%d-%H%M%S.md")
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(md, encoding="utf-8")
        except OSError as exc:
            self._log(f"could not save the report: {exc}")
        qt.QApplication.clipboard().setText(md)
        self._log("")
        for line in md.splitlines():
            self._log(line)
        self._status(f"Benchmark done: {benchmark.summary_line(report)}. The report is on the clipboard "
                     f"(paste it into the GitHub issue) and in {out}.")
        if self._workDir is not None:
            shutil.rmtree(self._workDir, ignore_errors=True)
            self._workDir = None
        self._refreshEnvironmentState()

    def _askLicense(self, m) -> bool:
        lic = m["license"]
        links = "".join(f'<li><a href="{l["url"]}">{l["title"]}</a></li>' for l in lic.get("links", []))
        box = qt.QMessageBox(slicer.util.mainWindow())
        box.setWindowTitle(f"License: {m['display_name']}")
        box.setTextFormat(qt.Qt.RichText)
        box.setText(f"<b>{lic['summary']}</b>")
        box.setInformativeText(
            "<p>" + lic["terms"].replace("\n\n", "</p><p>") + "</p>"
            + (f"<ul>{links}</ul>" if links else "")
            + (f"<p><i>Cite:</i> {lic['citation']}</p>" if lic.get("citation") else "")
            + f"<p>Download: {sum(f['size'] for f in m['files']) / 1e6:.0f} MB from {m['source']['url']}</p>")
        accept = box.addButton("I accept", qt.QMessageBox.AcceptRole)
        box.addButton(qt.QMessageBox.Cancel)
        box.setDefaultButton(qt.QMessageBox.Cancel)
        box.exec_()
        return box.clickedButton() == accept

    def _onCancelClicked(self):
        self._steps = []
        self._bench = None
        if self._runner.isRunning():
            self._runner.cancel()                        # _stopRun tells the batch
        elif self._batchRun is not None and self._batchRun.active:
            self._batchRun.stopped("cancelled")          # between steps
        if self._remover is not None:
            self._finishRemoving()                       # done() reports what is left
        self._refreshRunButton()

    def runSteps(self, steps, onAllDone):
        """Run ``steps`` (``(label, command, clean_env, on_ok[, on_fail[, echo]])``) on the queue,
        then ``onAllDone()`` - the batch's way in, sharing Segment's runner and Cancel."""
        self._steps = list(steps)
        self._onAllDone = onAllDone
        self._progressBox.collapsed = False
        self._startJob()

    # ----- batch -----

    def _batchOutput(self) -> str:
        return str(self._outputPath.currentPath or "").strip() if hasattr(self, "_outputPath") else ""

    def _batchTasks(self) -> list:
        return [self._batchModels.item(i).data(qt.Qt.UserRole) for i in range(self._batchModels.count)
                if self._batchModels.item(i).checkState() == qt.Qt.Checked]

    def _onTabChanged(self, index):
        if self._tabs.tabText(index) == "Review":
            self._review.refreshPatients()

    def _onImportClicked(self):
        folder = str(self._importPath.currentPath or "").strip()
        if not folder or not Path(folder).is_dir():
            self._batchStatus.text = "Choose the folder of DICOM files to import."
            return
        if not slicer.dicomDatabase or not slicer.dicomDatabase.isOpen:
            self._batchStatus.text = "Slicer's DICOM database is not open: open the DICOM module once to create it."
            return
        self.logic.setSetting("BatchImportFolder", folder)
        self._batchStatus.text = f"Indexing {folder} into the DICOM database…"

        def done(text):
            self._folderImport = None
            self._batchStatus.text = text.capitalize() + ". Scan to see what will run."
            self._log(text)
            self._refreshRunButton()
            self._onScanClicked()
        try:
            self._folderImport = batchrun.FolderImport(folder, done)
        except Exception as exc:
            logging.exception("import")
            self._folderImport = None
            self._batchStatus.text = f"Import failed: {exc}"
        self._refreshRunButton()

    def _onScanClicked(self):
        if not slicer.dicomDatabase or not slicer.dicomDatabase.isOpen:
            self._batchStatus.text = "Slicer's DICOM database is not open: open the DICOM module once to create it."
            return
        out = self._batchOutput()
        records = batchrun.scan_database(self._profile["series_rule"])
        tasks = self._batchTasks()
        self._seriesTable.setSortingEnabled(False)
        self._seriesTable.setRowCount(len(records))
        counts = {}
        for r, rec in enumerate(records):
            status = "skipped"
            if rec["eligible"]:
                sdir = batch.series_dir(out, rec) if out else None
                status = batch.series_status(batch.load_state(sdir) if sdir else None, sdir, tasks) if sdir else "pending"
            counts[status] = counts.get(status, 0) + 1
            why = ", ".join(rec["reasons"] if not rec["eligible"] else rec["notes"])
            for c, v in enumerate([rec.get("patient_id"), rec.get("study_date"), rec.get("accession"),
                                   rec.get("series_number"), rec.get("series_description"), rec.get("slice_thickness"),
                                   str(rec.get("n_instances")), status, why]):
                self._seriesTable.setItem(r, c, qt.QTableWidgetItem(str(v or "")))
        self._seriesTable.setSortingEnabled(True)
        self._seriesTable.resizeColumnsToContents()
        patients = len({rec.get("patient_id") for rec in records})
        self._batchStatus.text = (f"{len(records)} series of {patients} patients: "
                                  + ", ".join(f"{n} {s}" for s, n in sorted(counts.items()))
                                  + ("" if out else ". Choose an output folder to see what is done."))

    def _onBatchClicked(self):
        out = self._batchOutput()
        if not out:
            self._batchStatus.text = "Choose an output folder first."
            return
        if not slicer.dicomDatabase or not slicer.dicomDatabase.isOpen:
            self._batchStatus.text = "Slicer's DICOM database is not open: open the DICOM module once to create it."
            return
        tasks = self._batchTasks()
        if not tasks:
            self._batchStatus.text = "Tick at least one model."
            return
        self._logView.clear()
        self._batchRun = batchrun.BatchRun(
            self, out, self._profile, tasks, device=self._deviceCombo.currentText,
            retry_failed=self._retryCheck.checked, workers=self._workersSpin.value,
            clinical=str(self._clinicalPath.currentPath or "") or None, on_update=self._onBatchUpdate)
        try:
            self._batchRun.start()
        except Exception as exc:
            logging.exception("batch")
            self._batchRun.active = False
            self._batchStatus.text = f"The batch could not start: {exc}"
        self._refreshRunButton()

    def _onBatchUpdate(self, text, changed=False):
        self._batchStatus.text = text
        if changed and not (self._batchRun and self._batchRun.active):
            self._refreshRunButton()

    def _onRebuildClicked(self):
        out = self._batchOutput()
        if not out:
            self._resultsInfo.text = "Set the output folder on the Batch tab first."
            return
        counts = batch.rebuild_summaries(out, self._profile, str(self._clinicalPath.currentPath or "") or None)
        self._resultsInfo.text = (f"{counts['series']} series of {counts['subjects']} subjects, {counts['nodes']} nodes, "
                                  f"{counts['tracks']} node tracks; {counts['clinical_matched']} series matched the "
                                  "clinical sheet." + "".join(f"\n{p}" for p in counts["problems"]))

    def _onDashboardClicked(self):
        out = self._batchOutput()
        if not out or not (Path(out) / "summary_series.csv").is_file():
            self._resultsInfo.text = "No summaries yet: run the batch (or Rebuild summaries) first."
            return
        if self._dashboardWindow is None:
            win = qt.QWidget()
            win.setWindowTitle("LNQ-CLL batch")
            win.setWindowFlags(qt.Qt.Window)
            lay = qt.QVBoxLayout(win)
            lay.setContentsMargins(0, 0, 0, 0)
            self._webWidget = slicer.qSlicerWebWidget()
            # a freshly loaded page learns where Review's animation is
            self._webWidget.connect("loadFinished(bool)", lambda ok: self._review.pushFrame() if ok else None)
            lay.addWidget(self._webWidget)
            win.resize(1400, 950)
            self._dashboardWindow = win
        # a file, not setHtml: QtWebEngine refuses inline pages over 2 MB, which a cohort's data
        # plus the inlined library soon is. It lives in the (local) output folder with the data.
        page = Path(out) / "dashboard.html"
        batch.atomic_write_text(page, dashboard.build_html(out, self._profile))
        self._webWidget.setUrl(qt.QUrl.fromLocalFile(str(page)).toString())
        self._dashboardWindow.show()
        self._dashboardWindow.raise_()

    def loadBatchSeries(self, series_folder):
        """One series of the batch, as it was measured: the CT, the nodes in their category colours,
        liver and spleen; the views on its largest node. (The dashboard calls this.)"""
        sdir = Path(self._batchOutput()) / series_folder
        self._review.dropReview()                     # its nodes go with the scene's
        review.clear_scene()
        volume = slicer.util.loadVolume(str(sdir / "ct.nrrd"))
        volume.SetAttribute(review.TAG, "1")
        volume.GetDisplayNode().SetAutoWindowLevel(False)
        volume.GetDisplayNode().SetWindowLevel(400, 40)
        largest = None
        for p in sorted(sdir.glob("nodes-*.seg.nrrd")):
            seg = slicer.util.loadSegmentation(str(p))
            seg.SetAttribute(review.TAG, "1")
            seg.CreateClosedSurfaceRepresentation()
            s = seg.GetSegmentation()
            if s.GetNumberOfSegments():
                center = seg.GetSegmentCenterRAS(s.GetNthSegmentID(0))
                ml = next((n["ml"] for n in (batch.read_json(sdir / "analysis.json") or {}).get("nodes") or []
                           if n["node_id"] == s.GetNthSegmentID(0)), 0)
                if largest is None or ml > largest[0]:
                    largest = (ml, center)
        state = batch.load_state(sdir) or {}
        anatomy = next((t for t in self._profile.get("anatomy_models") or [] if batch.model_done(state, sdir, t)), None)
        if anatomy:
            seg = slicer.util.loadSegmentation(str(sdir / batch.task_file(anatomy)))
            seg.SetAttribute(review.TAG, "1")
            d, s = seg.GetDisplayNode(), seg.GetSegmentation()
            for i in range(s.GetNumberOfSegments()):
                d.SetSegmentVisibility(s.GetNthSegmentID(i), s.GetNthSegment(i).GetName().lower() in self._profile["organs"])
            d.SetOpacity2DFill(0.1)
        slicer.app.layoutManager().setLayout(review.FOUR_UP)
        slicer.util.setSliceViewerLayers(background=volume, fit=True)
        if largest is not None:
            slicer.modules.markups.logic().JumpSlicesToLocation(*largest[1], True)
        self._status(f"Loaded {series_folder}.")

    # ----- Review's animation, on the dashboard -----

    def _onReviewFrame(self, state):
        """Move the dashboard's frame cursor to where the animation is."""
        if self._dashboardWindow is None or not self._dashboardWindow.visible:
            return
        self._webWidget.evalJS("window.frameCursor && window.frameCursor(%s);" % json.dumps(state))

    def scrubReview(self, day, phase="move", patient_id=None):
        """The dashboard's frame cursor: pause the animation and show the course at ``day``."""
        self._review.scrub(float(day), phase, patient_id)

    def setReviewPlaying(self, playing):
        self._review.setPlaying(bool(playing))

    def setReviewSpeed(self, days_per_s):
        self._review.setSpeed(float(days_per_s))

    def openReview(self, patient_id, track_id=None, k=None, region=None):
        """The Review tab on one region of a patient (chest or abdomen), and on one of its node
        tracks. (The dashboard calls this.)"""
        self._tabs.setCurrentIndex(next(i for i in range(self._tabs.count) if self._tabs.tabText(i) == "Review"))
        panel = self._review
        panel.refreshPatients()
        i = panel.find(patient_id, region, track_id)
        if i < 0:
            self._status(f"No tracks for {patient_id} yet.")
            return
        panel.patientCombo.setCurrentIndex(i)
        if panel.review is None or (panel.review.patient_id, panel.review.region) != panel.entry():
            panel.onLoad()
        if track_id:
            panel.select(track_id)

    # ----- the step queue -----

    def _startJob(self):
        self._stepCount = (0, len(self._steps))
        self._runNext()

    def _runNext(self):
        if not self._steps:
            done, self._onAllDone = getattr(self, "_onAllDone", None), None
            self._uv = None
            self._refreshRunButton()
            if done:
                done()
            return
        label, command, clean = self._steps[0][:3]
        self._echo = len(self._steps[0]) < 6 or self._steps[0][5]   # False: output only in the step log
        if callable(command):
            command = command()
        n, total = self._stepCount
        self._stepCount = (n + 1, total)
        self._stepLabel = self._stepText = label
        self._stepStarted = time.monotonic()
        self._lastDone = None
        self._uv = stepprogress.UvProgress() if Path(str(command[0])).name.lower().startswith("uv") else None
        self._log(label + "…")
        self._setFraction(None)
        self._runner.start(command, clean_environment=clean, extra_env=self.logic.env.uv_env())
        self._refreshRunButton()
        self._render()

    def _onStepFinished(self, code, status):
        if not self._steps:                                  # cancelled: the queue was cleared
            self._stopRun(f"Cancelled ({status}).")
            return
        step = self._steps.pop(0)
        label, onOk = step[0], step[3]
        onFail = step[4] if len(step) > 4 else None      # a check whose failure is only reported
        if status != "ok" and onFail is not None and status != "cancelled":
            onFail()
            self._runNext()
            return
        if status != "ok":
            self._stopRun(f"{label} {status} (exit {code}){self._lastError()}; the log below has the rest.")
            return
        try:
            if onOk:
                onOk()
        except Exception as exc:
            logging.exception(label)
            self._stopRun(f"{label}: {exc}")
            return
        self._runNext()

    def _stopRun(self, message):
        """End the queue early. A failed run's files stay, for a look at what it was given."""
        self._steps = []
        self._onAllDone = None
        self._bench = None
        self._uv = None
        self._setFraction(0)
        self._endSetupJob()
        self._status(message)
        if self._runner.logFile:
            self._log(f"step log: {self._runner.logFile}")
        if self._workDir is not None:
            self._log(f"run files kept in {self._workDir}")
            self._workDir = None
        if self._batchRun is not None and self._batchRun.active:
            self._batchRun.stopped(message)
        self._refreshRunButton()
        self._refreshEnvironmentState()

    # ----- results -----

    def _loadResult(self, outPath, entry, volume):
        seg = self.logic.loadResult(outPath, entry, volume)
        present = len((self._lastDone or {}).get("present") or [])
        took = ((self._lastDone or {}).get("timings") or {}).get("total")
        self._setFraction(1.0)
        self._status(f"Loaded {seg.GetName()}: {present} structures"
                     + (f" in {took:.0f} s" if took else "") + ".")

    def _finishRun(self):
        if self._workDir is not None and not self.logic.setting("KeepRunFiles", ""):
            shutil.rmtree(self._workDir, ignore_errors=True)
        self._workDir = None
        self._refreshEnvironmentState()              # weights may now be installed

    def _status(self, text):
        self._statusLabel.text = text
        self._log(text)

    def _log(self, line):
        self._recent = (self._recent + [str(line)])[-40:]
        self._logView.appendPlainText(line)

    def _lastError(self) -> str:
        """The failed command's most telling line, for the status: uv's and haversack's errors."""
        for line in reversed(self._recent):
            low = line.lower()
            if low.startswith(("error", "haversack error", "×", "  ×")) or "error:" in low or "no solution" in low:
                return ": " + line.strip()[:300]
        return ""

    def enter(self):
        # Review's Local align takes plain left-drags on the views showing the review, so only
        # while this module is the one in front.
        if getattr(self, "_review", None) is not None:
            self._review.align.setActive(True)

    def exit(self):
        if getattr(self, "_review", None) is not None:
            self._review.align.setActive(False)

    def cleanup(self):
        if getattr(self, "_heartbeat", None) is not None:
            self._heartbeat.stop()
        if self._batchRun is not None and self._batchRun.active:
            self._batchRun.stopped("the module was closed")
        if self._runner is not None and self._runner.isRunning():
            self._steps = []
            self._runner.cancel()
        self._remover = None
        if getattr(self, "_review", None) is not None:
            self._review.cleanup()


def ctk_collapsible(title, collapsed=False):
    import ctk
    box = ctk.ctkCollapsibleButton()
    box.text = title
    box.collapsed = collapsed
    return box


# =============================================================================
# Test
# =============================================================================

class HaversackSegmentTest(ScriptedLoadableModuleTest):
    """Runs without the haversack environment: the catalog of extra models, the license gate, and
    the runner's event parsing against a stand-in command."""

    def setUp(self):
        slicer.mrmlScene.Clear()

    def runTest(self):
        self.setUp()
        self.test_extra_models_are_listed()
        self.test_fetch_refuses_without_the_license()
        self.test_runner_parses_events()
        self.test_segment_statistics_of_nodes()
        self.test_timeline_layout()
        self.test_local_align()

    def test_segment_statistics_of_nodes(self):
        """The batch's Segment Statistics: every label-map measurement and the intensity ones,
        per segment, on a synthetic CT with two "nodes"."""
        import numpy as np
        volume = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLScalarVolumeNode", "ct")
        arr = np.full((20, 30, 30), -100, dtype=np.int16)
        arr[5:10, 5:10, 5:10] = 40
        volume.SetSpacing(2, 2, 2)
        slicer.util.updateVolumeFromArray(volume, arr)
        seg = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", "nodes")
        seg.CreateDefaultDisplayNodes()
        seg.SetReferenceImageGeometryParameterFromVolumeNode(volume)
        labels = np.zeros(arr.shape, dtype=np.uint8)
        labels[5:10, 5:10, 5:10] = 1                       # 125 voxels of 8 mm3 = 1 mL
        labels[12:14, 20:22, 20:22] = 2
        for value, sid in ((1, "mediastinal-01"), (2, "mediastinal-02")):
            seg.GetSegmentation().AddEmptySegment(sid, sid)
            slicer.util.updateSegmentBinaryLabelmapFromArray((labels == value).astype(np.uint8), seg, sid, volume)
        stats = batchrun.segment_statistics(seg, volume, ["mediastinal-01", "mediastinal-02"])
        self.assertAlmostEqual(stats["mediastinal-01"]["volume_cm3"], 1.0, places=3)
        self.assertAlmostEqual(stats["mediastinal-01"]["hu_mean"], 40.0, places=3)
        for key in ("centroid_ras", "obb_origin_ras", "obb_diameter_mm", "obb_direction_ras_x", "feret_diameter_mm",
                    "elongation", "flatness", "roundness", "surface_area_mm2", "principal_moments"):
            self.assertIn(key, stats["mediastinal-01"])
        without = batchrun.segment_statistics(seg, volume, ["mediastinal-01"], feret=False)["mediastinal-01"]
        self.assertNotIn("feret_diameter_mm", without)
        self.assertIn("obb_diameter_mm", without)
        row = batch.flatten_stats(stats["mediastinal-02"])
        self.assertIn("centroid_ras_s", row)
        self.assertIn("obb_diameter_mm_2", row)

    def test_timeline_layout(self):
        """One row per time point, four views each, all hot-linked: scrolling one row's axial view
        moves the other rows' axial views with it."""
        if slicer.app.layoutManager() is None:
            return
        ks = (0, 1, 3)
        review.set_layout(review.LAYOUT_ID, review.timeline_layout_xml([(k, f"T{k}") for k in ks]))
        lm = slicer.app.layoutManager()
        names = [f"T{k}{short}" for k in ks for short, _o in review.ORIENTATIONS]
        review.hot_link(names, [review.three_d_widget(f"T{k}3D") for k in ks], group=review.TIMELINE_GROUP)
        for k in ks:
            for short, orientation in review.ORIENTATIONS:
                w = lm.sliceWidget(f"T{k}{short}")
                self.assertIsNotNone(w, f"T{k}{short}")
                self.assertEqual(w.mrmlSliceNode().GetViewGroup(), review.TIMELINE_GROUP)
                self.assertEqual(w.mrmlSliceNode().GetOrientation(), orientation)
                self.assertTrue(w.mrmlSliceCompositeNode().GetLinkedControl())
                self.assertTrue(w.mrmlSliceCompositeNode().GetHotLinkedControl())
            w3 = review.three_d_widget(f"T{k}3D")
            self.assertIsNotNone(w3)
            self.assertTrue(w3.mrmlViewNode().GetLinkedControl())
        logic = lm.sliceWidget("T0Ax").sliceLogic()
        offset = logic.GetSliceOffset() + 7.5
        logic.StartSliceOffsetInteraction()
        logic.SetSliceOffset(offset)
        logic.EndSliceOffsetInteraction()
        for k in ks[1:]:
            self.assertAlmostEqual(lm.sliceWidget(f"T{k}Ax").sliceLogic().GetSliceOffset(), offset, places=3)
        lm.setLayout(review.FOUR_UP)

    def test_local_align(self):
        """Review's Local align: a press on a view showing a time point aligns every row on the
        structure under the point and never reaches Slicer's own left-drag; the other views show
        a faint cross until the release; Shift-drags and views not showing the review are
        Slicer's."""
        if slicer.app.layoutManager() is None:
            return
        import numpy as np
        import vtk
        lm = slicer.app.layoutManager()
        review.set_layout(review.FOUR_UP)
        volume = slicer.util.addVolumeFromArray(np.zeros((40, 40, 40), np.int16), name="local align test")
        fits = {"left": [[1, 0, 0, 5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
                "right": [[1, 0, 0, 0], [0, 1, 0, 9], [0, 0, 1, 0], [0, 0, 0, 1]]}

        class Row:
            def __init__(self):
                self.volume = volume
                self.transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode")

            def set_matrix(self, m):
                self.transform.SetMatrixTransformToParent(review.matrix4(m))

            def shift(self):
                m = vtk.vtkMatrix4x4()
                self.transform.GetMatrixTransformToParent(m)
                return [m.GetElement(0, 3), m.GetElement(1, 3)]

        class Stub:
            def __init__(self):
                self.rows = {0: Row(), 1: Row()}
                self.shown = []
                self.split = 0.0                         # R of the boundary between the two
                self.fail = False

            def local_fit(self, k, at):
                if self.fail:
                    raise RuntimeError("a fit that fails")
                name = "left" if at[0] < self.split else "right"
                return ("baseline", np.eye(4).tolist(), None) if k == 0 else (name, fits[name], 1.0)

            def show_alignment(self, used):
                self.shown.append(used)

        stub = Stub()
        tool = review.LocalAlign(lambda: stub)
        red = lm.sliceWidget("Red")
        inter = red.sliceView().interactorStyle().GetInteractor()
        reached = []
        probe = inter.AddObserver("LeftButtonPressEvent", lambda c, e: reached.append(e), 0.5)
        try:
            tool.setActive(True)
            red.mrmlSliceCompositeNode().SetBackgroundVolumeID(volume.GetID())
            red.sliceLogic().FitSliceToAll()
            slicer.app.processEvents()
            sn = red.mrmlSliceNode()
            dims = sn.GetDimensions()
            xyToRas = lambda x, y: sn.GetXYToRAS().MultiplyPoint((x, y, 0, 1))[:3]  # noqa: E731
            x0, y0 = dims[0] // 2, dims[1] // 2
            stub.split = xyToRas(x0, y0)[0]
            xl = next(x for x in (x0 - 40, x0 + 40) if xyToRas(x, y0)[0] < stub.split)
            xr = x0 - 40 if xl == x0 + 40 else x0 + 40

            def event(name, x, y, shift=0):
                inter.SetEventInformation(x, y, 0, shift, "\0", 0)
                inter.InvokeEvent(getattr(vtk.vtkCommand, name))
                for _ in range(20):
                    slicer.app.processEvents()

            def renders_3d():
                """Whether the 4-up's 3D view still renders when asked (a pause left behind by a
                drag wedges it: no rendering, no rotating)."""
                view = review.CrossFade.three_d().threeDView()
                done = []
                tag = view.renderWindow().AddObserver("EndEvent", lambda c, e: done.append(1))
                view.scheduleRender()
                for _ in range(40):
                    slicer.app.processEvents()
                    time.sleep(0.005)
                view.renderWindow().RemoveObserver(tag)
                return bool(done)

            event("LeftButtonPressEvent", xl, y0)
            self.assertEqual(reached, [], "the press went on to Slicer's own handling")
            self.assertEqual(stub.rows[1].shift(), [5, 0])
            self.assertEqual(stub.rows[0].shift(), [0, 0])
            shown = tool.crossVisible()
            self.assertFalse(shown.get("Red", False))
            self.assertTrue(shown.get("Yellow") and shown.get("Green"))
            event("MouseMoveEvent", xr, y0)
            self.assertEqual(stub.rows[1].shift(), [0, 9])
            event("LeftButtonReleaseEvent", xr, y0)
            self.assertFalse(any(tool.crossVisible().values()))
            self.assertEqual(len(stub.shown), 1)
            self.assertEqual(stub.shown[0][1][0], "right")
            self.assertEqual(tool._paused, [])
            self.assertTrue(renders_3d(), "a 3D view was left paused by the drag")
            stub.fail = True                                    # a press whose alignment fails
            event("LeftButtonPressEvent", xl, y0)
            event("LeftButtonReleaseEvent", xl, y0)
            stub.fail = False
            self.assertIsNone(tool._down)
            self.assertTrue(renders_3d(), "a failed press left a 3D view paused")
            reached.clear()
            event("LeftButtonPressEvent", xl, y0, shift=1)      # Shift: Slicer's
            event("LeftButtonReleaseEvent", xl, y0, shift=1)
            self.assertEqual(len(reached), 1)
            self.assertEqual(stub.rows[1].shift(), [0, 9])
            red.mrmlSliceCompositeNode().SetBackgroundVolumeID(None)   # not the review: Slicer's
            event("LeftButtonPressEvent", xl, y0)
            event("LeftButtonReleaseEvent", xl, y0)
            self.assertEqual(len(reached), 2)
        finally:
            inter.RemoveObserver(probe)
            tool.setActive(False)

    def test_extra_models_are_listed(self):
        manifest = fetch_model.load_manifest()
        entries = catalog.extra_entries(manifest, Path(slicer.app.temporaryPath) / "hs-models")
        self.assertIn("extra:pants-regions", [e["key"] for e in entries])
        self.assertFalse(entries[0]["installed"])

    def test_fetch_refuses_without_the_license(self):
        m = fetch_model.get_model("pants-regions")
        dest = Path(slicer.app.temporaryPath) / "hs-models"
        with self.assertRaises(fetch_model.FetchError):
            fetch_model.fetch(m, dest, accept_license=None)
        self.assertFalse(fetch_model.model_folder(m, dest).exists())

    def test_runner_parses_events(self):
        """Both output modes deliver the events, the plain lines and stdout, and say how."""
        lines = ['haversack> {"event": "progress", "fraction": 0.5}', 'fetch> {"event": "done"}',
                 "plain line"]
        for mode in ("pipe", "file"):
            # parented, and deleted below: a parentless QProcess outliving the application
            # crashed Slicer on exit
            runner = CommandRunner(slicer.app, output_mode=mode)
            events, finished = [], []
            runner.progressEvent.connect(lambda t: events.append(json.loads(t)))
            runner.finished.connect(lambda c, s: finished.append((c, s)))
            # a shell, not PythonSlicer, as the stand-in: the test must not depend on the launcher
            if sys.platform == "win32":
                script = "echo /some/folder& " + "& ".join(f"echo {l} 1>&2" for l in lines)
                runner.start(["cmd", "/c", script], clean_environment=True)
            else:
                script = "echo /some/folder; " + "; ".join(f"echo '{l}' >&2" for l in lines)
                runner.start(["/bin/sh", "-c", script], clean_environment=True)
            deadline = time.time() + 30
            while not finished and time.time() < deadline:
                slicer.app.processEvents()
                time.sleep(0.02)
            self.assertEqual(finished, [(0, "ok")], mode)
            self.assertEqual([(e["source"], e["event"]) for e in events],
                             [("haversack", "progress"), ("fetch", "done")], mode)
            self.assertEqual(runner.stdoutLines, ["/some/folder"], mode)
            self.assertEqual(sum(v for k, v in runner.delivery.items() if k != "mode"), 4, mode)
            self.assertTrue(Path(runner.logFile).is_file(), mode)
            runner.deleteLater()
