# SlicerHaversack

A 3D Slicer extension with one module, **Haversack Segment**, that runs
[haversack](https://github.com/mhalle/haversack)'s segmentation models on a volume in the scene:

- **haversack's catalog**: TotalSegmentator (v2, v3), MOOSE, MRSegmentator, DentalSegmentator,
  TotalVibeSegmentator, CADS, FastSurfer, SynthStrip. Weights download on first use.
- **LNQ lymph-node models**: haversack's `lnq:*` tasks (haversack 0.16.0), listed in a group of
  their own. haversack downloads them from the
  [lnq-segmenter](https://github.com/pieper/lnq-segmenter) releases and runs each model's full
  fold ensemble.
- **Extra models that need a license accepted**, listed in
  `HaversackSegment/Resources/extra_models.json`. They are kept out of haversack's catalog on
  purpose. The first one is the PanTS nnU-Net (pancreatic lesion, pancreas head/body/tail/duct
  and 24 other structures). Its weights are MIT but its training data is CC BY-NC-ND 4.0.

## How it runs

Inference doesn't run in Slicer's Python. haversack needs Python 3.12–3.14 and installs only
with uv, so the module keeps its own environment at `~/.slicer-haversack/env`. **Install**
pip-installs `uv` into Slicer, creates the environment with uv's Python 3.12 (the arm64 build on
an Apple Silicon Mac, even when Slicer itself runs under Rosetta), and installs haversack into it.
`--torch-backend auto` picks the right torch build for a CUDA card. uv keeps its downloads and the
managed Python under the module's home (`uv-cache/`, `python/`), not in its shared cache, so
**Uninstall…** can remove exactly what the module downloaded. A run is three steps:

1. The selected volume is saved to `~/.slicer-haversack/work/run-*/input.nrrd`.
2. `haversack segment input.nrrd --task <task> -o labels.seg.nrrd --json-progress` runs as a
   `QProcess`. Progress lines (`haversack> {...}`) feed the progress bar, and **Cancel** kills
   the process.
3. `labels.seg.nrrd` is loaded as a segmentation on the volume's geometry.

For an extra model, `fetch_model.py` downloads the weights first.

Slicer stays usable throughout. Every install, download and segmentation step is a background
process, and so are the model listing, the version check and Diagnose's checks. Uninstall deletes
a few hundred files at a time between Slicer's own events. (No Python threads: Slicer's main thread
holds the GIL while it idles, so a background thread barely runs.) Install, Uninstall and Diagnose
show their progress under *Setup* as well as under *Progress*.
- **The status line** shows the step, its elapsed time, and a note when the step has printed
  nothing for a while.
- **The progress bar** follows what the step reports: uv's downloads (bytes finished of bytes
  announced), haversack's per-patch progress, or a weights download's bytes. Until a step reports
  a fraction, it shows as busy.
- **Each step's output** goes to its own log under `~/.slicer-haversack/logs/`.
- **How output reaches the panel:** each step ends with a line saying how its output arrived
  (readyRead signals, the fallback check, files). Lines normally arrive through QProcess's
  readyRead signals. If those go quiet for a second while the step runs, the module asks
  QProcess to check the pipes. *Advanced → Output: file* sends output to files instead, read
  four times a second.

A license is accepted once per model and revision, in a dialog that shows its terms, links and
citation. `fetch_model.py` downloads nothing unless the exact license id is passed. It records
the acceptance in `LICENSE_ACCEPTANCE.json` in the model folder before the first byte
arrives, and checks every file's size and sha256 against the manifest.

Supported machines are haversack's: Apple Silicon (MPS), a CUDA card, or the CPU on Linux and
Windows. Intel Macs can't run it, because current torch publishes no wheels for them.

## Try it on an Apple Silicon Mac

1. **Get Slicer and the module.**
   - You need macOS 14 (Sonoma) or later: the oldest the current torch publishes Apple
     Silicon wheels for.
   - Install a current [3D Slicer](https://download.slicer.org) (5.10 or later) for macOS
     arm64.
   - `git clone https://github.com/pieper/SlicerHaversack`.
2. **Point Slicer at the module.** In Slicer, open *Edit → Application Settings → Modules*,
   add `<clone>/HaversackSegment` under *Additional module paths*, and restart Slicer.
3. **Install.** Open *Segmentation → Haversack Segment*, expand *Setup*, and click
   **Install**. It builds `~/.slicer-haversack/env` with Python 3.12, torch and haversack
   (about 2 GB). It takes a few minutes the first time, and progress shows in the log at the
   bottom of the panel.
4. **Segment.**
   - Load a CT. *Download Sample Data → CTA abdomen (Panoramix)* is a good first case.
   - Pick a model, such as `ts.v2:total_fast`, an LNQ model, or PanTS (which asks you to accept
     its license first).
   - Set *Device* to `mps` (or leave it on `auto`) and click **Segment**.
5. **Troubleshooting.**
   - **Start over.** **Uninstall…** removes the environment only (a reinstall is quick), or the
     environment and its downloads (a reinstall downloads everything again). Model weights are
     kept either way.
   - **Progress appears only when a step ends.** Look at the delivery line in the log. If it
     says the lines came "at exit", switch *Advanced → Output* to `file`.
   - **Install or Segment doesn't work.** Click **Diagnose** under *Setup*. It writes the setup
     into the log: Slicer's Python and its architecture, uv, the environment's Python, torch and
     whether it sees the GPU. A line under **Segment** says why it is disabled.
   - **Install fails with "Application is NOT executable … python-real".** macOS has
     quarantined the Slicer bundle, so Slicer's own Python launcher refuses to start, and
     `pip_install` goes through that launcher. Clear the flag and retry:
     `xattr -dr com.apple.quarantine /Applications/Slicer.app` (use your Slicer's path).
   - **Slicer hangs at startup on a "reopen windows?" alert after a crash.** Launch it once
     with `-ApplePersistenceIgnoreState YES`.

Until [mhalle/haversack#5](https://github.com/mhalle/haversack/pull/5) (`--folds`,
`--json-progress`) and [#6](https://github.com/mhalle/haversack/pull/6) (region-based models such
as PanTS) are merged, Install takes haversack from `pieper/haversack@slicerhaversack`: haversack
0.16.0 with both. Set *Advanced → haversack* to use another source.

## Benchmark

**Benchmark** (next to Segment) measures this machine:
- It segments Slicer's CTChest sample with `ts.v2:total_fast` twice. The first run includes the
  weights' download on first use; the second is the warm number to compare.
- It records the OS, CPU, RAM, GPU and its memory, driver/CUDA, and the versions of torch,
  haversack and Slicer.
- The report is a short Markdown block with one JSON payload. It is copied to the clipboard and
  saved under `~/.slicer-haversack/benchmarks/`. Paste it into the benchmark issue as a comment.

To collect every report in a thread into a table:

```bash
python tools/collate_benchmarks.py --issue pieper/SlicerHaversack#<n>          # Markdown table
python tools/collate_benchmarks.py --issue pieper/SlicerHaversack#<n> --csv    # CSV
```

## Batch: a cohort, measured and tracked node by node

The **Batch**, **Review** and **Results** tabs run a profile of models over every CT series in
Slicer's DICOM database, measure the results, and follow each lymph node through a patient's
time points. The profile, `HaversackSegment/Resources/batch_lnq_cll.json`, is the LNQ-CLL
study's:
- the four LNQ lymph-node models;
- every liver/spleen model in haversack's catalog (`ts.v3:total`, `ts.v2:total`,
  `moose:clin_ct_organs`, `cads:organs`, `totalvibe:ct_bones`, `mrsegmentator:base`), so the
  organ models can be compared.

**The output holds PHI** (patient IDs, dates, accession numbers). Keep its folder local and
outside any repository. Nothing is uploaded: the dashboard inlines its chart library.

**On a Slurm cluster** (MLSC), [`cluster/`](cluster/README.md) runs the segmentation as GPU jobs
and writes the same folders. Then:
1. Bring the folder back to the workstation.
2. Point **Output folder** at it and click **Run batch**. With haversack not installed (e.g. on
   an Intel Mac), the Batch tab segments nothing; it analyzes, measures and tracks what the
   cluster segmented, using Slicer's own Python.

**Getting cases in**
1. Bring the DICOM files down: `rclone copy <remote>:<path> <local folder>`. Use `copy`, never
   `sync`. The database refers to the files where they are, and `sync` deletes.
2. Choose that folder under **Batch → DICOM folder** and click **Import folder**. New files are
   indexed in the background. **Scan** lists every series: which ones run, which are done, and
   why the rest are skipped (localizer, not axial, too few slices, spectral map).
3. Choose an **Output folder**, tick the models, and click **Run batch**. It is safe to stop and
   run again: done work is skipped. When Hua exports more cases, import them and run again.

**What runs**

For every eligible axial CT series (thin and 5 mm alike), in patient and study-date order:
1. **Prepare.** The series is saved as `ct.nrrd` in its own folder:
   `subjects/<PatientID>/<StudyDate>_<Accession>/<SeriesNumber>_<desc>_<hash>/`.
2. **Segment.** Each model runs as `haversack segment` and writes `<task>.seg.nrrd`. A model that
   fails is recorded in `series.json`, and the batch goes on. **Retry failed models** runs it
   again.
3. **Analyze.** `analyze.py` runs in haversack's environment and writes `analysis.json` and
   `nodes-<category>.seg.nrrd`. It works out:
   - **Nodes:** each LNQ category split into nodes (26-connected, at least 0.05 mL), largest first.
   - **Neighbours:** the structure each node sits beside, from TotalSegmentator.
   - **Organ overlap:** how much of each model's liver and spleen is really node, so a
     TotalSegmentator "liver" that is an abdominal node shows up.
   - **Agreement:** liver and spleen Dice between every pair of organ models.
   - **Field of view:** what the scan covers, so an "inguinal" node in a chest CT is flagged.
4. **Measure.** Slicer's Segment Statistics runs with every label-map measurement and the default
   intensity ones. It measures each category, liver and spleen per organ model, and every node.
   The results go to `stats.csv` and `nodes.csv`.
   - **Feret diameter:** per node only. ITK compares every pair of boundary voxels, which takes
     hours for a liver on a 1 mm series.
5. **Track.** When a patient's series change, `track.py` runs, region by region: **chest**
   (mediastinal and axillary nodes) and **abdomen** (abdominopelvic and inguinal). An exam is
   often split into region series, sometimes exported as one study per region on the same day,
   and no one series shows every node.
   - **Time points:** one per exam day and region. The series is the one showing most of the
     region's landmarks (lungs, heart and scapulae; liver, kidneys and pelvis), then the
     thinnest. Each landmark's volume is compared with the most the patient shows in any series.
     A day where no series covers half the region has no time point there. The earliest exam is
     the baseline (T0).
   - **Registration**, rigid, ported from LNQ-PETCT. Each later time point gets a whole-body fit
     from organ centroids, plus a signed-distance-map fit of every TotalSegmentator structure the
     two studies share.
   - **Following nodes:** each node is mapped into T0's frame with the fit of the structure it
     sits beside, then matched time point to time point by centroid and oriented bounding box.
     Nodes can split, merge, resolve or appear.
   - **Outputs:** `tracking/<region>/tracks.json` and `tracks.csv`, the fits cached beside them
     in `reg_T<k>_to_T0.json`. Track IDs start with the region's letter (`C001`, `A001`). The
     landmark volumes are cached in `tracking/landmarks.json`.

A multi-day run keeps the Mac awake (`caffeinate`) while it runs. The summaries are rebuilt after
every series:
- `summary_series.csv`: one row per series, with the clinical sheet's columns joined on accession
  number.
- `summary_long.csv` and `subjects/<id>/<id>.csv`: every measurement row.
- `summary_nodes.csv`, `summary_tracks.csv`, `agreement.csv`.

The `tracking` column names the regions a series is tracked in (`chest`, `abdomen`, or both).

**Review**
- Pick a patient's region (chest or abdomen) and click **Load**. Its nodes are listed largest
  first, each named by category, number and neighbour, with the model, the volumes, the change
  and a status strip per time point (● found, ○ resolved, + new).
- **Timeline** shows one row per time point (axial, sagittal, coronal and 3D), each aligned on
  the structure beside the selected node. Every row is framed on the box around the node's
  positions at one common zoom with a 30 % margin, so growth and shrinkage read as a change of
  size.
  - The rows are hot-linked. Scrolling, panning or zooming one row moves the others while the
    mouse moves. Shift moves every row's crosshair, and rotating one 3D view rotates them all.
- Every time point is ticked, and loaded, by default. Untick some for taller timeline rows.
- **Animate 4-up** plays the patient's course: each scan cross-fades into the next, in 2D and in
  the 3D view, nodes included.
  - The clock runs at one rate for every interval (**speed**, 10 days/s to 2 years/s, default
    3 months/s). A year between scans takes twice as long as six months, so change plays at its
    real pace, only faster.
  - It pauses briefly at each scan, holds on the last, then cuts back to T0. It never fades
    backwards through time.
- **Local align** (on by default) is the LNQ PET/CT viewer's tool, for every time point at once.
  - Press and drag anywhere on a slice view. Every row is aligned on the structure nearest the
    cursor (bone, airway, vessel or organ), with that structure's own rigid fit onto T0.
  - The structure is chosen as in the viewer: by how close its own voxels come, trusted
    structures first (not cut off differently by the two scans' fields of view), and the
    first whose fit converged.
  - While the button is down, an amber cross marks the point in the other views. When the
    mouse rests, and on release, every view's plane moves through the point. The views of the
    other orientations are also centred on it (Slicer's centred jump), so the anatomy under the
    cursor is in view in all of them.
  - On release, each row shows the structure it was aligned on and gives its fit's RMS, and the
    alignment stays. The structure is outlined in the timeline's slice views; in the 4-up it is
    a surface in the 3D view, cross-fading with its time point's nodes.
  - Shift, Ctrl and Alt drags and double clicks are Slicer's as usual; untick **Local align**
    for Slicer's own left-drag (window/level). It is active only while this module is shown.
  - The fits are the ones tracking computed (`reg_T<k>_to_T0.json`, about 40 s per pair), so
    the tool needs no computing of its own.

**Results**
- Point it at the clinical CSV (any accession-number column) and click **Rebuild summaries**.
- **Open dashboard** writes `dashboard.html` into the output folder and shows it: a subject over
  time (nodes, organs, a clinical column), their nodes' tracks, the cohort, and organ-model
  agreement. Each category's line follows the series its region is tracked on. The other
  series are points beside it.
- Clicking a point loads that series. Clicking a node opens it in Review; Slicer asks once to
  allow the page to run Python.
- While Review animates a subject, the dashboard follows it to that subject. An amber frame
  cursor on the subject's charts shows where the animation is, with ticks at the scans it plays
  through.
  - Drag the cursor, or grab any empty part of the plot, to scrub. This pauses the animation
    and shows the course at that day, snapping to a scan when near one.
  - The header's **Review** controls play and pause (or Space) and set the speed.

## Settings (Setup → Advanced)

- **Home**: where the environment (`env/`), its downloads (`uv-cache/`, `python/`), the extra
  models, step logs, benchmark reports and run files live.
- **Output**: `pipe` (default) or `file`, as described under *How it runs*.
- **haversack**: what `uv pip install` installs. This is a requirement (`haversack @
  git+https://github.com/mhalle/haversack@<branch>`) or a local checkout path, which is
  installed editable. The module needs `haversack segment --json-progress` and `--folds`. If
  the installed haversack lacks them, Setup says so.

## Tests

- The Slicer-free parts: `python -m pytest HaversackSegment/Testing/Python`.
  - Covered: the fetcher, the license gate, the environment commands, the catalog, log tailing, uv
    progress, benchmark reports, the collate script, and the batch's series rule, bookkeeping,
    summaries and dashboard.
  - The registration and tracking tests need numpy, scipy and SimpleITK. Run them with
    haversack's environment: `~/.slicer-haversack/env/bin/python -m pytest
    HaversackSegment/Testing/Python`, after `uv pip install --python
    ~/.slicer-haversack/env/bin/python pytest`.
  - The registration tests are SlicerLive's distance-map recovery tests, ported.
- In Slicer, the module's self-test also covers the QProcess runner in both output modes, the
  batch's Segment Statistics, and the timeline layout.

## License

Apache-2.0. Each model's own license and citation apply to its weights and its results.
