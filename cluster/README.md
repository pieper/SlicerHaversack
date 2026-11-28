# cluster/ - the batch on the Martinos MLSC cluster

This is the Haversack Segment **Batch** tab's segmentation without Slicer: Slurm jobs on MLSC's
GPUs. It writes the same per-series folders the module writes. The workstation then does the parts
that need Slicer on the results, in the **Batch** tab:
- Segment Statistics;
- tracking nodes across time points;
- Review and the dashboard.

Without haversack installed, the Batch tab skips segmentation and runs its scripts with Slicer's
own Python.

The data holds PHI. It stays on `/vast/lnq/LNQ-CLL` and moves only through Dropbox.

## Layout

```
/vast/lnq/LNQ-CLL/
  Data/                 the DICOM, rclone'd from Dropbox (any folder structure)
  scripts/
    SlicerHaversack/    this checkout: the jobs are in SlicerHaversack/cluster/
    cluster.conf
    run.sh -> SlicerHaversack/cluster/run.sh
  results/              the batch: subjects/<patient>/<study>/<series>/, manifest/, logs/
  haversack/            haversack's Python environment, the model weights (weights/), caches
```

Nothing goes to the home directory: the jobs run with `HOME` (and every cache variable torch,
triton, nnU-Net, uv and haversack read) pointing into `haversack/`, and setup ends by listing
the weights' size and anything model-related it finds in the real home.

## The runs

```sh
cd /vast/lnq/LNQ-CLL
mkdir -p scripts results
git clone -b lnq-cll-batch https://github.com/pieper/SlicerHaversack.git scripts/SlicerHaversack
cp scripts/SlicerHaversack/cluster/cluster.conf.example scripts/cluster.conf
ln -s SlicerHaversack/cluster/run.sh scripts/run.sh
R=/vast/lnq/LNQ-CLL/scripts/run.sh      # finds scripts/cluster.conf next to itself

$R setup                 # haversack env + every model's weights (basic, ~1 h; can run during the pull)
$R stage                 # Data/ -> one folder per eligible series + manifest/series.tsv (basic)
$R segment --limit 2     # a first look: two series, all models; then
$R status                #   per-model cost now measured, GPU-hours left, ETA
$R segment               # everything still to do (one GPU task per series, on rtx6000 or dgx-a100)
$R status                # again whenever you like
$R push --remote dropbox:LNQ-CLL/results    # results to Dropbox, beside Data/ (logs left out)
```

Dropbox mirrors this layout: `LNQ-CLL/Data` (the DICOM) and `LNQ-CLL/results`. On the
workstation, pull with `rclone copy dropbox:LNQ-CLL/results <top>/results`. Always use `copy`,
never `sync`: the workstation adds its own files there (`stats.json`, `stats.csv`, `nodes.csv`,
`tracking/`, the dashboard). `sync` aimed at the top folder instead of `Data/` or `results/`
deletes everything the Dropbox copy lacks: the checkout, the environment, the weights.

`$R log` follows the newest job log. The pull from Dropbox, as a job, is in the next section.

**Re-running is always safe**, and only what is missing runs:
- `stage` keeps each `ct.nrrd` and every recorded result.
- `segment` submits only series with models still to run, and runs only those models.
- `segment --retry-failed` also retries the models that failed.

**Staging before the download has finished is fine.** Run `stage` again once it has, then
`segment`:
- Files rclone is still writing (`*.partial`) are ignored.
- A series whose files changed since it was staged (file count or total bytes) is staged again.
  Everything computed from its incomplete volume is deleted, and `segment` runs it again.
- A series a segment job is working on at that moment is left alone. That `stage` run says so;
  run `stage` again after the job ends.
  - If a series changes under a running task anyway, the task records nothing from the old volume.
- Manifest rows keep their numbers, and new series get new rows at the end. An array submitted
  earlier still runs the series it was submitted for.
- `segment` refuses to submit while a `stage` job is queued or running.

## Interruptions (the Sunday power-off)

**What a kill costs.** A series' models are recorded one by one in its `series.json`. A job killed
by its time limit or by the power going off loses only the model it was running.

**Why jobs are 3 hours.** One series with all ten models takes up to ~2 h for the largest scans on
an RTX 6000, so `SEG_TIME` is 3 h. Slurm won't start a job whose time limit crosses a maintenance
reservation, so with short jobs the cluster stays busy until close to the outage.

**When the power is back**, run `$R segment` again (and `--retry-failed` if `status` lists
failures). Locks left by killed jobs are taken over: each series' lock names the Slurm job
holding it, and a task skips a series only while that job is still in `squeue`.

**GPUs.** `GPU_PARTITION=rtx6000,dgx-a100` submits each series' task to both partitions, and it
starts on whichever has a GPU free first; `GPU_CONCURRENCY` (10) caps them together. Use
`--concurrency K` to change the cap for one submission. A second array over the same rows, on
any partition, is safe: the locks keep two tasks off one series.

## Getting the data in

```sh
mkdir -p /vast/lnq/LNQ-CLL/results/logs
sbatch -A lnqmlsc -p basic --job-name cll-pull --time 0-08:00:00 --mem 4G --cpus-per-task 2 \
  --output /vast/lnq/LNQ-CLL/results/logs/pull-%j.out \
  --wrap "rclone copy 'dropbox:<CLL folder>' /vast/lnq/LNQ-CLL/Data --check-first --transfers 8 \
          --checkers 16 --skip-links --exclude .DS_Store --exclude '._*' --retries 5 --low-level-retries 20 \
          --stats 30s --stats-one-line-date --stats-log-level NOTICE"
```

`--check-first` lists everything before copying, so every 30 s stats line has the true totals and
ETA. The earlier PDAC transfers ran at 70–80 MB/s each way between Dropbox and both Martinos and
the workstation.

## What each job does

| file | runs on | does |
|---|---|---|
| `run.sh` | login node | `sbatch` wrapper, reads `cluster.conf`; `status` reads the series' state |
| `setup.sbatch` | basic | uv-managed Python 3.12 + haversack (CUDA torch) on `/vast`, `haversack weights fetch` for each model |
| `stage.py` / `stage.sbatch` | basic | header scan, the batch's series rule, `ct.nrrd` via SimpleITK; folder names identical to the module's |
| `segment.py` / `segment.sbatch` | GPU, one series per array task | `haversack segment` per pending model, `series.json`, timing records, then `analyze.py` |
| `status.py` | login node | done/failed/pending per model, cost fitted per model (seconds = a + b x litres), GPU-hours left, ETA |

## Estimates (before measuring)

Measured on MLSC with the same four LNQ models (the PDAC run, about 210 volumes):
- **The four LNQ models together:** about 23 s per litre of scanned volume, on an RTX 6000.
  - **What limits them:** CPU-side resampling, not the GPU.
  - **A100:** about 20 % faster.
- **The six liver/spleen models:** about 6 s/L together (estimated).
- **Per series:** a few minutes of model loading.

For the first 2 patients (105 eligible series, about 7,000 L) that is about 69 GPU-hours. That
is about 11.5 h on 6 GPUs, or about 6 h on 12.

`status` replaces these estimates with each model's own measurements as soon as it has run.
