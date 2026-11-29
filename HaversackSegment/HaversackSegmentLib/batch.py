"""The batch's plain parts: which series to run, where their results go, what is already done,
and the CSV summaries built from them.

A batch works through every CT series in Slicer's DICOM database, runs a profile's models on
each (``Resources/batch_lnq_cll.json``: the four LNQ lymph-node models and the liver/spleen
models) and measures the results. Every series keeps its own folder:

    <out>/subjects/<PatientID>/<StudyDate>_<Accession>/<SeriesNumber>_<desc>_<uid hash>/
        series.json         the series' DICOM facts and what has been done to it
        ct.nrrd             the input, kept for review and later passes (radiomics)
        <task>.seg.nrrd     one per model (``lnq-mediastinal-v1.seg.nrrd``, ``ts.v3-total.seg.nrrd``)
        nodes-<category>.seg.nrrd, analysis.json    from analyze.py
        stats.csv, nodes.csv                         Segment Statistics, from Slicer

Re-running is always safe: ``series.json`` records each model's outcome, so a run only does
what is missing - a new series, a model added to the profile, or (when asked) a model that
failed. Every file is written to ``<name>.partial`` and moved into place, so a crash or a Cancel
never leaves half a file.

The output holds PHI (patient IDs, accession numbers, dates); it belongs in a local folder, not
in a repository.

No Slicer imports: this is plain data, testable outside Slicer, and also imported by the
background scripts (analyze.py, track.py) that run in haversack's environment.
"""
from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
import re
from pathlib import Path

PROFILE = Path(__file__).resolve().parent.parent / "Resources" / "batch_lnq_cll.json"
SCHEMA = 1

# ------------------------------------------------------------------------------------------------
# the profile
# ------------------------------------------------------------------------------------------------


def load_profile(path=PROFILE) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def task_file(task: str) -> str:
    """The file a task's labels are written to: haversack's own batch naming (':' -> '-')."""
    return task.replace(":", "-") + ".seg.nrrd"


def task_slug(task: str) -> str:
    """A task as a column-name suffix: ``ts.v3:total`` -> ``ts_v3_total``."""
    return re.sub(r"[^0-9A-Za-z]+", "_", task).strip("_")


def models_by_task(profile) -> dict:
    return {m["task"]: m for m in profile["models"]}


def node_models(profile) -> list:
    return [m for m in profile["models"] if m["role"] == "nodes"]


def organ_models(profile) -> list:
    return [m for m in profile["models"] if m["role"] == "organs"]


def default_tasks(profile) -> list:
    return [m["task"] for m in profile["models"] if m.get("default", True)]


def nodes_file(category: str) -> str:
    return f"nodes-{category}.seg.nrrd"


# ------------------------------------------------------------------------------------------------
# which series to run (after SlicerLNQ-Chronicler's mlsc/stage_dicom.py)
# ------------------------------------------------------------------------------------------------

CT_SOP_CLASSES = {"1.2.840.10008.5.1.4.1.1.2",      # CT Image
                  "1.2.840.10008.5.1.4.1.1.2.1",    # Enhanced CT
                  "1.2.840.10008.5.1.4.1.1.2.2"}    # Legacy Converted Enhanced CT
SPECTRAL_PATTERNS = [
    ("vnc", re.compile(r"\bVNC\b|VIRTUAL[ _]?NON[ _]?CONTRAST", re.I)),
    ("iodine", re.compile(r"IODINE|\bIMAP\b|I-?MAP", re.I)),
    ("monoenergetic", re.compile(r"MONO|\bkeV\b|\d{2,3}\s*keV|\bME\d{2,3}\b", re.I)),
    ("zeff", re.compile(r"Z[ _-]?EFF", re.I)),
    ("spectral", re.compile(r"SPECTRAL|\bSPP\b|PURE[ _]?LUMEN|CALCIUM[ _]?REMOVAL", re.I)),
    ("material_density", re.compile(r"\bGSI[ _]?MD\b|MATERIAL[ _]?DENSITY", re.I)),     # GE's iodine/water maps
]
#: A reconstruction in another plane, or a projection, named in the description or ImageType:
#: skipped even when the geometry tags say axial.
REFORMAT_RE = re.compile(r"\b(SAG|SAGG?IT+AL|COR|CORONAL|M(?:IN)?IPS?)\b", re.I)
KERNEL_RE = re.compile(r"\b([BQHS][rv]?\d{2}[a-z]?)\b")


def _unit(v):
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else list(v)


def orientation_class(iop, axial_min_cos=0.8) -> str:
    """'axial' | 'coronal' | 'sagittal' | 'oblique' | 'unknown', from the slice normal."""
    if not iop or len(iop) != 6:
        return "unknown"
    r, c = _unit(iop[:3]), _unit(iop[3:])
    n = _unit([r[1] * c[2] - r[2] * c[1], r[2] * c[0] - r[0] * c[2], r[0] * c[1] - r[1] * c[0]])
    ax = [abs(x) for x in n]
    if ax[2] >= axial_min_cos:
        return "axial"
    if ax[1] >= axial_min_cos:
        return "coronal"
    if ax[0] >= axial_min_cos:
        return "sagittal"
    return "oblique"


def spectral_kind(description: str, image_type) -> str:
    """The description first (what the technologist named it), ImageType as the fallback."""
    for text in (description or "", " ".join(image_type or [])):
        for kind, pattern in SPECTRAL_PATTERNS:
            if pattern.search(text):
                return kind
    return ""


def classify_series(tags: dict, rule: dict) -> tuple:
    """``(eligible, reasons, notes)`` for one series, from tags read off one of its instances.

    ``tags``: modality, sop_class, image_type (list of tokens), series_description, iop (six
    floats), n_instances, kernel. ``reasons`` say why a series is not run; ``notes`` describe one
    that is (kernel, spectral kind, derived)."""
    reasons, notes = [], []
    image_type = [t.upper() for t in (tags.get("image_type") or [])]
    description = tags.get("series_description") or ""
    if (tags.get("modality") or "") != "CT":
        reasons.append(f"modality={tags.get('modality') or 'none'}")
    if tags.get("sop_class") and tags["sop_class"] not in CT_SOP_CLASSES:
        reasons.append(f"sop_class={tags['sop_class']}")
    tokens = set(rule.get("reject_tokens") or [])
    words = set(re.findall(r"[A-Z]+", f"{description} {' '.join(image_type)}".upper()))
    hit = sorted(tokens & words)
    if hit:
        reasons.append("localizer" if hit[0] in ("LOCALIZER", "SCOUT", "TOPOGRAM", "TOPO") else hit[0].lower())
    if reasons:
        return False, reasons, notes
    if "DERIVED" in image_type and "SECONDARY" in image_type and rule.get("reject_derived_secondary", True):
        return False, ["reconstruction (DERIVED\\SECONDARY)"], notes      # reformats, MIPs, CAD outputs
    m = REFORMAT_RE.search(f"{description} {' '.join(image_type)}")
    if m and rule.get("reject_reformats", True):
        word = m.group(1).upper()
        kind = "mip" if "IP" in word else "sagittal" if word.startswith("SAG") else "coronal"
        return False, [f"reformat={kind}"], notes
    for key in ("iop", "iop_last"):                      # first and last instance: a mixed series is out
        orientation = orientation_class(tags.get(key), rule.get("axial_min_cos", 0.8)) if (key == "iop" or tags.get(key)) else "axial"
        if orientation != "axial":
            return False, [f"orientation={orientation}"], notes
    n = int(tags.get("n_instances") or 0)
    if n < int(rule.get("min_slices", 20)):
        return False, [f"too_few_slices={n}"], notes
    kind = spectral_kind(description, image_type)
    if kind:
        if rule.get("reject_spectral", True):
            return False, [f"spectral={kind}"], notes
        notes.append(f"spectral={kind}")
    if "DERIVED" in image_type:
        notes.append("derived_" + ("secondary" if "SECONDARY" in image_type else "primary"))
    m = KERNEL_RE.search(tags.get("kernel") or "") or KERNEL_RE.search(description)
    if m:
        notes.append(f"kernel={m.group(1)}")
    return True, reasons, notes


def _float(value, default=None):
    try:
        return float(str(value).split("\\")[0])
    except (TypeError, ValueError):
        return default


def tracking_regions(profile) -> list:
    """The regions nodes are tracked in, each on its own series per study (``tracking_regions``
    in the profile): ``[{"id", "categories", "landmarks", "organs"}]``. A profile without them
    tracks every category together, on the thinnest series."""
    regions = profile.get("tracking_regions")
    if regions:
        return regions
    return [{"id": "all", "categories": list(profile.get("categories") or {}), "landmarks": [], "organs": True}]


def region_of(profile) -> dict:
    """``{category: region id}``."""
    return {c: r["id"] for r in tracking_regions(profile) for c in r.get("categories") or []}


def visit_key(series: dict) -> str:
    """The time point a series belongs to: its study date. An exam here is often exported as
    several studies on one day, one accession per region (neck, chest, abdomen-pelvis); a time
    point is the day, not the study."""
    return str(series.get("study_date") or series.get("study_uid") or "")


def region_choice(series: list, region: dict, rule: dict, min_coverage=0.5, tolerance=0.1) -> dict:
    """The series each visit (``visit_key``: the study date) is tracked on in one region:
    ``{visit: series_uid}``.

    Exams here are often split by region (neck thins, chest 2.5 mm, abdomen-pelvis 5 mm, even as
    separate studies on one day), so the thinnest series is often a neck scan. What counts first is how much of the region a series
    shows: for each of the region's landmark structures (lungs, heart and scapulae; liver,
    kidneys and pelvis), its volume in the series (``landmarks_ml``) as a fraction of the most the
    patient shows anywhere, averaged. A visit whose best series covers less than ``min_coverage``
    of the region has no time point in it. Among the series within ``tolerance`` of the visit's
    best coverage: the thinnest, a soft kernel before a sharp (lung/bone) one, the most slices,
    the lowest series number. Every eligible series is still segmented and measured."""
    sharp = re.compile(rule.get("sharp_kernel_pattern") or "LUNG|BONE|SHARP", re.I)
    landmarks = list(region.get("landmarks") or [])
    series = [s for s in series if s.get("eligible", True)]
    most = {l: max((_float((s.get("landmarks_ml") or {}).get(l), 0.0) for s in series), default=0.0)
            for l in landmarks}
    used = [l for l in landmarks if most[l] > 0]

    def coverage(s):
        if not landmarks:
            return 1.0
        if not used:
            return 0.0
        ml = s.get("landmarks_ml") or {}
        return sum(min(1.0, _float(ml.get(l), 0.0) / most[l]) for l in used) / len(used)

    by_visit = {}
    for s in series:
        by_visit.setdefault(visit_key(s), []).append((coverage(s), s))
    out = {}
    for visit, scored in by_visit.items():
        best = max(c for c, _s in scored)
        if best < (min_coverage if landmarks else 0.0):
            continue

        def key(cs):
            c, s = cs
            is_sharp = bool(sharp.search(f"{s.get('kernel') or ''} {s.get('series_description') or ''}"))
            return (_float(s.get("slice_thickness"), 99.0), is_sharp, -int(s.get("n_instances") or 0),
                    _float(s.get("series_number"), 9999.0))
        out[visit] = min((cs for cs in scored if cs[0] >= best - tolerance), key=key)[1]["series_uid"]
    return out


# ------------------------------------------------------------------------------------------------
# where things go
# ------------------------------------------------------------------------------------------------


def safe_name(text, limit=40) -> str:
    s = re.sub(r"[^0-9A-Za-z._-]+", "_", str(text or "")).strip("._")
    return s[:limit] or "x"


def short_hash(text, n=6) -> str:
    return hashlib.sha1(str(text).encode("utf-8")).hexdigest()[:n]


def subject_dir(out, patient_id) -> Path:
    return Path(out) / "subjects" / safe_name(patient_id or "no-patient-id", 64)


def study_dir_name(rec: dict) -> str:
    accession = safe_name(rec.get("accession"), 24) if rec.get("accession") else short_hash(rec["study_uid"], 8)
    return f"{rec.get('study_date') or 'nodate'}_{accession}"


def series_dir_name(rec: dict) -> str:
    number = _float(rec.get("series_number"))
    num = f"{int(number):03d}" if number is not None else "000"
    return f"{num}_{safe_name(rec.get('series_description'), 32)}_{short_hash(rec['series_uid'])}"


def series_dir(out, rec: dict) -> Path:
    return subject_dir(out, rec.get("patient_id")) / study_dir_name(rec) / series_dir_name(rec)


def tracking_dir(out, patient_id, region=None) -> Path:
    """The patient's tracking folder, or one region's inside it."""
    d = subject_dir(out, patient_id) / "tracking"
    return d / safe_name(region) if region else d


# ------------------------------------------------------------------------------------------------
# files, atomically
# ------------------------------------------------------------------------------------------------


def atomic_write_text(path, text: str):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    with open(partial, "w", encoding="utf-8", newline="") as f:
        f.write(text)
    os.replace(partial, path)


def write_json(path, obj):
    atomic_write_text(path, json.dumps(obj, indent=1, sort_keys=False, default=_json_default) + "\n")


def _json_default(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"not JSON serializable: {type(o).__name__}")


def read_json(path, default=None):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


def same_files(a, b, seconds=2.0) -> bool:
    """Whether two ``file_signature``s describe the same files: the same names and sizes, and times
    within ``seconds``. Results computed on the cluster come back through Dropbox, which keeps
    modification times only to the second; that alone must not make them look stale."""
    if not isinstance(a, dict) or not isinstance(b, dict) or set(a) != set(b):
        return False
    for name, (size_a, ns_a) in a.items():
        size_b, ns_b = b[name]
        if size_a != size_b or abs(ns_a - ns_b) > seconds * 1e9:
            return False
    return True


def file_signature(paths) -> dict:
    """``{name: [size, mtime_ns]}`` of the files that exist: what a result was computed from."""
    sig = {}
    for p in paths:
        p = Path(p)
        try:
            st = p.stat()
        except OSError:
            continue
        sig[p.name] = [st.st_size, st.st_mtime_ns]
    return sig


# ------------------------------------------------------------------------------------------------
# what has been done to a series
# ------------------------------------------------------------------------------------------------

SERIES_FIELDS = ("patient_id", "study_uid", "study_date", "study_time", "accession", "study_description",
                 "series_uid", "series_number", "series_description", "modality", "sop_class",
                 "image_type", "n_instances", "slice_thickness", "pixel_spacing", "kernel",
                 "contrast_agent", "kvp", "manufacturer", "frame_of_reference_uid")


def new_state(rec: dict, eligible: bool, reasons=(), notes=()) -> dict:
    return {"schema": SCHEMA, "series": {k: rec.get(k) for k in SERIES_FIELDS},
            "eligible": bool(eligible), "reasons": list(reasons), "notes": list(notes),
            "warnings": [], "models": {}, "analysis": {}, "stats": {}}


def load_state(sdir):
    return read_json(Path(sdir) / "series.json")


def save_state(sdir, state: dict):
    write_json(Path(sdir) / "series.json", state)


def now_iso() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def record_model(state: dict, task: str, status: str, *, done=None, seconds=None, message=None):
    """A model's outcome on this series: ``ok`` (with haversack's done event) or ``failed``."""
    entry = {"status": status, "when": now_iso(), "file": task_file(task)}
    if seconds is not None:
        entry["seconds"] = round(float(seconds), 1)
    if done:
        entry["present"] = done.get("present")
        entry["structures"] = done.get("structures")
        entry["timings"] = done.get("timings")
    if message:
        entry["message"] = str(message)[:2000]
    state["models"][task] = entry


def model_done(state: dict, sdir, task: str) -> bool:
    e = (state or {}).get("models", {}).get(task)
    return bool(e and e.get("status") == "ok" and (Path(sdir) / task_file(task)).is_file())


def pending_models(state, sdir, tasks, retry_failed=False) -> list:
    """The tasks still to run on a series: never tried, or their output is gone; a failed one only
    when ``retry_failed`` (so a model that cannot run on a series does not block every re-run)."""
    out = []
    models = (state or {}).get("models", {})
    for task in tasks:
        if model_done(state, sdir, task):
            continue
        if models.get(task, {}).get("status") == "failed" and not retry_failed:
            continue
        out.append(task)
    return out


def analysis_inputs(sdir, profile) -> list:
    return [Path(sdir) / task_file(m["task"]) for m in profile["models"]]


def analysis_needed(state, sdir, profile) -> bool:
    if not state:
        return False
    sig = file_signature(analysis_inputs(sdir, profile))
    if not any(name in sig for name in (task_file(m["task"]) for m in node_models(profile))):
        return False                                   # no lymph-node output yet
    a = state.get("analysis") or {}
    return (a.get("status") != "ok" or not same_files(a.get("inputs"), sig)
            or not (Path(sdir) / "analysis.json").is_file())


def stats_inputs(sdir, profile) -> list:
    return (analysis_inputs(sdir, profile)
            + [Path(sdir) / nodes_file(c) for c in profile["categories"]] + [Path(sdir) / "ct.nrrd"])


#: the workstation's Segment Statistics record, beside series.json: the cluster's series.json
#: comes back through Dropbox and replaces the workstation's, so the record also lives here
STATS_RECORD = "stats.json"


def stats_record(state, sdir) -> dict:
    """The series' Segment Statistics record: from series.json, else from ``stats.json``."""
    return (state or {}).get("stats") or read_json(Path(sdir) / STATS_RECORD) or {}


def record_stats(sdir, state, record: dict):
    state["stats"] = record
    save_state(sdir, state)
    write_json(Path(sdir) / STATS_RECORD, record)


def stats_needed(state, sdir, profile) -> bool:
    if not state or not any(model_done(state, sdir, m["task"]) for m in profile["models"]):
        return False
    s = stats_record(state, sdir)
    return (s.get("status") != "ok" or not same_files(s.get("inputs"), file_signature(stats_inputs(sdir, profile)))
            or not (Path(sdir) / "stats.csv").is_file())


def series_status(state, sdir, tasks) -> str:
    """One word for the series table: skipped / pending / partial / failed / done."""
    if not state:
        return "pending"
    if not state.get("eligible"):
        return "skipped"
    done = [t for t in tasks if model_done(state, sdir, t)]
    failed = [t for t in tasks if state["models"].get(t, {}).get("status") == "failed" and t not in done]
    measured = stats_record(state, sdir).get("status") == "ok"
    if len(done) + len(failed) == len(tasks) and (measured or not done):
        if not failed:
            return "done"
        return "failed" if not done else f"done, {len(failed)} failed"
    return "partial" if done else "pending"


# ------------------------------------------------------------------------------------------------
# rows and CSVs
# ------------------------------------------------------------------------------------------------

BASE_COLUMNS = ["patient_id", "study_date", "days_from_baseline", "accession", "study_uid", "series_uid",
                "series_number", "series_description", "slice_thickness", "kernel", "tracking"]


def flatten_stats(stats: dict) -> dict:
    """Segment Statistics values as CSV columns: a point or direction in RAS becomes ``_r/_a/_s``,
    any other vector ``_0, _1, ...``."""
    out = {}
    for key, value in stats.items():
        if isinstance(value, (list, tuple)):
            ras = key.endswith("_ras") or "_ras_" in key
            suffixes = ("r", "a", "s") if ras and len(value) == 3 else [str(i) for i in range(len(value))]
            for s, v in zip(suffixes, value):
                out[f"{key}_{s}"] = v
        else:
            out[key] = value
    return out


def series_columns(series: dict, tracking=False) -> dict:
    return {"patient_id": series.get("patient_id"), "study_date": series.get("study_date"),
            "days_from_baseline": "", "accession": series.get("accession"),
            "study_uid": series.get("study_uid"), "series_uid": series.get("series_uid"),
            "series_number": series.get("series_number"),
            "series_description": series.get("series_description"),
            "slice_thickness": series.get("slice_thickness"), "kernel": series.get("kernel"),
            "tracking": tracking_text(tracking)}


def tracking_text(tracking) -> str:
    """The regions a series is tracked in, as the ``tracking`` column: ``"abdomen chest"``, or
    ``""`` when it is not a tracking series."""
    if isinstance(tracking, str):
        return tracking
    if isinstance(tracking, bool) or tracking is None:
        return "1" if tracking else ""
    return " ".join(sorted(tracking))


def write_csv(path, rows, first=()):
    """Rows (dicts) as CSV: ``first`` columns, then the rest in order of appearance."""
    columns, seen = [], set()
    for c in list(first):
        if c not in seen:
            columns.append(c)
            seen.add(c)
    for row in rows:
        for c in row:
            if c not in seen:
                columns.append(c)
                seen.add(c)
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=columns, extrasaction="ignore", lineterminator="\n")
    w.writeheader()
    for row in rows:
        w.writerow({c: _cell(row.get(c, "")) for c in columns})
    atomic_write_text(path, buf.getvalue())


def _cell(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else f"{v:.6g}"
    return "" if v is None else v


def read_csv(path) -> list:
    try:
        with open(path, encoding="utf-8-sig", newline="") as f:
            return list(csv.DictReader(f))
    except OSError:
        return []


def coverage_flags(names) -> dict:
    """What the scan covers, from the structures the anatomy model found. Used to flag (never to
    zero) a category whose region is outside the field of view: an "inguinal node" in a chest CT
    is a misclassified axillary one."""
    names = {str(n).lower() for n in names or ()}
    has = lambda *xs: int(any(x in names for x in xs))   # noqa: E731
    lungs = has("lung_upper_lobe_left", "lung_lower_lobe_left", "lung_upper_lobe_right",
                "lung_middle_lobe_right", "lung_lower_lobe_right")
    return {"chest_in_fov": lungs,
            "axilla_in_fov": int(lungs and has("scapula_left", "scapula_right", "humerus_left", "humerus_right")),
            "abdomen_in_fov": has("liver", "kidney_left", "kidney_right"),
            "pelvis_in_fov": has("hip_left", "hip_right", "sacrum"),
            "inguinal_in_fov": has("femur_left", "femur_right")}


CATEGORY_FOV = {"mediastinal": "chest_in_fov", "axillary": "axilla_in_fov",
                "abdominopelvic": "abdomen_in_fov", "inguinal": "inguinal_in_fov"}


def days_between(d0: str, d1: str):
    try:
        a = datetime.datetime.strptime(str(d0)[:8], "%Y%m%d")
        b = datetime.datetime.strptime(str(d1)[:8], "%Y%m%d")
    except ValueError:
        return ""
    return (b - a).days


# ------------------------------------------------------------------------------------------------
# the clinical sheet (iwCLL SPD, % change, response), joined on accession number
# ------------------------------------------------------------------------------------------------

ACCESSION_COLUMNS = ("accessionnumber", "accession", "accession_number", "accession number", "acc", "acc#")


def read_clinical(path) -> tuple:
    """``({accession: {clin_<column>: value}}, problems)`` from a CSV with an accession column."""
    rows = read_csv(path)
    if not rows:
        return {}, [f"{path}: no rows"]
    key = next((c for c in rows[0] if c and c.strip().lower() in ACCESSION_COLUMNS), None)
    if key is None:
        return {}, [f"{path}: no accession-number column (one of {', '.join(ACCESSION_COLUMNS)})"]
    out, problems = {}, []
    for r in rows:
        acc = (r.get(key) or "").strip()
        if not acc:
            continue
        if acc in out:
            problems.append(f"accession {acc} appears more than once; the first row is used")
            continue
        out[acc] = {f"clin_{safe_name(c, 48)}": v for c, v in r.items() if c and c != key}
    return out, problems


# ------------------------------------------------------------------------------------------------
# the summaries, rebuilt from every series folder
# ------------------------------------------------------------------------------------------------


def iter_series(out):
    """``(series folder, state)`` for every series the batch has seen."""
    root = Path(out) / "subjects"
    if not root.is_dir():
        return
    for path in sorted(root.glob("*/*/*/series.json")):
        state = read_json(path)
        if state:
            yield path.parent, state


def baselines(states) -> dict:
    """The earliest study date per patient, among series that have results."""
    base = {}
    for _sdir, st in states:
        s = st["series"]
        d = s.get("study_date") or ""
        if d and st.get("models") and (s["patient_id"] not in base or d < base[s["patient_id"]]):
            base[s["patient_id"]] = d
    return base


def series_summary_row(state: dict, stats_rows: list, analysis: dict, profile: dict, tracking=False) -> dict:
    """One wide row per series: node volume per category, node counts and the largest node
    (analysis), liver and spleen per organ model, their overlap with the nodes, and what the scan
    covers.

    Volumes come from Segment Statistics (``stats.csv``) and, for a series not measured yet, from
    ``analysis.json``. Both count the same voxels of the same label files, so the numbers are
    identical, and a series segmented on the cluster is on the dashboard before Slicer has
    measured it."""
    row = series_columns(state["series"], tracking)
    ok = [t for t, e in state.get("models", {}).items() if e.get("status") == "ok"]
    row["models_ok"] = len(ok)
    row["models_failed"] = sum(1 for e in state.get("models", {}).values() if e.get("status") == "failed")
    analysis = analysis or {}
    cov = analysis.get("coverage") or {}
    total, any_volume = 0.0, False
    measured = bool(stats_rows)
    for m in node_models(profile):
        cat = m["category"]
        c = (analysis.get("categories") or {}).get(cat) or {}
        vol = next((r.get("volume_cm3") for r in stats_rows if r.get("role") == "nodes" and r.get("structure") == cat), "")
        if vol == "" and not measured:
            vol = c.get("total_ml", "")                  # not measured yet
        if vol == "" and m["task"] in ok and measured:
            vol = 0.0                                    # the model ran and found nothing
        row[f"{cat}_ml"] = vol
        if vol not in ("", None):
            total += float(vol)
            any_volume = True
        row[f"{cat}_nodes"] = c.get("n_nodes", "")
        row[f"{cat}_largest_ml"] = c.get("largest_ml", "")
        row[f"{cat}_specks"] = c.get("n_specks", "")
        fov = CATEGORY_FOV.get(cat)
        row[f"{cat}_region_in_fov"] = cov.get(fov, "") if fov else ""
    row["total_node_ml"] = total if any_volume else ""
    organs = analysis.get("organs") or {}
    for m in organ_models(profile):
        slug = task_slug(m["task"])
        for organ in profile["organs"]:
            vol = next((r.get("volume_cm3") for r in stats_rows if r.get("role") == "organs"
                        and r.get("model") == m["task"] and r.get("structure") == organ), "")
            o = (organs.get(m["task"]) or {}).get(organ) or {}
            if vol == "" and not measured:
                vol = o.get("ml", "")                    # not measured yet
            if vol == "" and m["task"] not in ok:
                continue
            row[f"{organ}_ml__{slug}"] = vol
            row[f"{organ}_node_overlap_ml__{slug}"] = o.get("node_overlap_ml", "")
            row[f"{organ}_minus_nodes_ml__{slug}"] = o.get("minus_nodes_ml", "")
    for k, v in cov.items():
        row[k] = v
    return row


def rebuild_summaries(out, profile, clinical=None) -> dict:
    """Every summary, rebuilt from the series folders (cheap next to segmenting, and always in step
    with what is on disk):

    - ``subjects/<id>/<id>.csv``: that subject's measurement rows (each category and organ);
    - ``summary_long.csv``: every subject's rows; ``summary_nodes.csv``: every node's;
    - ``summary_series.csv``: one wide row per series (``series_summary_row``), with the clinical
      sheet's columns joined on accession number when ``clinical`` is given;
    - ``agreement.csv``: liver and spleen Dice between organ models, per series;
    - ``summary_tracks.csv``: every subject's node tracks (track.py), region by region.

    The ``tracking`` column names the regions a series is tracked in (``"abdomen chest"``).
    """
    out = Path(out)
    states = list(iter_series(out))
    base = baselines(states)
    clin, problems = read_clinical(clinical) if clinical else ({}, [])
    tracked = {}                                         # series uid -> the regions it is tracked in
    for pid in base:
        for region in tracking_regions(profile):
            tp = read_json(tracking_dir(out, pid, region["id"]) / "timepoints.json") or {}
            for t in tp.get("timepoints", []):
                tracked.setdefault(t.get("series_uid"), set()).add(region["id"])
    by_subject, long_rows, node_rows, series_rows, agreement_rows = {}, [], [], [], []
    for sdir, st in states:
        s = st["series"]
        if not st.get("eligible") or not st.get("models"):
            continue
        days = days_between(base.get(s["patient_id"], ""), s.get("study_date") or "")
        is_tracking = tracking_text(tracked.get(s["series_uid"], set()))
        stats = read_csv(sdir / "stats.csv")
        for r in stats:
            r["days_from_baseline"] = days
            r["tracking"] = is_tracking
        long_rows += stats
        by_subject.setdefault(s["patient_id"], []).extend(stats)
        for r in read_csv(sdir / "nodes.csv"):
            r["days_from_baseline"] = days
            r["tracking"] = is_tracking
            node_rows.append(r)
        analysis = read_json(sdir / "analysis.json") or {}
        row = series_summary_row(st, stats, analysis, profile, is_tracking)
        row["days_from_baseline"] = days
        row["series_folder"] = str(sdir.relative_to(out))
        row.update(clin.get((s.get("accession") or "").strip(), {}))
        series_rows.append(row)
        for a in analysis.get("agreement") or []:
            agreement_rows.append({**series_columns(s, is_tracking), "days_from_baseline": days, **a})
    for pid, rows in by_subject.items():
        write_csv(subject_dir(out, pid) / f"{safe_name(pid, 64)}.csv", rows, BASE_COLUMNS)
    write_csv(out / "summary_long.csv", long_rows, BASE_COLUMNS)
    write_csv(out / "summary_nodes.csv", node_rows, BASE_COLUMNS)
    write_csv(out / "summary_series.csv", series_rows, BASE_COLUMNS)
    write_csv(out / "agreement.csv", agreement_rows, BASE_COLUMNS)
    track_rows = []
    for pid in sorted(base):
        for region in tracking_regions(profile):
            track_rows += read_csv(tracking_dir(out, pid, region["id"]) / "tracks.csv")
    write_csv(out / "summary_tracks.csv", track_rows, ["patient_id", "region", "track_id"])
    return {"series": len(series_rows), "subjects": len(by_subject), "nodes": len(node_rows),
            "tracks": len({(r.get("patient_id"), r.get("region"), r.get("track_id")) for r in track_rows}),
            "clinical_matched": sum(1 for r in series_rows if any(k.startswith("clin_") for k in r)),
            "problems": problems}
