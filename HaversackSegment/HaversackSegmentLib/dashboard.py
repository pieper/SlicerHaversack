"""The batch's dashboard: one self-contained HTML page, shown in a Slicer web widget.

Built from the summaries (``summary_series.csv``, ``summary_tracks.csv``, ``agreement.csv``)
with ECharts inlined from ``Resources/echarts.min.js``, so nothing is fetched from anywhere and
the page's data (patient IDs, dates, accession numbers) never leaves the machine.

- **A subject over time**: node volume per LNQ category and in total, liver and spleen for a
  chosen organ model on a second axis, and a chosen clinical column (iwCLL SPD, % change, ...)
  on a third. Each category's line follows the series its region (chest or abdomen) is tracked
  on; the study's other series (thin or 5 mm, other regions) are points beside them. The total
  adds each category from its own region's series, at the studies where every region was
  tracked. A click loads that series in Slicer.
- **The subject's nodes**: each tracked node's volume over time. A click opens the Review tab
  on that node at that time point.
- **The cohort**: every subject's total node volume as a percentage of baseline.
- **Organ-model agreement**: each organ model's liver and spleen against the first model's, per
  series, and the mean Dice of every pair.

No Slicer imports: the page is plain text, testable outside Slicer.
"""
from __future__ import annotations

import json
from pathlib import Path

try:
    from . import batch
except ImportError:
    import batch

ECHARTS = Path(__file__).resolve().parent.parent / "Resources" / "echarts.min.js"


def _num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def build_data(out, profile) -> dict:
    out = Path(out)
    series = batch.read_csv(out / "summary_series.csv")
    tracks = batch.read_csv(out / "summary_tracks.csv")
    agreement = batch.read_csv(out / "agreement.csv")
    cats = list(profile["categories"])
    organ_tasks = [m["task"] for m in batch.organ_models(profile)
                   if any(_num(r.get(f"{o}_ml__{batch.task_slug(m['task'])}")) is not None
                          for r in series for o in profile["organs"])] or [m["task"] for m in batch.organ_models(profile)]
    clin = sorted({k for r in series for k in r if k.startswith("clin_")
                   and sum(1 for x in series if _num(x.get(k)) is not None) >= 2})
    rows = []
    for r in series:
        row = {k: r.get(k) for k in ("patient_id", "study_date", "accession", "series_number", "series_description",
                                     "slice_thickness", "series_folder")}
        row["days"] = _num(r.get("days_from_baseline"))
        row["tracking"] = (r.get("tracking") or "").split()        # the regions it is tracked in
        row["cats"] = {c: _num(r.get(f"{c}_ml")) for c in cats}
        row["fov"] = {c: r.get(f"{c}_region_in_fov") for c in cats}
        row["total"] = _num(r.get("total_node_ml"))
        row["organs"] = {t: {o: _num(r.get(f"{o}_ml__{batch.task_slug(t)}")) for o in profile["organs"]}
                         for t in organ_tasks}
        row["clin"] = {k: _num(r.get(k)) for k in clin}
        row["clin_text"] = {k: r.get(k) for k in r if k.startswith("clin_") and _num(r.get(k)) is None and r.get(k)}
        rows.append(row)
    tr = {}
    for r in tracks:
        key = (r["patient_id"], r.get("region"), r["track_id"])
        t = tr.setdefault(key, {"patient_id": r["patient_id"], "region": r.get("region"), "track_id": r["track_id"],
                                "name": r.get("name"), "category": r.get("category"), "points": []})
        t["points"].append({"k": int(r.get("k") or 0), "days": _num(r.get("days_from_baseline")),
                            "ml": _num(r.get("ml")) or 0.0, "status": r.get("status")})
    pairs = {}
    for a in agreement:
        d = _num(a.get("dice"))
        if d is not None:
            pairs.setdefault((a["organ"], a["model_a"], a["model_b"]), []).append(d)
    regions = batch.tracking_regions(profile)
    return {"generated": batch.now_iso(), "categories": cats,
            "region_of": batch.region_of(profile), "regions": [r["id"] for r in regions],
            "organ_region": next((r["id"] for r in regions if r.get("organs")), regions[0]["id"]),
            "colors": {c: "rgb(%d,%d,%d)" % tuple(profile["categories"][c]["color"]) for c in cats},
            "organs": profile["organs"], "organ_tasks": organ_tasks, "clinical": clin,
            "series": rows, "tracks": list(tr.values()),
            "agreement": [{"organ": o, "a": a, "b": b, "n": len(v), "mean": sum(v) / len(v), "min": min(v)}
                          for (o, a, b), v in sorted(pairs.items())]}


def build_html(out, profile) -> str:
    data = json.dumps(build_data(out, profile)).replace("</", "<\\/")
    lib = ECHARTS.read_text(encoding="utf-8").replace("</script", "<\\/script")
    return TEMPLATE.replace("%%ECHARTS%%", lib).replace("%%DATA%%", data)


TEMPLATE = r"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>LNQ-CLL batch</title>
<script>%%ECHARTS%%</script>
<style>
  :root { --bg:#ffffff; --fg:#1f2328; --muted:#636c76; --line:#d0d7de; --panel:#f6f8fa; --frame:#c77700; }
  @media (prefers-color-scheme: dark) { :root { --bg:#1e1e1e; --fg:#e6e6e6; --muted:#a0a0a0; --line:#3a3a3a; --panel:#262626; --frame:#ffc233; } }
  body { margin:0; font:13px/1.45 -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; color:var(--fg); background:var(--bg); }
  header { display:flex; flex-wrap:wrap; gap:12px; align-items:center; padding:10px 16px; border-bottom:1px solid var(--line); }
  header h1 { font-size:15px; margin:0 8px 0 0; }
  .muted { color:var(--muted); }
  label { display:inline-flex; gap:6px; align-items:center; }
  select { font:inherit; }
  main { display:grid; grid-template-columns: repeat(auto-fit, minmax(520px, 1fr)); gap:12px; padding:12px 16px; }
  section { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:8px 10px; }
  section h2 { font-size:13px; margin:2px 0 6px; }
  .chart { height:340px; }
  table { border-collapse:collapse; width:100%; font-size:12px; }
  td, th { border-bottom:1px solid var(--line); padding:3px 6px; text-align:left; }
  th { color:var(--muted); font-weight:600; }
  [hidden] { display:none !important; }
  .player { display:inline-flex; gap:8px; align-items:center; padding:2px 8px; border:1px solid var(--line); border-radius:6px; }
  .player b { color:var(--frame); }
  button { font:inherit; }
</style></head>
<body>
<header>
  <h1>LNQ-CLL batch</h1><span class="muted" id="meta"></span>
  <label>Subject <select id="subject"></select></label>
  <label>Organ model <select id="organModel"></select></label>
  <label>Clinical <select id="clinical"></select></label>
  <span id="player" class="player" hidden title="Review's 4-up animation of this subject: drag the amber line on the charts to scrub it">
    <b>Review</b> <span id="frameWho" class="muted"></span>
    <button id="playBtn" type="button">Pause</button>
    <label>Speed <select id="speed"></select></label>
  </span>
</header>
<main>
  <section><h2>Subject over time <span class="muted">· click a point to load that series · drag the amber line to scrub Review's animation</span></h2><div id="c1" class="chart"></div></section>
  <section><h2>The subject's nodes <span class="muted">· click to review the node · drag the amber line to scrub</span></h2><div id="c2" class="chart"></div></section>
  <section><h2>Cohort: total node volume, % of baseline</h2><div id="c3" class="chart"></div></section>
  <section><h2>Organ models: volume against <span id="refModel"></span></h2><div id="c4" class="chart"></div>
    <table id="dice"></table></section>
</main>
<script>
const D = %%DATA%%;
const dark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
const theme = dark ? "dark" : null;
const charts = {};
function chart(id) { if (!charts[id]) charts[id] = echarts.init(document.getElementById(id), theme, {renderer: "canvas"}); return charts[id]; }
function py(code) { if (window.slicerPython) window.slicerPython.evalPython(code); else alert("Not running inside Slicer."); }
const esc = s => String(s).replace(/\\/g, "\\\\").replace(/'/g, "\\'");
const subjects = [...new Set(D.series.map(r => r.patient_id))].sort();
document.getElementById("meta").textContent =
  `${subjects.length} subjects · ${D.series.length} series · ${D.tracks.length} node tracks · ${D.generated}`;
const inRegion = (r, region) => r.tracking.includes(region);
// per study (day): each category from its own region's tracking series, and their sum where every
// region the subject is tracked in has a series that day
function studyTotals(rows) {
  const byDay = new Map();
  for (const c of D.categories) for (const r of rows.filter(r => inRegion(r, D.region_of[c]))) {
    const d = byDay.get(r.days) || {days: r.days, row: r, cats: {}, regions: new Set()};
    d.cats[c] = r.cats[c]; d.regions.add(D.region_of[c]); byDay.set(r.days, d);
  }
  const tracked = new Set([...byDay.values()].flatMap(d => [...d.regions]));
  return [...byDay.values()].sort((a, b) => a.days - b.days)
    .filter(d => [...tracked].every(g => d.regions.has(g)))
    .map(d => ({days: d.days, row: d.row, total: Object.values(d.cats).filter(v => v !== null).reduce((a, b) => a + b, 0)}));
}
function fill(id, items, labels) {
  const el = document.getElementById(id);
  el.innerHTML = items.map((v, i) => `<option value="${v}">${labels ? labels[i] : v}</option>`).join("");
  el.addEventListener("change", render);
}
fill("subject", subjects);
fill("organModel", D.organ_tasks);
fill("clinical", ["", ...D.clinical], ["none", ...D.clinical.map(c => c.slice(5))]);

function subjectChart(pid, organTask, clin) {
  const rows = D.series.filter(r => r.patient_id === pid && r.days !== null).sort((a, b) => a.days - b.days);
  const series = [];
  for (const c of D.categories) {
    const g = D.region_of[c];
    series.push({name: c, type: "line", yAxisIndex: 0, symbolSize: 7, color: D.colors[c],
                 data: rows.filter(r => inRegion(r, g)).map(r => ({value: [r.days, r.cats[c]], row: r}))});
    series.push({name: c, type: "scatter", yAxisIndex: 0, symbol: "diamond", symbolSize: 6, color: D.colors[c],
                 itemStyle: {opacity: 0.5}, data: rows.filter(r => !inRegion(r, g)).map(r => ({value: [r.days, r.cats[c]], row: r}))});
  }
  series.push({name: "total nodes", type: "line", yAxisIndex: 0, lineStyle: {width: 3}, color: dark ? "#ddd" : "#333",
               data: studyTotals(rows).map(d => ({value: [d.days, d.total], row: d.row}))});
  for (const o of D.organs) {
    series.push({name: o, type: "line", yAxisIndex: 1, lineStyle: {type: "dashed"},
                 data: rows.filter(r => inRegion(r, D.organ_region)).map(r => ({value: [r.days, (r.organs[organTask] || {})[o]], row: r}))});
  }
  if (clin) series.push({name: clin.slice(5), type: "line", yAxisIndex: 2, step: "end", lineStyle: {type: "dotted", width: 2},
                         data: rows.filter(r => r.clin[clin] !== null).map(r => ({value: [r.days, r.clin[clin]], row: r}))});
  const c = chart("c1");
  c.setOption({
    tooltip: {trigger: "item", formatter: p => {
      const r = p.data.row; const t = Object.entries(r.clin_text).map(([k, v]) => `${k.slice(5)}: ${v}`).join("<br>");
      return `${p.seriesName}: ${p.value[1] === null ? "-" : (+p.value[1]).toFixed(2)}<br>${r.study_date} · day ${r.days}<br>` +
             `#${r.series_number} ${r.series_description} (${r.slice_thickness} mm)<br>${r.accession || ""}` + (t ? "<br>" + t : ""); }},
    legend: {type: "scroll", top: 0},
    grid: {left: 56, right: clin ? 110 : 64, top: 70, bottom: 40},
    xAxis: {type: "value", name: "days from baseline", nameLocation: "middle", nameGap: 26},
    yAxis: [{type: "value", name: "nodes mL"}, {type: "value", name: "organ mL", splitLine: {show: false}},
            {type: "value", name: clin ? clin.slice(5) : "", offset: 50, show: !!clin, splitLine: {show: false}}],
    series}, true);
  c.off("click");
  c.on("click", p => { if (p.data && p.data.row) py(`slicer.util.getModuleWidget('HaversackSegment').loadBatchSeries('${esc(p.data.row.series_folder)}')`); });
}

function trackChart(pid) {
  const ts = D.tracks.filter(t => t.patient_id === pid)
    .sort((a, b) => Math.max(...b.points.map(p => p.ml)) - Math.max(...a.points.map(p => p.ml))).slice(0, 25);
  const c = chart("c2");
  c.setOption({
    tooltip: {trigger: "item", formatter: p => `${p.seriesName}<br>${p.data.region} T${p.data.k} day ${p.value[0]}: ${(+p.value[1]).toFixed(2)} mL (${p.data.status})`},
    legend: {type: "scroll", top: 0},
    grid: {left: 56, right: 20, top: 70, bottom: 40},
    xAxis: {type: "value", name: "days from baseline", nameLocation: "middle", nameGap: 26},
    yAxis: {type: "value", name: "node mL"},
    series: ts.map(t => ({name: `${t.track_id} ${t.name}`, type: "line", color: D.colors[t.category],
      symbol: "circle", symbolSize: 6, lineStyle: {opacity: 0.8},
      data: t.points.map(p => ({value: [p.days, p.ml], k: p.k, status: p.status, track: t.track_id, region: t.region}))}))}, true);
  c.off("click");
  c.on("click", p => py(`slicer.util.getModuleWidget('HaversackSegment').openReview('${esc(pid)}', '${esc(p.data.track)}', ${p.data.k}, '${esc(p.data.region)}')`));
}

function cohortChart() {
  const series = subjects.map(pid => {
    const totals = studyTotals(D.series.filter(r => r.patient_id === pid && r.days !== null));
    const base = totals.length ? totals[0].total : null;
    return {name: pid, type: "line", symbolSize: 5, lineStyle: {width: 1.5, opacity: 0.7},
            data: base ? totals.map(d => [d.days, 100 * d.total / base]) : []};
  });
  const c = chart("c3");
  c.setOption({tooltip: {trigger: "item", formatter: p => `${p.seriesName}<br>day ${p.value[0]}: ${p.value[1].toFixed(0)} %`},
    grid: {left: 50, right: 20, top: 20, bottom: 40},
    xAxis: {type: "value", name: "days from baseline", nameLocation: "middle", nameGap: 26},
    yAxis: {type: "value", name: "% of baseline"}, series}, true);
  c.off("click");
  c.on("click", p => { document.getElementById("subject").value = p.seriesName; render(); });
}

function agreementChart() {
  const ref = D.organ_tasks[0];
  document.getElementById("refModel").textContent = ref || "";
  const series = [];
  for (const o of D.organs) for (const t of D.organ_tasks.slice(1)) {
    series.push({name: `${o} · ${t}`, type: "scatter", symbolSize: 6, symbol: o === "liver" ? "circle" : "triangle",
      data: D.series.map(r => [(r.organs[ref] || {})[o], (r.organs[t] || {})[o]]).filter(v => v[0] != null && v[1] != null)});
  }
  for (let i = series.length - 1; i >= 0; i--) if (!series[i].data.length) series.splice(i, 1);
  const all = series.flatMap(s => s.data.flat());
  const hi = all.length ? Math.max(...all) : 1;
  series.push({name: "identity", type: "line", data: [[0, 0], [hi, hi]], symbol: "none", lineStyle: {type: "dashed", opacity: 0.5}});
  const c = chart("c4");
  c.setOption({tooltip: {trigger: "item"}, legend: {type: "scroll", top: 0},
    grid: {left: 60, right: 20, top: 70, bottom: 40},
    xAxis: {type: "value", name: `${ref} mL`, nameLocation: "middle", nameGap: 26}, yAxis: {type: "value", name: "mL"}, series}, true);
  document.getElementById("dice").innerHTML = "<tr><th>organ</th><th>models</th><th>series</th><th>mean Dice</th><th>worst</th></tr>" +
    D.agreement.map(a => `<tr><td>${a.organ}</td><td>${a.a} · ${a.b}</td><td>${a.n}</td><td>${a.mean.toFixed(3)}</td><td>${a.min.toFixed(3)}</td></tr>`).join("");
}

// ---- Review's animation: the frame cursor ----
// Slicer reports where the 4-up cross-fade is (window.frameCursor, from the Review tab); the
// subject's charts draw it as an amber line on their days axis. Dragging the line (or grabbing
// any empty part of the plot) pauses the animation and scrubs it through the course.
let frame = {active: false};          // as Slicer last reported it
let scrub = null;                     // the drag in progress
const FRAME = getComputedStyle(document.documentElement).getPropertyValue("--frame").trim() || "#c77700";
const GRID_TOP = 70, GRID_BOTTOM = 40;
const subjectNow = () => document.getElementById("subject").value;
const showsFrame = () => frame.active && frame.pid === subjectNow();
function pairAt(day) {
  const t = frame.tps;
  if (day <= t[0].days) return {a: t[0].k, b: t[1].k, t: 0};
  if (day >= t[t.length - 1].days) return {a: t[t.length - 2].k, b: t[t.length - 1].k, t: 1};
  let i = 0;
  while (i < t.length - 2 && t[i + 1].days <= day) i++;
  const span = t[i + 1].days - t[i].days;
  return {a: t[i].k, b: t[i + 1].k, t: span > 0 ? (day - t[i].days) / span : 1};
}
function frameLabel() {
  const at = frame.tps.find(p => Math.abs(p.days - frame.day) < 0.5);
  return `day ${Math.round(frame.day)} · ` + (at ? `T${at.k} ${at.date || ""}` : `T${frame.a} → T${frame.b} ${Math.round(100 * frame.t)}%`);
}
function drawFrame(id) {
  const c = charts[id];
  if (!c) return;
  if (!showsFrame()) { c.setOption({graphic: []}, {replaceMerge: ["graphic"]}); return; }
  const X = d => c.convertToPixel({xAxisIndex: 0}, d);
  const top = GRID_TOP, bottom = c.getHeight() - GRID_BOTTOM, x = X(frame.day);
  if (!isFinite(x)) return;
  const flip = x > c.getWidth() - 170;
  const els = frame.tps.map(p => ({type: "line", silent: true, z: 100,
    shape: {x1: X(p.days), y1: top - 8, x2: X(p.days), y2: top}, style: {stroke: FRAME, lineWidth: 2}}));
  els.push({type: "line", silent: true, z: 100, shape: {x1: x, y1: top - 10, x2: x, y2: bottom},
            style: {stroke: FRAME, lineWidth: 2.5}});
  els.push({type: "rect", z: 101, cursor: "ew-resize", shape: {x: x - 8, y: top - 12, width: 16, height: bottom - top + 12},
            style: {fill: "rgba(0,0,0,0)"}});
  els.push({type: "text", silent: true, z: 102, x: flip ? x - 7 : x + 7, y: top + 3,
            style: {text: frameLabel(), fill: FRAME, font: "bold 11px sans-serif",
                    align: flip ? "right" : "left", verticalAlign: "top", textAlign: flip ? "right" : "left", textVerticalAlign: "top"}});
  c.setOption({graphic: els}, {replaceMerge: ["graphic"]});
}
function drawFrames() {
  for (const id of ["c1", "c2"]) {
    try { drawFrame(id); } catch (err) { console.log(`frame cursor on ${id}: ${err}`); }   // never break the page
  }
}
function updatePlayer() {
  const el = document.getElementById("player");
  el.hidden = !frame.active;
  if (!frame.active) return;
  document.getElementById("frameWho").textContent = `${frame.pid} · ${frame.region}`;
  document.getElementById("playBtn").textContent = frame.playing ? "❚❚ Pause" : "▶ Play";
  const sel = document.getElementById("speed");
  const opts = frame.speeds.map(s => `<option value="${s.days}">${s.label}</option>`).join("");
  if (sel.dataset.opts !== opts) { sel.innerHTML = opts; sel.dataset.opts = opts; }
  if (document.activeElement !== sel) sel.value = String(frame.rate);
}
window.frameCursor = function (f) {
  if (scrub) return;                                   // the reader's hand wins while dragging
  const was = frame;
  frame = f && f.active ? f : {active: false};
  if (frame.active && (!was.active || was.pid !== frame.pid) && subjects.includes(frame.pid) && subjectNow() !== frame.pid) {
    document.getElementById("subject").value = frame.pid;    // follow Review to its patient
    render();
  } else {
    drawFrames();
  }
  updatePlayer();
};
// calls to Slicer while scrubbing: one at a time, the latest position queued
let inflight = false, queued = null;
function callSlicer(code) {
  if (!window.slicerPython) return;
  inflight = true;
  let done = false;
  const finish = () => { if (done) return; done = true; inflight = false;
                         if (queued) { const q = queued; queued = null; callSlicer(q); } };
  try { window.slicerPython.evalPython(code, finish); } catch (err) { window.slicerPython.evalPython(code); }
  setTimeout(finish, 300);                               // in case no answer comes back
}
function sendScrub(day, phase) {
  const code = `slicer.util.getModuleWidget('HaversackSegment').scrubReview(${day.toFixed(2)}, '${phase}', '${esc(frame.pid)}')`;
  if (inflight) { queued = code; return; }
  callSlicer(code);
}
function scrubTo(px, phase) {
  const c = scrub.c, tps = frame.tps;
  let day = c.convertFromPixel({xAxisIndex: 0}, px);
  for (const p of tps) if (Math.abs(c.convertToPixel({xAxisIndex: 0}, p.days) - px) <= 6) { day = p.days; break; }   // snap to a scan
  day = Math.min(Math.max(day, tps[0].days), tps[tps.length - 1].days);
  Object.assign(frame, pairAt(day), {day, playing: false});
  drawFrames(); updatePlayer();
  sendScrub(day, phase);
}
function beginScrub(c, ev) {
  const rect = c.getDom().getBoundingClientRect();
  scrub = {c};
  const at = e => e.clientX - rect.left;
  // pointer events where there are any: ECharts listens to those, and a cancelled pointerdown
  // would stop the mouse events
  const [MOVE, UP] = window.PointerEvent ? ["pointermove", "pointerup"] : ["mousemove", "mouseup"];
  const move = e => { scrubTo(at(e), "move"); e.preventDefault(); };
  const up = e => {
    document.removeEventListener(MOVE, move, true);
    document.removeEventListener(UP, up, true);
    scrubTo(at(e), "end");
    scrub = null;
  };
  document.addEventListener(MOVE, move, true);
  document.addEventListener(UP, up, true);
  scrubTo(at(ev), "start");
}
function attachScrub(id) {
  const c = charts[id];
  if (!c || c.__scrub) return;
  c.__scrub = true;
  c.getZr().on("mousedown", e => {
    if (!showsFrame() || !e.event) return;
    const near = Math.abs(e.offsetX - c.convertToPixel({xAxisIndex: 0}, frame.day)) <= 8;
    const empty = !e.target && c.containPixel({gridIndex: 0}, [e.offsetX, e.offsetY]);
    if (near || empty) beginScrub(c, e.event);
  });
}
document.getElementById("playBtn").addEventListener("click", () => {
  if (!frame.active) return;
  frame.playing = !frame.playing;
  updatePlayer();
  py(`slicer.util.getModuleWidget('HaversackSegment').setReviewPlaying(${frame.playing ? "True" : "False"})`);
});
document.getElementById("speed").addEventListener("change", e =>
  py(`slicer.util.getModuleWidget('HaversackSegment').setReviewSpeed(${+e.target.value})`));
document.addEventListener("keydown", e => {             // space: play / pause
  if (e.key === " " && frame.active && !["SELECT", "INPUT", "BUTTON"].includes(document.activeElement.tagName)) {
    e.preventDefault(); document.getElementById("playBtn").click();
  }
});

function render() {
  const pid = document.getElementById("subject").value;
  subjectChart(pid, document.getElementById("organModel").value, document.getElementById("clinical").value);
  trackChart(pid);
  attachScrub("c1"); attachScrub("c2");
  drawFrames();
}
render(); cohortChart(); agreementChart();
window.addEventListener("resize", () => { Object.values(charts).forEach(c => c.resize()); drawFrames(); });
</script>
</body></html>
"""
