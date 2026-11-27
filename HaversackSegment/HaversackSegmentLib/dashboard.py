"""The batch's dashboard: one self-contained HTML page, shown in a Slicer web widget.

Built from the summaries (``summary_series.csv``, ``summary_tracks.csv``, ``agreement.csv``)
with ECharts inlined from ``Resources/echarts.min.js``, so nothing is fetched from anywhere and
the page's data (patient IDs, dates, accession numbers) never leaves the machine.

- **A subject over time**: node volume per LNQ category and in total, liver and spleen for a
  chosen organ model on a second axis, and a chosen clinical column (iwCLL SPD, % change, ...)
  on a third. Tracking series are lines; the study's other series (thin or 5 mm) are points
  beside them. A click loads that series in Slicer.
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
    organ_tasks = [m["task"] for m in batch.organ_models(profile)]
    clin = sorted({k for r in series for k in r if k.startswith("clin_")
                   and sum(1 for x in series if _num(x.get(k)) is not None) >= 2})
    rows = []
    for r in series:
        row = {k: r.get(k) for k in ("patient_id", "study_date", "accession", "series_number", "series_description",
                                     "slice_thickness", "series_folder")}
        row["days"] = _num(r.get("days_from_baseline"))
        row["tracking"] = r.get("tracking") == "1"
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
        key = (r["patient_id"], r["track_id"])
        t = tr.setdefault(key, {"patient_id": r["patient_id"], "track_id": r["track_id"], "name": r.get("name"),
                                "category": r.get("category"), "points": []})
        t["points"].append({"k": int(r.get("k") or 0), "days": _num(r.get("days_from_baseline")),
                            "ml": _num(r.get("ml")) or 0.0, "status": r.get("status")})
    pairs = {}
    for a in agreement:
        d = _num(a.get("dice"))
        if d is not None:
            pairs.setdefault((a["organ"], a["model_a"], a["model_b"]), []).append(d)
    return {"generated": batch.now_iso(), "categories": cats,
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
  :root { --bg:#ffffff; --fg:#1f2328; --muted:#636c76; --line:#d0d7de; --panel:#f6f8fa; }
  @media (prefers-color-scheme: dark) { :root { --bg:#1e1e1e; --fg:#e6e6e6; --muted:#a0a0a0; --line:#3a3a3a; --panel:#262626; } }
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
</style></head>
<body>
<header>
  <h1>LNQ-CLL batch</h1><span class="muted" id="meta"></span>
  <label>Subject <select id="subject"></select></label>
  <label>Organ model <select id="organModel"></select></label>
  <label>Clinical <select id="clinical"></select></label>
</header>
<main>
  <section><h2>Subject over time <span class="muted">· click a point to load that series</span></h2><div id="c1" class="chart"></div></section>
  <section><h2>The subject's nodes <span class="muted">· click to review the node</span></h2><div id="c2" class="chart"></div></section>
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
  `${subjects.length} subjects · ${D.series.length} series · ${new Set(D.tracks.map(t => t.patient_id + t.track_id)).size} node tracks · ${D.generated}`;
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
  const track = rows.filter(r => r.tracking);
  const other = rows.filter(r => !r.tracking);
  const series = [];
  for (const c of D.categories) {
    series.push({name: c, type: "line", yAxisIndex: 0, symbolSize: 7, color: D.colors[c],
                 data: track.map(r => ({value: [r.days, r.cats[c]], row: r}))});
    series.push({name: c, type: "scatter", yAxisIndex: 0, symbol: "diamond", symbolSize: 6, color: D.colors[c],
                 itemStyle: {opacity: 0.5}, data: other.map(r => ({value: [r.days, r.cats[c]], row: r}))});
  }
  series.push({name: "total nodes", type: "line", yAxisIndex: 0, lineStyle: {width: 3}, color: dark ? "#ddd" : "#333",
               data: track.map(r => ({value: [r.days, r.total], row: r}))});
  for (const o of D.organs) {
    series.push({name: o, type: "line", yAxisIndex: 1, lineStyle: {type: "dashed"},
                 data: track.map(r => ({value: [r.days, (r.organs[organTask] || {})[o]], row: r}))});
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
    tooltip: {trigger: "item", formatter: p => `${p.seriesName}<br>T${p.data.k} day ${p.value[0]}: ${(+p.value[1]).toFixed(2)} mL (${p.data.status})`},
    legend: {type: "scroll", top: 0},
    grid: {left: 56, right: 20, top: 70, bottom: 40},
    xAxis: {type: "value", name: "days from baseline", nameLocation: "middle", nameGap: 26},
    yAxis: {type: "value", name: "node mL"},
    series: ts.map(t => ({name: `${t.track_id} ${t.name}`, type: "line", color: D.colors[t.category],
      symbol: "circle", symbolSize: 6, lineStyle: {opacity: 0.8},
      data: t.points.map(p => ({value: [p.days, p.ml], k: p.k, status: p.status, track: t.track_id}))}))}, true);
  c.off("click");
  c.on("click", p => py(`slicer.util.getModuleWidget('HaversackSegment').openReview('${esc(pid)}', '${esc(p.data.track)}', ${p.data.k})`));
}

function cohortChart() {
  const series = subjects.map(pid => {
    const rows = D.series.filter(r => r.patient_id === pid && r.tracking && r.total !== null).sort((a, b) => a.days - b.days);
    const base = rows.length ? rows[0].total : null;
    return {name: pid, type: "line", symbolSize: 5, lineStyle: {width: 1.5, opacity: 0.7},
            data: base ? rows.map(r => [r.days, 100 * r.total / base]) : []};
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

function render() {
  const pid = document.getElementById("subject").value;
  subjectChart(pid, document.getElementById("organModel").value, document.getElementById("clinical").value);
  trackChart(pid);
}
render(); cohortChart(); agreementChart();
window.addEventListener("resize", () => Object.values(charts).forEach(c => c.resize()));
</script>
</body></html>
"""
