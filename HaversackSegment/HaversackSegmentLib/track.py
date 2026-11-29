"""Follow each lymph node of one patient through every time point.

Runs in haversack's environment as a background step, once a patient's tracking series are
segmented, analyzed and measured (and again whenever a new time point arrives):

    <env>/bin/python track.py <out> <PatientID> [--workers 8] --json-progress

Nodes are tracked region by region (the profile's ``tracking_regions``: chest for mediastinal and
axillary nodes, abdomen for abdominopelvic and inguinal ones), each in ``tracking/<region>/``,
because a study is often split into region series and no one series shows every node.

1. **Time points.** Per region, one series per exam day (``batch.region_choice``: the one
   showing most of the region's landmark anatomy, then the thinnest, from any of that day's
   studies), in date order; the first is the baseline, T0. The landmarks' volumes per series come from the anatomy model's labels
   and are kept in ``tracking/landmarks.json``.
2. **Registration** (register.py) of every later time point onto T0, from the anatomy model's
   labels: a whole-body organ-centroid fit, and a distance-map fit of every structure the two
   studies share. Cached in ``tracking/reg_T<k>_to_T0.json``, keyed by the two series, their
   label files and the parameters, so a new time point costs one new pair.
3. **Nodes into T0's frame.** Every node (``nodes.csv``: Segment Statistics' centroid and
   oriented bounding box, per node of ``nodes-<category>.seg.nrrd``) is mapped with the fit of the
   structure it sits beside (``register.choose_reference``), or the whole-body fit when none fits.
4. **Matching**, time point by time point in T0's frame. A track's last position is compared with
   the next time point's nodes; the cost is the centroid distance over a gate
   (``max(gate_min_mm, gate_diameter_factor x the larger OBB diameter)``), less the OBBs' overlap
   (intersection over union, so the small nodes inside a large mass's box do not compete with
   what is left of the mass), plus a penalty for a different LNQ category (axillary and inguinal
   nodes get confused). The assignment is Hungarian, where leaving a track unmatched or starting
   a new one costs ``unmatched_cost`` (0.5) each, so a pair is matched only when it beats both.
   Then: an unclaimed node mostly inside a track's box is a **split** of it; an unmatched track
   mostly inside a claimed node has **merged** into that node's track (``merged_into``; its own
   volume there is 0, so nothing is counted twice, and it keeps its last position); a track still
   unmatched has **resolved** there (it keeps its position, so it can come back); a node still
   unclaimed starts a **new** track. Sequential and deterministic, so appending a later time point
   never renumbers the earlier tracks.

Writes, per region, ``tracking/<region>/timepoints.json``, ``tracks.json`` (what the Review tab
reads, with each row's transform) and ``tracks.csv`` (one row per track and time point), and
``tracking/regions.json`` for the patient. Progress lines are ``track> {json}`` on stderr.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

try:
    from . import analyze, batch, register
except ImportError:                              # run as a script (even with python -I)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import analyze
    import batch
    import register

JSON_PROGRESS_PREFIX = "track> "
IDENTITY = np.eye(4).tolist()


# -- what the batch produced for one patient -----------------------------------------------------


def patient_series(out, patient_id) -> list:
    """``(series folder, state)`` of the patient's series, in study-date order."""
    root = batch.subject_dir(out, patient_id)
    found = []
    for path in sorted(root.glob("*/*/series.json")):
        st = batch.read_json(path)
        if st and st.get("eligible"):
            found.append((path.parent, st))
    found.sort(key=lambda x: (x[1]["series"].get("study_date") or "", x[1]["series"].get("study_time") or "",
                              x[1]["series"].get("study_uid") or ""))
    return found


def anatomy_task(state, sdir, profile):
    return next((t for t in profile.get("anatomy_models") or [] if batch.model_done(state, sdir, t)), None)


def ready(state, sdir, profile) -> bool:
    return (anatomy_task(state, sdir, profile) is not None and (sdir / "nodes.csv").is_file()
            and (sdir / "analysis.json").is_file())


def landmark_volumes(out, patient_id, series, profile, *, workers=1, emit=lambda *a, **kw: None) -> dict:
    """``{series uid: {structure: mL}}`` from each series' anatomy labels, for choosing the
    tracking series. Cached in ``tracking/landmarks.json`` by the label file's signature."""
    tdir = batch.tracking_dir(out, patient_id)
    path = tdir / "landmarks.json"
    cache = batch.read_json(path) or {}
    todo, result = [], {}
    for sdir, st in series:
        task = anatomy_task(st, sdir, profile)
        if task is None:
            continue
        f = sdir / batch.task_file(task)
        key = json.loads(json.dumps(batch.file_signature([f])))
        uid = st["series"]["series_uid"]
        hit = cache.get(uid)
        if hit and hit.get("key") == key:
            result[uid] = hit["ml"]
        else:
            todo.append((uid, str(f), key))
    if todo:
        from concurrent.futures import ProcessPoolExecutor
        emit("progress", stage="landmarks", fraction=0.0, detail=f"{len(todo)} series")
        with ProcessPoolExecutor(max_workers=max(1, min(workers, len(todo)))) as pool:
            for n, ((uid, _f, key), ml) in enumerate(zip(todo, pool.map(structure_volumes, [t[1] for t in todo]))):
                cache[uid] = {"key": key, "ml": ml}
                result[uid] = ml
                emit("progress", stage="landmarks", fraction=(n + 1) / len(todo), detail=f"{n + 1}/{len(todo)} series")
        batch.write_json(path, cache)
    return result


def structure_volumes(path) -> dict:
    """``{structure name: mL}`` of one label file."""
    labels, aff, names, _img = analyze.read_seg(path)
    voxel_ml = abs(float(np.linalg.det(aff[:3, :3]))) / 1000.0
    counts = np.bincount(labels.ravel(), minlength=max(names, default=0) + 1)
    return {name: round(float(counts[v]) * voxel_ml, 2) for v, name in names.items() if v < len(counts) and counts[v]}


def timepoints(out, patient_id, profile, region=None, landmarks=None, series=None) -> list:
    """The patient's time points in one region: per study its tracking series, if it is ready."""
    series = series if series is not None else patient_series(out, patient_id)
    region = region or batch.tracking_regions(profile)[0]
    landmarks = landmarks or {}
    cfg = profile.get("tracking_series") or {}
    choice = batch.region_choice([dict(st["series"], eligible=True,
                                       landmarks_ml=landmarks.get(st["series"]["series_uid"]))
                                  for _sdir, st in series],
                                 region, profile.get("series_rule") or {},
                                 min_coverage=cfg.get("min_coverage", 0.5), tolerance=cfg.get("coverage_tolerance", 0.1))
    first = min((st["series"].get("study_date") or "" for _sdir, st in series if st["series"].get("study_date")),
                default="")                              # the patient's baseline, whatever the region
    tps = []
    for sdir, st in series:
        s = st["series"]
        if choice.get(batch.visit_key(s)) != s["series_uid"] or not ready(st, sdir, profile):
            continue
        tps.append({"k": len(tps), "region": region["id"], "study_uid": s["study_uid"], "study_date": s.get("study_date"),
                    "days": batch.days_between(first, s.get("study_date") or ""),
                    "accession": s.get("accession"), "series_uid": s["series_uid"],
                    "series_number": s.get("series_number"), "series_description": s.get("series_description"),
                    "slice_thickness": s.get("slice_thickness"),
                    "series_dir": str(sdir.relative_to(out)), "anatomy_model": anatomy_task(st, sdir, profile)})
    return tps


# -- nodes ---------------------------------------------------------------------------------------


def _vec(row, key, suffixes=("r", "a", "s")):
    try:
        return np.array([float(row[f"{key}_{s}"]) for s in suffixes])
    except (KeyError, TypeError, ValueError):
        return None


def read_nodes(sdir) -> list:
    """The nodes of one series, from Segment Statistics (``nodes.csv``): id, category, model, mL,
    centroid and oriented bounding box in the series' own RAS."""
    analysis = batch.read_json(Path(sdir) / "analysis.json") or {}
    meta = {n["node_id"]: n for n in analysis.get("nodes") or []}
    nodes = []
    for r in batch.read_csv(Path(sdir) / "nodes.csv"):
        c = _vec(r, "centroid_ras")
        if c is None:
            continue
        try:
            ml = float(r["volume_cm3"]) if r.get("volume_cm3") else float(r.get("volume_mm3") or 0) / 1000.0
        except ValueError:
            ml = 0.0
        origin = _vec(r, "obb_origin_ras")
        diam = _vec(r, "obb_diameter_mm", ("0", "1", "2"))
        dirs = [_vec(r, f"obb_direction_ras_{a}") for a in "xyz"]
        if origin is None or diam is None or any(d is None for d in dirs):
            side = max(1.0, (6 * ml * 1000 / np.pi) ** (1 / 3))      # the equivalent sphere's diameter
            dirs = [np.eye(3)[i] for i in range(3)]
            origin, diam = c - side / 2, np.array([side] * 3)
        m = meta.get(r.get("node_id"), {})
        nodes.append({"id": r.get("node_id"), "segment": r.get("segment") or m.get("segment"),
                      "category": r.get("category") or m.get("category"), "model": r.get("model") or m.get("model"),
                      "adjacent": r.get("adjacent") or m.get("adjacent"), "ml": ml, "centroid": c,
                      "obb": (origin, np.stack(dirs, axis=1), diam)})
    return nodes


def map_obb(matrix, obb):
    origin, dirs, diam = obb
    m = np.asarray(matrix, dtype=float)
    return register.apply(m, origin)[0], m[:3, :3] @ dirs, diam


def lattice(obb, n=8) -> np.ndarray:
    origin, dirs, diam = obb
    u = (np.arange(n) + 0.5) / n
    g = np.stack(np.meshgrid(u, u, u, indexing="ij"), axis=-1).reshape(-1, 3) * diam
    return origin + g @ dirs.T


def inside_fraction(points, obb, tol=0.5) -> float:
    origin, dirs, diam = obb
    local = (points - origin) @ dirs
    return float(np.mean(np.all((local >= -tol) & (local <= diam + tol), axis=1)))


def box_iou(a, b, n=8) -> tuple:
    """``(intersection over union, containment)`` of two boxes, from the fractions of each one's
    lattice inside the other. Unlike the symmetric fraction, a small box inside a large one
    scores its share of the large one's volume, not one half."""
    ab, ba = inside_fraction(lattice(a, n), b), inside_fraction(lattice(b, n), a)
    va, vb = float(np.prod(a[2])), float(np.prod(b[2]))
    inter = (ab * va + ba * vb) / 2
    union = va + vb - inter
    return (inter / union if union > 0 else 0.0), max(ab, ba)


# -- registration, cached ------------------------------------------------------------------------


def registration(out, tdir, tps, k, profile, *, workers=1, emit=lambda *a, **kw: None) -> dict:
    """Time point k onto T0: every fit, from the cache (``tdir/reg_T<k>_to_T0.json``) when nothing
    it depends on has changed."""
    params = profile.get("registration") or {}
    t0, tk = tps[0], tps[k]
    f_path = Path(out) / t0["series_dir"] / batch.task_file(t0["anatomy_model"])
    m_path = Path(out) / tk["series_dir"] / batch.task_file(tk["anatomy_model"])
    key = {"fixed": t0["series_uid"], "moving": tk["series_uid"],
           "fixed_file": batch.file_signature([f_path]), "moving_file": batch.file_signature([m_path]),
           "params": params, "version": register.VERSION}
    path = Path(tdir) / f"reg_T{k}_to_T0.json"
    old = batch.read_json(path)
    if old and old.get("key") == json.loads(json.dumps(key)):
        return old
    f_labels, f_aff, f_names, _ = analyze.read_seg(f_path)
    m_labels, m_aff, m_names, _ = analyze.read_seg(m_path)
    t = time.time()
    res = register.register_pair((f_labels, f_aff, f_names), (m_labels, m_aff, m_names), params,
                                 workers=workers,
                                 progress=lambda f, name: emit("progress", stage="register", part=k,
                                                               fraction=f, detail=f"T{k}: {name}"))
    res["key"] = key
    res["seconds"] = round(time.time() - t, 1)
    batch.write_json(path, res)
    return res


def transform_for(point, side, reg, params):
    """``(matrix tk -> T0, reference name, rms)`` for a point: its nearest structure that fitted,
    else the whole-body fit."""
    if reg is None:
        return np.eye(4), "identity", 0.0
    name, fit, _d = register.choose_reference(point, side, reg.get("candidates") or [], reg.get("structures") or {},
                                             min_improvement=params.get("min_improvement", 0.9),
                                             tries=params.get("tries", 6))
    if fit is not None:
        return np.array(fit["matrix"]), name, fit["rms_mm"]
    g = reg.get("global")
    if g:
        return np.array(g["matrix"]), "whole body", g["rms_mm"]
    return np.eye(4), "identity", None


# -- matching ------------------------------------------------------------------------------------


def match(track_boxes, nodes, params) -> tuple:
    """Assign this time point's nodes to tracks. ``track_boxes``: ``[(track index, centroid, obb,
    category)]`` in T0's frame; ``nodes``: with ``c0`` / ``obb0`` in T0's frame. Returns
    ``(assigned {node index: (track index, distance, overlap)}, splits {node: track},
    merges {track: node})``."""
    from scipy.optimize import linear_sum_assignment
    gate_min = params.get("gate_min_mm", 15.0)
    factor = params.get("gate_diameter_factor", 0.75)
    penalty = params.get("category_penalty", 0.5)
    w = params.get("overlap_weight", 1.0)
    lat = params.get("obb_lattice", 8)
    split_at = params.get("split_overlap", 0.3)
    leave = params.get("unmatched_cost", 0.5)    # for a track left unmatched, and for a node left new
    nt, nn = len(track_boxes), len(nodes)
    BIG = 1e6
    cost = np.full((nt, nn), BIG)
    info = {}
    for a, (_ti, c, obb, cat) in enumerate(track_boxes):
        for b, n in enumerate(nodes):
            dist = float(np.linalg.norm(c - n["c0"]))
            gate = max(gate_min, factor * max(float(np.max(obb[2])), float(np.max(n["obb0"][2]))))
            iou, contain = box_iou(obb, n["obb0"], lat) if dist < 2 * gate else (0.0, 0.0)
            info[(a, b)] = (dist, iou, contain)
            if dist > gate and iou == 0:
                continue
            cost[a, b] = dist / gate - w * iou + (penalty if n["category"] != cat else 0.0)
    assigned = {}
    if nt and nn:
        # every track may stay unmatched and every node may start a new track (at ``leave`` each),
        # so no pair is forced: without that, a far node only a large mass's gate reaches would
        # take the mass's track, and the rest of the mass would go to some small node's track
        full = np.full((nt + nn, nn + nt), BIG)
        full[:nt, :nn] = cost
        full[np.arange(nt), nn + np.arange(nt)] = leave
        full[nt + np.arange(nn), np.arange(nn)] = leave
        full[nt:, nn:] = 0.0
        rows, cols = linear_sum_assignment(full)
        for a, b in zip(rows, cols):
            if a < nt and b < nn and cost[a, b] < BIG:
                assigned[int(b)] = (track_boxes[a][0], info[(a, b)][0], info[(a, b)][1])
    claimed_tracks = {v[0] for v in assigned.values()}
    splits, merges = {}, {}
    for b in range(nn):
        if b in assigned:
            continue
        best = max(((info[(a, b)][2], a) for a in range(nt)), default=(0, None))
        if best[1] is not None and best[0] >= split_at and track_boxes[best[1]][0] in claimed_tracks:
            splits[b] = track_boxes[best[1]][0]
    for a, (ti, *_rest) in enumerate(track_boxes):
        if ti in claimed_tracks:
            continue
        best = max(((info[(a, b)][2], b) for b in assigned), default=(0, None))
        if best[1] is not None and best[0] >= split_at:
            merges[ti] = best[1]
    return assigned, splits, merges


def build_tracks(tps, nodes_by_k, regs, profile, prefix="N") -> list:
    """Every track of the patient in one region (see the module docstring), numbered
    ``<prefix>001``, ``<prefix>002``, ... from the largest baseline node."""
    params_r = profile.get("registration") or {}
    params_m = profile.get("matching") or {}
    tracks = []

    def new_track(k, node):
        tracks.append({"id": None, "created_at": k, "category": node["category"], "model": node["model"],
                       "adjacent": node.get("adjacent"), "segment": node.get("segment"), "points": [],
                       "_last": (node["c0"], node["obb0"])})
        return len(tracks) - 1

    def point(k, status, nodes, M, ref, rms, dist=None, ovl=None, predicted=None):
        p = {"k": k, "status": status, "nodes": [n["id"] for n in nodes],
             "ml": round(sum(n["ml"] for n in nodes), 4),
             "matrix": np.asarray(M).tolist(), "reference": ref,
             "reference_rms_mm": None if rms is None else round(float(rms), 3)}
        if nodes:
            big = max(nodes, key=lambda n: n["ml"])
            p["centroid_native"] = big["centroid"].tolist()
            p["centroid_t0"] = big["c0"].tolist()
            p["obb_native"] = [big["obb"][0].tolist(), big["obb"][1].tolist(), big["obb"][2].tolist()]
        if predicted is not None:
            p["centroid_native"], p["centroid_t0"] = predicted[0].tolist(), predicted[1].tolist()
        if dist is not None:
            p["match_mm"] = round(dist, 2)
        if ovl is not None:
            p["overlap"] = round(ovl, 3)
        return p

    for k, tp in enumerate(tps):
        reg = regs.get(k)
        nodes = nodes_by_k.get(k) or []
        for n in nodes:                                   # into T0's frame
            M, ref, rms = transform_for(n["centroid"], "moving", reg, params_r) if k else (np.eye(4), "identity", 0.0)
            n["M"], n["ref"], n["rms"] = M, ref, rms
            n["c0"] = register.apply(M, n["centroid"])[0]
            n["obb0"] = map_obb(M, n["obb"])
        if k == 0:
            for n in sorted(nodes, key=lambda n: -n["ml"]):
                t = new_track(0, n)
                tracks[t]["points"].append(point(0, "baseline", [n], np.eye(4), "identity", 0.0))
            continue
        boxes = [(i, t["_last"][0], t["_last"][1], t["category"]) for i, t in enumerate(tracks)]
        assigned, splits, merges = match(boxes, nodes, params_m)
        members = {}
        for b, (ti, dist, ovl) in assigned.items():
            members.setdefault(ti, {"nodes": [], "dist": dist, "ovl": ovl, "status": "matched"})["nodes"].append(nodes[b])
        for b, ti in splits.items():
            members[ti]["nodes"].append(nodes[b])
            members[ti]["status"] = "split"
        for ti, b in merges.items():
            members[ti] = {"nodes": [nodes[b]], "dist": float(np.linalg.norm(tracks[ti]["_last"][0] - nodes[b]["c0"])),
                           "ovl": None, "status": "merged", "into": assigned[b][0]}
        for ti, t in enumerate(tracks):
            if t["created_at"] >= k:
                continue
            mem = members.get(ti)
            if mem and mem["status"] == "merged":
                # its volume is the absorbing track's now: none of its own (so it is not counted
                # twice), and it keeps its own last position, so it can be found again if it
                # separates, and does not take on the large node's gate
                big = mem["nodes"][0]
                p = point(k, "merged", mem["nodes"], big["M"], big["ref"], big["rms"], mem["dist"])
                p["ml"], p["_into"] = 0.0, mem["into"]
                t["points"].append(p)
            elif mem:
                big = max(mem["nodes"], key=lambda n: n["ml"])
                t["points"].append(point(k, mem["status"], mem["nodes"], big["M"], big["ref"], big["rms"],
                                         mem["dist"], mem["ovl"]))
                t["_last"] = (big["c0"], big["obb0"])
            else:                                         # resolved: where it would be now
                c0 = t["_last"][0]
                M, ref, rms = transform_for(c0, "fixed", reg, params_r)
                native = register.apply(np.linalg.inv(M), c0)[0]
                t["points"].append(point(k, "resolved", [], M, ref, rms, predicted=(native, c0)))
        claimed = set(assigned) | set(splits) | set(merges.values())
        for b in sorted((b for b in range(len(nodes)) if b not in claimed), key=lambda b: -nodes[b]["ml"]):
            n = nodes[b]
            t = new_track(k, n)
            tracks[t]["points"].append(point(k, "new", [n], n["M"], n["ref"], n["rms"]))
    for i, t in enumerate(tracks):
        t["id"] = f"{prefix}{i + 1:03d}"
        t.pop("_last", None)
    for t in tracks:
        for p in t["points"]:
            if "_into" in p:
                p["merged_into"] = tracks[p.pop("_into")]["id"]
        first, last = t["points"][0]["ml"], t["points"][-1]["ml"]
        t["first_ml"], t["last_ml"] = first, last
        t["max_ml"] = max(p["ml"] for p in t["points"])
        t["pct_change"] = round(100.0 * (last - first) / first, 1) if first else None
        t["statuses"] = "".join({"baseline": "●", "matched": "●", "split": "⑂", "merged": "⋈",
                                 "resolved": "○", "new": "+"}[p["status"]] for p in t["points"])
        seg = t.get("segment") or t["category"]
        t["name"] = seg if t["created_at"] == 0 else f"{seg} (new at T{t['created_at']})"
    return tracks


# -- one patient ---------------------------------------------------------------------------------


def track_patient(out, patient_id, profile, *, workers=1, emit=lambda *a, **kw: None) -> dict:
    """Every region of one patient: ``{"patient_id", "regions": {region id: its result}}``."""
    out = Path(out)
    tdir = batch.tracking_dir(out, patient_id)
    tdir.mkdir(parents=True, exist_ok=True)
    for old in ["timepoints.json", "tracks.json", "tracks.csv", *[p.name for p in tdir.glob("reg_T*_to_T0.json")]]:
        (tdir / old).unlink(missing_ok=True)         # from before tracking went region by region
    series = patient_series(out, patient_id)
    landmarks = landmark_volumes(out, patient_id, series, profile, workers=workers, emit=emit)
    results = {}
    for region in batch.tracking_regions(profile):
        results[region["id"]] = track_region(out, patient_id, profile, region, series, landmarks,
                                             workers=workers, emit=emit)
    summary = {"schema": batch.SCHEMA, "when": batch.now_iso(), "patient_id": patient_id,
               "regions": {r: {"timepoints": len(v["timepoints"]), "tracks": len(v["tracks"]),
                               "series": [tp["series_description"] for tp in v["timepoints"]]}
                           for r, v in results.items()}}
    batch.write_json(tdir / "regions.json", summary)
    return {"patient_id": patient_id, "regions": results}


def track_region(out, patient_id, profile, region, series, landmarks, *, workers=1,
                 emit=lambda *a, **kw: None) -> dict:
    """One region of one patient: its time points, registrations, nodes and tracks."""
    rid = region["id"]
    cats = set(region.get("categories") or [])
    tps = timepoints(out, patient_id, profile, region, landmarks, series)
    tdir = batch.tracking_dir(out, patient_id, rid)
    tdir.mkdir(parents=True, exist_ok=True)
    for tp in tps:
        tp["patient_id"] = patient_id
    batch.write_json(tdir / "timepoints.json", {"patient_id": patient_id, "region": rid, "timepoints": tps})
    keep = {f"reg_T{k}_to_T0.json" for k in range(1, len(tps))}
    for p in tdir.glob("reg_T*_to_T0.json"):
        if p.name not in keep:
            p.unlink()
    regs = {}
    for k in range(1, len(tps)):
        emit("progress", stage="register", part=k, n_parts=len(tps) - 1, fraction=0.0, detail=f"{rid}: T{k} onto T0")
        regs[k] = registration(out, tdir, tps, k, profile, workers=workers, emit=emit)
    nodes_by_k = {k: [n for n in read_nodes(out / tp["series_dir"]) if n["category"] in cats]
                  for k, tp in enumerate(tps)}
    emit("progress", stage="match", fraction=1.0, detail=f"{rid}: {sum(len(v) for v in nodes_by_k.values())} nodes")
    tracks = build_tracks(tps, nodes_by_k, regs, profile, prefix=rid[:1].upper())
    summary = {k: {"global_rms_mm": (r.get("global") or {}).get("rms_mm"),
                   "structures": len(r.get("structures") or {}),
                   "converged": sum(1 for f in (r.get("structures") or {}).values()
                                    if f.get("improvement", 0) >= (profile.get("registration") or {}).get("min_improvement", 0.9))}
               for k, r in regs.items()}
    result = {"schema": batch.SCHEMA, "when": batch.now_iso(), "patient_id": patient_id, "region": rid,
              "categories": sorted(cats), "timepoints": tps, "registrations": summary, "tracks": tracks}
    batch.write_json(tdir / "tracks.json", result)
    rows = []
    for t in tracks:
        for p in t["points"]:
            tp = tps[p["k"]]
            row = {"patient_id": patient_id, "region": rid, "track_id": t["id"], "name": t["name"],
                   "category": t["category"], "model": t["model"], "adjacent": t["adjacent"], "k": p["k"],
                   "study_date": tp["study_date"], "days_from_baseline": tp["days"], "accession": tp["accession"],
                   "series_uid": tp["series_uid"], "series_description": tp["series_description"],
                   "status": p["status"], "nodes": " ".join(p["nodes"]), "ml": p["ml"],
                   "reference": p["reference"], "reference_rms_mm": p["reference_rms_mm"],
                   "match_mm": p.get("match_mm", ""), "overlap": p.get("overlap", ""),
                   "merged_into": p.get("merged_into", "")}
            for key in ("centroid_native", "centroid_t0"):
                for s_, v in zip("ras", p.get(key) or []):
                    row[f"{key}_{s_}"] = round(v, 2)
            rows.append(row)
    batch.write_csv(tdir / "tracks.csv", rows, ["patient_id", "region", "track_id"])
    return result


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("out")
    ap.add_argument("patient_id")
    ap.add_argument("--profile", default=str(batch.PROFILE))
    ap.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    ap.add_argument("--json-progress", action="store_true")
    args = ap.parse_args(argv)

    def emit(event, **fields):
        if args.json_progress:
            print(JSON_PROGRESS_PREFIX + json.dumps({"event": event, **fields}), file=sys.stderr, flush=True)

    t0 = time.time()
    try:
        result = track_patient(args.out, args.patient_id, batch.load_profile(args.profile),
                               workers=args.workers, emit=emit)
    except Exception as exc:
        emit("error", message=str(exc))
        print(f"track: {exc}", file=sys.stderr)
        return 1
    regions = result["regions"]
    emit("done", regions={r: {"timepoints": len(v["timepoints"]), "tracks": len(v["tracks"])} for r, v in regions.items()},
         seconds=round(time.time() - t0, 1))
    print(batch.tracking_dir(args.out, args.patient_id) / "regions.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
