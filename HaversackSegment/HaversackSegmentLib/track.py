"""Follow each lymph node of one patient through every time point.

Runs in haversack's environment as a background step, once a patient's tracking series are
segmented, analyzed and measured (and again whenever a new time point arrives):

    <env>/bin/python track.py <out> <PatientID> [--workers 8] --json-progress

1. **Time points.** One series per study (``batch.tracking_choice``: the thinnest eligible
   axial), ordered by study date; the first is the baseline, T0.
2. **Registration** (register.py) of every later time point onto T0, from the anatomy model's
   labels: a whole-body organ-centroid fit, and a distance-map fit of every structure the two
   studies share. Cached in ``tracking/reg_T<k>_to_T0.json``, keyed by the two series, their
   label files and the parameters, so a new time point costs one new pair.
3. **Nodes into T0's frame.** Every node (``nodes.csv``: Segment Statistics' centroid and
   oriented bounding box, per node of ``nodes-<category>.seg.nrrd``) is mapped with the fit of the
   structure it sits beside (``register.choose_reference``), or the whole-body fit when none fits.
4. **Matching**, time point by time point in T0's frame. A track's last position is compared with
   the next time point's nodes; the cost is the centroid distance over a gate
   (``max(gate_min_mm, gate_diameter_factor x the larger OBB diameter)``), less the OBBs' overlap,
   plus a penalty for a different LNQ category (axillary and inguinal nodes get confused). The
   assignment is Hungarian. Then: an unclaimed node mostly inside a track's box is a **split**
   of it; an unmatched track mostly inside a claimed node has **merged**; a track still
   unmatched has **resolved** there (it keeps its position, so it can come back); a node still
   unclaimed starts a **new** track. Sequential and deterministic, so appending a later time point
   never renumbers the earlier tracks.

Writes ``tracking/timepoints.json``, ``tracks.json`` (what the Review tab reads, with each row's
transform) and ``tracks.csv`` (one row per track and time point). Progress lines are
``track> {json}`` on stderr.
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


def timepoints(out, patient_id, profile) -> list:
    """The patient's time points: per study its tracking series, if it is ready."""
    series = patient_series(out, patient_id)
    choice = batch.tracking_choice([dict(st["series"], eligible=True) for _sdir, st in series],
                                   profile.get("series_rule") or {})
    tps, base = [], None
    for sdir, st in series:
        s = st["series"]
        if choice.get(s["study_uid"]) != s["series_uid"] or not ready(st, sdir, profile):
            continue
        base = base or s.get("study_date")
        tps.append({"k": len(tps), "study_uid": s["study_uid"], "study_date": s.get("study_date"),
                    "days": batch.days_between(base, s.get("study_date") or ""),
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


def overlap(a, b, n=8) -> tuple:
    """``(symmetric, containment)``: the mean and the larger of the two fractions of one box's
    lattice that lies inside the other."""
    ab, ba = inside_fraction(lattice(a, n), b), inside_fraction(lattice(b, n), a)
    return (ab + ba) / 2, max(ab, ba)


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
    nt, nn = len(track_boxes), len(nodes)
    BIG = 1e6
    cost = np.full((nt, nn), BIG)
    info = {}
    for a, (_ti, c, obb, cat) in enumerate(track_boxes):
        for b, n in enumerate(nodes):
            dist = float(np.linalg.norm(c - n["c0"]))
            gate = max(gate_min, factor * max(float(np.max(obb[2])), float(np.max(n["obb0"][2]))))
            sym, contain = overlap(obb, n["obb0"], lat) if dist < 2 * gate else (0.0, 0.0)
            info[(a, b)] = (dist, sym, contain)
            if dist > gate and sym == 0:
                continue
            cost[a, b] = dist / gate - w * sym + (penalty if n["category"] != cat else 0.0)
    assigned = {}
    if nt and nn:
        rows, cols = linear_sum_assignment(cost)
        for a, b in zip(rows, cols):
            if cost[a, b] < BIG:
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


def build_tracks(tps, nodes_by_k, regs, profile) -> list:
    """Every track of the patient (see the module docstring)."""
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
                           "ovl": None, "status": "merged"}
        for ti, t in enumerate(tracks):
            if t["created_at"] >= k:
                continue
            mem = members.get(ti)
            if mem:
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
        t["id"] = f"N{i + 1:03d}"
        t.pop("_last", None)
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
    out = Path(out)
    tps = timepoints(out, patient_id, profile)
    tdir = batch.tracking_dir(out, patient_id)
    for tp in tps:
        tp["patient_id"] = patient_id
    batch.write_json(tdir / "timepoints.json", {"patient_id": patient_id, "timepoints": tps})
    regs = {}
    for k in range(1, len(tps)):
        emit("progress", stage="register", part=k, n_parts=len(tps) - 1, fraction=0.0, detail=f"T{k} onto T0")
        regs[k] = registration(out, tdir, tps, k, profile, workers=workers, emit=emit)
    nodes_by_k = {k: read_nodes(out / tp["series_dir"]) for k, tp in enumerate(tps)}
    emit("progress", stage="match", fraction=1.0, detail=f"{sum(len(v) for v in nodes_by_k.values())} nodes")
    tracks = build_tracks(tps, nodes_by_k, regs, profile)
    summary = {k: {"global_rms_mm": (r.get("global") or {}).get("rms_mm"),
                   "structures": len(r.get("structures") or {}),
                   "converged": sum(1 for f in (r.get("structures") or {}).values()
                                    if f.get("improvement", 0) >= (profile.get("registration") or {}).get("min_improvement", 0.9))}
               for k, r in regs.items()}
    result = {"schema": batch.SCHEMA, "when": batch.now_iso(), "patient_id": patient_id,
              "timepoints": tps, "registrations": summary, "tracks": tracks}
    batch.write_json(tdir / "tracks.json", result)
    rows = []
    for t in tracks:
        for p in t["points"]:
            tp = tps[p["k"]]
            row = {"patient_id": patient_id, "track_id": t["id"], "name": t["name"], "category": t["category"],
                   "model": t["model"], "adjacent": t["adjacent"], "k": p["k"], "study_date": tp["study_date"],
                   "days_from_baseline": tp["days"], "accession": tp["accession"], "series_uid": tp["series_uid"],
                   "status": p["status"], "nodes": " ".join(p["nodes"]), "ml": p["ml"],
                   "reference": p["reference"], "reference_rms_mm": p["reference_rms_mm"],
                   "match_mm": p.get("match_mm", ""), "overlap": p.get("overlap", "")}
            for key in ("centroid_native", "centroid_t0"):
                for s, v in zip("ras", p.get(key) or []):
                    row[f"{key}_{s}"] = round(v, 2)
            rows.append(row)
    batch.write_csv(tdir / "tracks.csv", rows, ["patient_id", "track_id"])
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
    emit("done", timepoints=len(result["timepoints"]), tracks=len(result["tracks"]),
         seconds=round(time.time() - t0, 1))
    print(batch.tracking_dir(args.out, args.patient_id) / "tracks.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
