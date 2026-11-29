"""Rigid registration between two CT time points of one patient, from their TotalSegmentator
labels: a Python port of the LNQ-PETCT method (SlicerLive's ``logic/registration`` and
LNQ-PETCT's ``src/bone-align.ts``).

Two kinds of fit, both rigid (nothing is warped, so a node never changes shape to make two
studies agree):

- **Whole-body**: Horn's closed-form quaternion fit to matched organ centroids, weighted by the
  smaller of the two volumes (``procrustes.ts`` ``rigidFit``). About 7-11 mm on a pair: good
  enough to start from, not to compare nodes with.
- **Per structure**: one structure (a vertebra, a rib, the aorta, a kidney) registered to its
  counterpart by matching signed distance maps (``distance-map.ts`` ``registerByDistanceMap``).
  About 1 mm on bones. Bones and vessels move independently of one another, so one transform per
  structure is not an approximation of a global fit; the global fit is a bad approximation of
  these. A node is then mapped with the fit of the structure it sits beside
  (:func:`choose_reference`).

The distance-map fit, as in the original:

- exact Euclidean signed distance maps, negative inside, clamped to +-30 mm;
- the cost is the mean squared difference of the two maps over about 20 000 strided samples of
  the fixed map's +-30 mm band, the moving map sampled trilinearly (edges replicated);
- parameters are a rotation vector and a translation, pivoting on the moving centroid, started
  from the centroid translation;
- compass descent: each of the six parameters tried +step then -step, the first strict
  improvement taken; a sweep without one halves both steps (0.12 rad and three voxels to
  start); at most 60 sweeps, or until the steps are 1e-4 rad and 0.05 mm;
- ``mse_initial`` is the cost at identity, so ``improvement = 1 - mse/mse_initial >= 0.9`` means
  what it meant there.

Deliberately different: each structure is resampled (nearest) onto its own isotropic 1.5 mm grid
in its own study, and the moving map is sampled at physical positions. The original put both
studies on one grid, which needs equal spacings and placed the second grid to the nearest voxel
(up to half a voxel off per axis); CT time points rarely share a spacing. And the whole-body fit
accepts three non-collinear centroids (the original's determinant test refused every coplanar
set).

numpy and scipy only (haversack's environment has both); no Slicer.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np

#: Part of every cached registration's key (track.py): bump it when a change here would change a
#: fit, so the cache of a long-running cohort is recomputed rather than trusted.
VERSION = 2

# -- which structures can be a reference ---------------------------------------------------------

#: What a structure is, as a reference. Not only bones: a node beside the trachea moves with the
#: trachea, not with the nearest vertebra (Tagwa's case), so airways, great vessels and solid
#: organs count too. Tried in order.
CLASS_PATTERNS = [
    ("bone", re.compile(r"^(vertebrae_|rib_|sacrum$|humerus_|femur_|scapula_|clavicula_|hip_|sternum$|skull$"
                        r"|patella|tibia|fibula|costal_cartilages$)")),
    ("airway", re.compile(r"^(trachea$|lung_)")),
    ("vessel", re.compile(r"(aorta$|vena_cava$|_artery_|_vena_|_vein_|_vein$|brachiocephalic_trunk$"
                          r"|atrial_appendage)")),
    ("organ", re.compile(r"^(liver|spleen|kidney_(left|right)$|pancreas|adrenal_gland_|thyroid_gland$"
                         r"|prostate$|heart$|brain$|esophagus$|spinal_cord$|autochthon_|iliopsoas_|gluteus_)")),
]
#: Never a reference, whatever the numbers say: these move or change shape for reasons that have
#: nothing to do with where a node is (peristalsis, filling).
NEVER = re.compile(r"^(small_bowel|colon|duodenum|stomach|urinary_bladder|gallbladder|kidney_cyst_|background)")


def structure_class(name: str):
    if not name or NEVER.match(name):
        return None
    for cls, pattern in CLASS_PATTERNS:
        if pattern.search(name):
            return cls
    return None


# -- geometry ------------------------------------------------------------------------------------


def to_ras(ijk_to_ras, kji) -> np.ndarray:
    """Array indices (k, j, i) -> RAS points."""
    kji = np.asarray(kji, dtype=float).reshape(-1, 3)
    ijk = kji[:, ::-1]
    m = np.asarray(ijk_to_ras, dtype=float)
    return ijk @ m[:3, :3].T + m[:3, 3]


def to_kji(ijk_to_ras, ras) -> np.ndarray:
    """RAS points -> fractional array indices (k, j, i)."""
    m = np.linalg.inv(np.asarray(ijk_to_ras, dtype=float))
    ras = np.asarray(ras, dtype=float).reshape(-1, 3)
    ijk = ras @ m[:3, :3].T + m[:3, 3]
    return ijk[:, ::-1]


def apply(matrix, points) -> np.ndarray:
    m = np.asarray(matrix, dtype=float)
    p = np.asarray(points, dtype=float).reshape(-1, 3)
    return p @ m[:3, :3].T + m[:3, 3]


def invert(matrix) -> np.ndarray:
    return np.linalg.inv(np.asarray(matrix, dtype=float))


def rodrigues(r) -> np.ndarray:
    r = np.asarray(r, dtype=float)
    theta = float(np.linalg.norm(r))
    if theta < 1e-12:
        k = np.array([[0, -r[2], r[1]], [r[2], 0, -r[0]], [-r[1], r[0], 0]])
        return np.eye(3) + k
    k = r / theta
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta) * kx + (1 - math.cos(theta)) * (kx @ kx)


def rotation_deg(matrix) -> float:
    r = np.asarray(matrix, dtype=float)[:3, :3]
    c = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    return math.degrees(math.acos(c))


# -- the whole-body fit (Horn) -------------------------------------------------------------------


def horn_fit(moving, fixed, weights=None):
    """The rigid transform taking ``moving`` points onto ``fixed`` (least squares, weighted):
    Horn's quaternion method. None for fewer than three pairs or collinear points."""
    a = np.asarray(moving, dtype=float).reshape(-1, 3)
    b = np.asarray(fixed, dtype=float).reshape(-1, 3)
    n = len(a)
    if n < 3 or len(b) != n:
        return None
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    W = w.sum()
    if W <= 0:
        return None
    ca, cb = (w[:, None] * a).sum(0) / W, (w[:, None] * b).sum(0) / W
    da, db = a - ca, b - cb
    cov = (w[:, None, None] * da[:, :, None] * da[:, None, :]).sum(0)
    spread = np.sort(np.linalg.eigvalsh(cov))[::-1]
    # Collinear (or coincident) points leave the rotation about their line undetermined: refuse
    # when the spread has fewer than two dimensions. (procrustes.ts tests the determinant, which
    # also refuses every coplanar set - three centroids always are - though Horn's method is
    # well defined for them.)
    if spread[0] <= 0 or spread[1] < 1e-9 * spread[0]:
        return None
    S = (w[:, None, None] * da[:, :, None] * db[:, None, :]).sum(0)
    sxx, sxy, sxz = S[0]
    syx, syy, syz = S[1]
    szx, szy, szz = S[2]
    N = np.array([[sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
                  [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
                  [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
                  [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz]])
    vals, vecs = np.linalg.eigh(N)
    q0, qx, qy, qz = vecs[:, int(np.argmax(vals))]
    R = np.array([[q0*q0 + qx*qx - qy*qy - qz*qz, 2*(qx*qy - q0*qz), 2*(qx*qz + q0*qy)],
                  [2*(qy*qx + q0*qz), q0*q0 - qx*qx + qy*qy - qz*qz, 2*(qy*qz - q0*qx)],
                  [2*(qz*qx - q0*qy), 2*(qz*qy + q0*qx), q0*q0 - qx*qx - qy*qy + qz*qz]])
    t = cb - R @ ca
    m = np.eye(4)
    m[:3, :3], m[:3, 3] = R, t
    d = np.linalg.norm(apply(m, a) - b, axis=1)
    return {"matrix": m.tolist(), "rms_mm": float(math.sqrt((w * d * d).sum() / W)),
            "rotation_deg": float(2 * math.degrees(math.acos(min(1.0, abs(q0))))),
            "translation_mm": t.tolist(), "n": n, "residuals_mm": d.tolist()}


# -- the per-structure fit (signed distance maps) ------------------------------------------------


def sdf(mask, spacing) -> np.ndarray:
    """Exact signed distance in mm, negative inside: inside, the distance to the nearest
    background voxel centre; outside, to the nearest mask voxel centre (as SlicerLive's
    ``signedDistanceMap``)."""
    from scipy import ndimage
    mask = np.asarray(mask, dtype=bool)
    inside = ndimage.distance_transform_edt(mask, sampling=spacing)
    outside = ndimage.distance_transform_edt(~mask, sampling=spacing)
    return np.where(mask, -inside, outside)


class IsoMask:
    """One structure on an isotropic grid whose axes are R, A, S: array index (k, j, i) is the
    RAS point ``origin + iso * (i, j, k)``."""

    def __init__(self, mask, origin, iso):
        self.mask = np.asarray(mask, dtype=bool)
        self.origin = np.asarray(origin, dtype=float)
        self.iso = float(iso)

    def ras(self, kji) -> np.ndarray:
        return self.origin + self.iso * np.asarray(kji, dtype=float)[:, ::-1]

    def index(self, ras) -> np.ndarray:
        return ((np.asarray(ras, dtype=float) - self.origin) / self.iso)[:, ::-1]

    def centroid(self) -> np.ndarray:
        return self.ras(np.argwhere(self.mask)).mean(0)


def iso_mask(labels, ijk_to_ras, label, bbox, *, iso=1.5, pad_mm=36.0):
    """Structure ``label`` (its array bounding box ``bbox``, slices) resampled - nearest - onto an
    isotropic RAS grid covering its extent plus ``pad_mm``. None if it is not there."""
    from scipy import ndimage
    if bbox is None:
        return None
    sub = labels[bbox] == label
    if not sub.any():
        return None
    off = np.array([s.start for s in bbox], dtype=float)
    corners = np.array([[k, j, i] for k in (0, sub.shape[0] - 1) for j in (0, sub.shape[1] - 1)
                        for i in (0, sub.shape[2] - 1)], dtype=float) + off
    ras = to_ras(ijk_to_ras, corners)
    lo, hi = ras.min(0) - pad_mm, ras.max(0) + pad_mm
    n = np.maximum(np.ceil((hi - lo) / iso).astype(int) + 1, 4)
    k, j, i = np.meshgrid(np.arange(n[2]), np.arange(n[1]), np.arange(n[0]), indexing="ij")
    pts = lo + iso * np.stack([i.ravel(), j.ravel(), k.ravel()], axis=1)
    src = to_kji(ijk_to_ras, pts) - off
    vals = ndimage.map_coordinates(sub.astype(np.uint8), src.T, order=0, mode="constant", cval=0)
    return IsoMask(vals.reshape(n[2], n[1], n[0]).astype(bool), lo, iso)


def fit_masks(fixed: IsoMask, moving: IsoMask, *, clamp_mm=30.0, samples=20000, max_iterations=60,
              rot_step=0.12, t_step=None) -> dict:
    """The rigid transform (RAS, moving -> fixed) that best matches the two structures' signed
    distance maps. See the module docstring for the method."""
    from scipy import ndimage
    t0 = time.perf_counter()
    if not fixed.mask.any() or not moving.mask.any():
        raise ValueError("an empty mask")
    df = np.clip(sdf(fixed.mask, (fixed.iso,) * 3), -clamp_mm, clamp_mm)
    dm = np.clip(sdf(moving.mask, (moving.iso,) * 3), -clamp_mm, clamp_mm)
    stride = max(1, int(round((df.size / samples) ** (1 / 3))))
    sub = df[::stride, ::stride, ::stride]
    sel = np.abs(sub) < clamp_mm
    idx = np.argwhere(sel) * stride
    pts = fixed.ras(idx)
    vals = sub[sel]
    if len(vals) == 0:
        raise ValueError("no samples in the fixed band")
    cf, cm = fixed.centroid(), moving.centroid()

    def cost(p):
        R = rodrigues(p[:3])
        xm = cm + (pts - p[3:] - cm) @ R               # R^T (x - t - c_m), as rows
        got = ndimage.map_coordinates(dm, moving.index(xm).T, order=1, mode="nearest")
        return float(np.mean((vals - got) ** 2))

    mse_initial = cost(np.zeros(6))
    p = np.concatenate([np.zeros(3), cf - cm])
    best = cost(p)
    rs, ts = rot_step, (t_step if t_step is not None else 3 * moving.iso)
    iterations = 0
    for iterations in range(1, max_iterations + 1):
        improved = False
        for axis in range(6):
            step = rs if axis < 3 else ts
            for sign in (1.0, -1.0):
                q = p.copy()
                q[axis] += sign * step
                c = cost(q)
                if c < best:
                    p, best, improved = q, c, True
                    break
        if not improved:
            rs, ts = rs / 2, ts / 2
            if rs <= 1e-4 and ts <= 0.05:
                break
    R = rodrigues(p[:3])
    m = np.eye(4)
    m[:3, :3] = R
    m[:3, 3] = cm + p[3:] - R @ cm
    return {"matrix": m.tolist(), "rotation_deg": float(math.degrees(np.linalg.norm(p[:3]))),
            "translation_mm": p[3:].tolist(), "rms_mm": float(math.sqrt(best)), "mse": best,
            "mse_initial": mse_initial,
            "improvement": float(1 - best / mse_initial) if mse_initial > 0 else 0.0,
            "samples": int(len(vals)), "iterations": iterations,
            "seconds": round(time.perf_counter() - t0, 3)}


# -- the structures of one study -----------------------------------------------------------------


def label_boxes(labels, ijk_to_ras, names: dict, *, samples_per_label=64, seed=0) -> dict:
    """Per structure (by name): its label, voxel count, mL, RAS centroid and extent, a fixed
    sample of its voxels (what "nearest" is measured to), and its array bounding box."""
    from scipy import ndimage
    labels = np.asarray(labels)
    m = np.asarray(ijk_to_ras, dtype=float)
    voxel_ml = abs(np.linalg.det(m[:3, :3])) / 1000.0
    objects = ndimage.find_objects(labels)
    rng = np.random.default_rng(seed)
    out = {}
    for value, name in sorted(names.items()):
        value = int(value)
        if value <= 0 or value > len(objects) or objects[value - 1] is None:
            continue
        bbox = objects[value - 1]
        idx = np.argwhere(labels[bbox] == value) + np.array([s.start for s in bbox])
        if len(idx) == 0:
            continue
        ras = to_ras(m, idx)
        pick = rng.choice(len(ras), size=min(samples_per_label, len(ras)), replace=False)
        out[name] = {"label": value, "voxels": int(len(idx)), "ml": float(len(idx) * voxel_ml),
                     "center": ras.mean(0).tolist(), "size": (ras.max(0) - ras.min(0)).tolist(),
                     "samples": ras[np.sort(pick)].tolist(), "bbox": bbox}
    return out


def candidates(fixed_boxes: dict, moving_boxes: dict, *, min_ml=4.0, min_extent_ratio=0.85, exclude=()) -> list:
    """The structures in both studies that can be a reference, each scored on whether it is the
    same piece of anatomy in both: ``extent_ratio`` is the worst per-axis ratio of the two
    extents (a bone the field of view cuts off differently has a low one, and its fit partly
    matches the scanner's framing). Truncated ones are kept, marked untrusted."""
    out = []
    for name, f in fixed_boxes.items():
        cls = structure_class(name)
        if cls is None or name in exclude or name not in moving_boxes:
            continue
        m = moving_boxes[name]
        if f["ml"] < min_ml or m["ml"] < min_ml:
            continue
        ratio = 1.0
        for a, b in zip(f["size"], m["size"]):
            hi = max(a, b)
            if hi > 0:
                ratio = min(ratio, min(a, b) / hi)
        out.append({"name": name, "cls": cls, "extent_ratio": ratio,
                    "volume_ratio": min(f["ml"], m["ml"]) / max(f["ml"], m["ml"]),
                    "trusted": ratio >= min_extent_ratio,
                    "fixed_samples": f["samples"], "moving_samples": m["samples"]})
    return out


def nearest_distance(point, samples) -> float:
    s = np.asarray(samples, dtype=float)
    return float(np.sqrt(((s - np.asarray(point, dtype=float)) ** 2).sum(1).min()))


def sample_index(cands: list, side: str = "fixed"):
    """Every candidate's sampled voxels (in the ``side`` study) in one array, so that
    ``nearest_distances`` can measure a point against all of them at once, fast enough to follow
    a mouse: ``(names, points, starts)``."""
    key = "fixed_samples" if side == "fixed" else "moving_samples"
    names, chunks = [], []
    for c in cands:
        pts = np.asarray(c.get(key) or [], dtype=float).reshape(-1, 3)
        if len(pts):
            names.append(c["name"])
            chunks.append(pts)
    if not chunks:
        return [], np.zeros((0, 3)), np.zeros(0, dtype=int)
    starts = np.cumsum([0] + [len(c) for c in chunks[:-1]]).astype(int)
    return names, np.concatenate(chunks), starts


def nearest_distances(point, index) -> dict:
    """``{name: mm}``, how close each candidate's own voxels come to ``point`` (``nearest_distance``
    for all of them at once, from a ``sample_index``)."""
    names, pts, starts = index
    if not names:
        return {}
    d2 = ((pts - np.asarray(point, dtype=float)) ** 2).sum(1)
    return dict(zip(names, np.sqrt(np.minimum.reduceat(d2, starts)).tolist()))


def choose_reference(point, side: str, cands: list, fits: dict, *, min_improvement=0.9, tries=6,
                     distances: dict | None = None):
    """The structure to map a point with, as bone-align's ``nearest``: the ``tries`` structures
    whose voxels come closest to ``point`` (in the ``side`` study, "fixed" or "moving"); trusted
    ones first, the first whose fit converged wins. A trusted structure a little further away
    beats a truncated one underfoot. If none converged, the best one that came closest; None when
    nothing was fitted at all. Returns ``(name, fit, distance_mm)``. ``distances`` (from
    ``nearest_distances``) saves measuring them again."""
    key = "fixed_samples" if side == "fixed" else "moving_samples"
    if distances is None:
        distances = {c["name"]: nearest_distance(point, c[key]) for c in cands if c.get(key)}
    near = sorted((c for c in cands if c["name"] in distances), key=lambda c: distances[c["name"]])[:tries]
    for trusted in (True, False):
        for c in near:
            if c["trusted"] != trusted:
                continue
            f = fits.get(c["name"])
            if f and f.get("improvement", 0) >= min_improvement:
                return c["name"], f, distances[c["name"]]
    best = None
    for c in near:
        f = fits.get(c["name"])
        if f and (best is None or f["improvement"] > best[1]["improvement"]):
            best = (c["name"], f, distances[c["name"]])
    return best if best else (None, None, None)


# -- one pair of studies -------------------------------------------------------------------------


def _fit_task(args):
    name, fixed, moving, opts = args
    try:
        return name, fit_masks(fixed, moving, **opts), None
    except Exception as exc:                               # one structure failing is reported
        return name, None, str(exc)


def register_pair(fixed, moving, params: dict, *, workers=1, progress=None) -> dict:
    """Every fit between two studies. ``fixed`` / ``moving`` are ``(labels, ijk_to_ras, names)``
    of the anatomy model's output; the result has the whole-body fit (``global``), the scored
    candidate structures, and one distance-map fit per candidate (``structures``), all RAS,
    moving -> fixed."""
    f_labels, f_affine, f_names = fixed
    m_labels, m_affine, m_names = moving
    fb = label_boxes(f_labels, f_affine, f_names)
    mb = label_boxes(m_labels, m_affine, m_names)
    exclude = set(params.get("exclude_references") or [])

    wanted = [n for n in params.get("global_structures") or [] if n in fb and n in mb]
    if len(wanted) < 3:                                    # a short field of view: whatever is shared
        wanted = [n for n in fb if n in mb and structure_class(n) and n not in exclude]
    weights = [min(fb[n]["ml"], mb[n]["ml"]) for n in wanted]
    glob = horn_fit([mb[n]["center"] for n in wanted], [fb[n]["center"] for n in wanted], weights)
    if glob:
        glob["structures"] = wanted

    cands = candidates(fb, mb, min_ml=params.get("min_structure_ml", 4.0),
                       min_extent_ratio=params.get("min_extent_ratio", 0.85), exclude=exclude)
    iso, pad = params.get("iso_mm", 1.5), params.get("pad_mm", 36.0)
    opts = {"clamp_mm": params.get("clamp_mm", 30.0), "samples": params.get("samples", 20000),
            "max_iterations": params.get("max_iterations", 60)}

    def tasks():
        for c in cands:
            n = c["name"]
            fm = iso_mask(f_labels, f_affine, fb[n]["label"], fb[n]["bbox"], iso=iso, pad_mm=pad)
            mm = iso_mask(m_labels, m_affine, mb[n]["label"], mb[n]["bbox"], iso=iso, pad_mm=pad)
            if fm is not None and mm is not None:
                yield n, fm, mm, opts

    fits, problems = {}, {}
    total = max(1, len(cands))
    if workers and workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for k, (name, fit, err) in enumerate(pool.map(_fit_task, tasks(), chunksize=1)):
                (fits.__setitem__(name, fit) if fit else problems.__setitem__(name, err))
                if progress:
                    progress((k + 1) / total, name)
    else:
        for k, t in enumerate(tasks()):
            name, fit, err = _fit_task(t)
            (fits.__setitem__(name, fit) if fit else problems.__setitem__(name, err))
            if progress:
                progress((k + 1) / total, name)
    by_name = {c["name"]: c for c in cands}
    structures = {}
    for name, fit in fits.items():
        c = by_name[name]
        structures[name] = {**fit, "cls": c["cls"], "trusted": c["trusted"],
                            "extent_ratio": c["extent_ratio"], "volume_ratio": c["volume_ratio"]}
    return {"global": glob, "candidates": cands, "structures": structures, "problems": problems}
