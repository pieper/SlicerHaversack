"""The Review tab: one patient's lymph nodes, node by node, through their time points.

- **The track table** lists what ``track.py`` found for one region of the patient (chest or
  abdomen, ``tracking/<region>/tracks.json``; each region is tracked on its own series), largest
  first:
  each node's name (category, number, the structure beside it), the model that found it, its
  volume at the first and last time point and at its largest, the change, and a status strip per
  time point (● found, ○ resolved, + new, ⑂ split, ⋈ merged).
- **Timeline**: one row per time point (ticked in the list), each with axial, sagittal, coronal and
  3D views of that study. Every row sits under a rigid transform onto the baseline - the fit of the
  structure beside the selected node at that time point - so the rows line up around the node.
  Each row is centred on its own match (or, where the node resolved, where it would be), at one
  common zoom: the largest extent across rows plus a margin (30 %), so growth and shrinkage show
  as a change of size. The 3D views frame the same box and show the reference structure.
- **Animate**: the standard 4-up, cross-fading from each time point to the next (background =
  T<k>, foreground = T<k+1>, the opacity ramped by a timer, the node outlines fading with it).

All the data is local: the batch folder's ``ct.nrrd`` and ``nodes-<category>.seg.nrrd`` files.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import qt
import slicer
import vtk

from . import batch

LAYOUT_ID = 18741                      # the timeline layout's id (any unused number)
FOUR_UP = 3                            # vtkMRMLLayoutNode.SlicerLayoutFourUpView
TAG = "HaversackReview"                # attribute on every node the review loads
SORT_ROLE = qt.Qt.UserRole + 1
KEY_ROLE = qt.Qt.UserRole + 2
ORIENTATIONS = (("Ax", "Axial"), ("Sag", "Sagittal"), ("Cor", "Coronal"))
TIMELINE_GROUP = 1                     # the timeline's view group (the 4-up's views are in group 0)


# ------------------------------------------------------------------------------------------------
# layout
# ------------------------------------------------------------------------------------------------


def timeline_layout_xml(rows) -> str:
    """One row per time point: ``rows`` are ``(k, label)``; views ``T<k>Ax/Sag/Cor`` and ``T<k>3D``.
    Every row is in one view group, so the rows can be linked (``hot_link``): each row is aligned
    on T0, so the same position in every row is the same place in the patient."""
    colors = ["#E6194B", "#3CB44B", "#4363D8", "#F58231", "#911EB4", "#42D4F4", "#F032E6", "#BFEF45",
              "#469990", "#9A6324"]
    parts = ['<layout type="vertical">']
    for k, label in rows:
        color = colors[k % len(colors)]
        parts.append(' <item><layout type="horizontal">')
        for short, orientation in ORIENTATIONS:
            parts.append(f'  <item><view class="vtkMRMLSliceNode" singletontag="T{k}{short}">'
                         f'<property name="orientation" action="default">{orientation}</property>'
                         f'<property name="viewlabel" action="default">T{k}</property>'
                         f'<property name="viewcolor" action="default">{color}</property>'
                         f'<property name="viewgroup" action="default">{TIMELINE_GROUP}</property></view></item>')
        parts.append(f'  <item><view class="vtkMRMLViewNode" singletontag="T{k}3D" type="secondary">'
                     f'<property name="viewlabel" action="default">{label}</property>'
                     f'<property name="viewcolor" action="default">{color}</property>'
                     f'<property name="viewgroup" action="default">{TIMELINE_GROUP}</property></view></item>')
        parts.append(" </layout></item>")
    parts.append("</layout>")
    return "\n".join(parts)


def set_layout(layout_id, xml=None):
    lm = slicer.app.layoutManager()
    node = lm.layoutLogic().GetLayoutNode()
    if xml is not None:
        if node.IsLayoutDescription(layout_id):
            node.SetLayoutDescription(layout_id, xml)
        else:
            node.AddLayoutDescription(layout_id, xml)
    lm.setLayout(layout_id)
    slicer.app.processEvents()


def hot_link(slice_names=(), three_d_widgets=(), group=None):
    """Link and hot-link slice views: scrolling, panning or zooming one moves the others while
    the mouse moves, and Shift moves every view's crosshair. 3D views' cameras are linked too.
    ``group`` also sets the views' view group (the layout's ``default`` properties only apply to
    views it creates, not to views made by an earlier layout)."""
    lm = slicer.app.layoutManager()
    for name in slice_names:
        w = lm.sliceWidget(name)
        if w is None:
            continue
        if group is not None:
            w.mrmlSliceNode().SetViewGroup(group)
        comp = w.mrmlSliceCompositeNode()
        comp.SetLinkedControl(1)
        comp.SetHotLinkedControl(1)
    for w in three_d_widgets:
        if w is None:
            continue
        vn = w.mrmlViewNode()
        if group is not None:
            vn.SetViewGroup(group)
        vn.SetLinkedControl(1)


def three_d_widget(tag):
    lm = slicer.app.layoutManager()
    for i in range(lm.threeDViewCount):
        w = lm.threeDWidget(i)
        if w.mrmlViewNode().GetLayoutName() == tag:
            return w
    return None


def fit_slice(slice_node, center, half):
    """Centre a slice view on ``center`` (RAS) and zoom to show ``half`` (dR, dA, dS) half-extents,
    keeping the viewport's aspect."""
    slice_node.JumpSliceByCentering(*center)
    o = slice_node.GetOrientation() if hasattr(slice_node, "GetOrientation") else slice_node.GetOrientationString()
    dr, da, ds = half
    want = {"Axial": (2 * dr, 2 * da), "Coronal": (2 * dr, 2 * ds), "Sagittal": (2 * da, 2 * ds)}.get(o, (2 * dr, 2 * da))
    dims = slice_node.GetDimensions()
    aspect = float(dims[1]) / float(dims[0]) if dims[0] else 1.0
    w = max(want[0], want[1] / aspect if aspect else want[1])
    slice_node.SetFieldOfView(w, w * aspect, slice_node.GetFieldOfView()[2])


def frame_3d(widget, center, half):
    """Aim a 3D view at ``center`` from the anterior, close enough that the box of half-extents
    ``half`` fills it."""
    if widget is None:
        return
    view = widget.threeDView()
    vn = view.mrmlViewNode()
    vn.SetBoxVisible(False)
    vn.SetAxisLabelsVisible(False)
    cam = view.cameraNode() if hasattr(view, "cameraNode") else slicer.modules.cameras.logic().GetViewActiveCameraNode(vn)
    if cam is None:
        return
    radius = math.sqrt(sum(h * h for h in half))
    angle = math.radians(cam.GetViewAngle() or 30.0)
    dist = radius / math.sin(angle / 2)
    cam.SetFocalPoint(*center)
    cam.SetPosition(center[0], center[1] + dist, center[2])
    cam.SetViewUp(0.0, 0.0, 1.0)
    cam.ResetClippingRange()


def matrix4(m) -> vtk.vtkMatrix4x4:
    v = vtk.vtkMatrix4x4()
    for r in range(4):
        for c in range(4):
            v.SetElement(r, c, float(m[r][c]))
    return v


# ------------------------------------------------------------------------------------------------
# one patient in the scene
# ------------------------------------------------------------------------------------------------


def patients(out) -> list:
    """Patients' tracked regions: ``[(patient id, region, n timepoints, n tracks)]``."""
    found = []
    root = Path(out) / "subjects"
    for p in sorted(root.glob("*/tracking/*/tracks.json")) if root.is_dir() else []:
        t = batch.read_json(p) or {}
        found.append((t.get("patient_id") or p.parent.parent.parent.name, t.get("region") or p.parent.name,
                      len(t.get("timepoints") or []), len(t.get("tracks") or [])))
    return found


class Row:
    """One time point in the scene: its CT, its node segmentations, the reference structure (for
    3D), and the transform that puts it in the baseline's frame."""

    def __init__(self, out, tp, categories=None):
        self.tp, self.k = tp, tp["k"]
        sdir = Path(out) / tp["series_dir"]
        label = f"T{self.k} {tp.get('study_date') or ''}"
        self.transform = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLLinearTransformNode", f"{label} to T0")
        self.transform.SetAttribute(TAG, "1")
        self.volume = slicer.util.loadVolume(str(sdir / "ct.nrrd"), {"show": False})
        self.volume.SetName(f"{label} CT")
        self.volume.SetAttribute(TAG, "1")
        dn = self.volume.GetDisplayNode()
        dn.SetAutoWindowLevel(False)
        dn.SetWindowLevel(400, 40)                   # soft tissue
        self.volume.SetAndObserveTransformNodeID(self.transform.GetID())
        self.nodes = {}                              # category -> segmentation node
        for cat in sorted(p.name[len("nodes-"):-len(".seg.nrrd")] for p in sdir.glob("nodes-*.seg.nrrd")):
            if categories and cat not in categories:     # another region's nodes
                continue
            seg = slicer.util.loadSegmentation(str(sdir / batch.nodes_file(cat)))
            seg.SetName(f"{label} {cat} nodes")
            seg.SetAttribute(TAG, "1")
            seg.SetAndObserveTransformNodeID(self.transform.GetID())
            seg.CreateClosedSurfaceRepresentation()
            self.nodes[cat] = seg
        self.anatomy = None
        anat = sdir / batch.task_file(tp.get("anatomy_model") or "")
        if tp.get("anatomy_model") and anat.is_file():
            self.anatomy = slicer.util.loadSegmentation(str(anat))
            self.anatomy.SetName(f"{label} anatomy")
            self.anatomy.SetAttribute(TAG, "1")
            # only the source the reference is copied from: never shown, so neither transformed
            # nor in any view (each would cost every realignment a pipeline update per segment)
            self.anatomy.GetDisplayNode().SetVisibility(False)
            self.anatomy.GetDisplayNode().SetViewNodeIDs(["HaversackReviewNoView"])
        self.context = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", f"{label} reference")
        self.context.SetAttribute(TAG, "1")
        self.context.CreateDefaultDisplayNodes()
        self.context.SetAndObserveTransformNodeID(self.transform.GetID())
        self.reference = None

    def segmentations(self):
        return list(self.nodes.values()) + [self.context]

    def show_in(self, view_ids):
        for seg in self.segmentations():
            d = seg.GetDisplayNode()
            d.SetViewNodeIDs(list(view_ids))
            d.SetVisibility(True)
            d.SetOpacity(1.0)                        # the cross-fade may have dimmed it

    def hide(self):
        for seg in self.segmentations():
            seg.GetDisplayNode().SetVisibility(False)

    def highlight(self, node_ids, base=1.0):
        """The track's nodes opaque, every other node faint."""
        for seg in self.nodes.values():
            d = seg.GetDisplayNode()
            s = seg.GetSegmentation()
            for i in range(s.GetNumberOfSegments()):
                sid = s.GetNthSegmentID(i)
                on = sid in node_ids
                d.SetSegmentOpacity2DFill(sid, (0.5 if on else 0.05) * base)
                d.SetSegmentOpacity2DOutline(sid, (1.0 if on else 0.3) * base)
                d.SetSegmentOpacity3D(sid, (1.0 if on else 0.15) * base)

    def set_reference(self, name):
        """Show the reference structure (a copy of that one segment, so only it gets a surface)."""
        if name == self.reference or self.anatomy is None:
            return
        self.reference = name
        target = self.context.GetSegmentation()
        target.RemoveAllSegments()
        src = self.anatomy.GetSegmentation()
        sid = next((src.GetNthSegmentID(i) for i in range(src.GetNumberOfSegments())
                    if src.GetNthSegment(i).GetName() == name), None)
        if sid is None:
            return
        target.CopySegmentFromSegmentation(src, sid)
        self.context.CreateClosedSurfaceRepresentation()
        d = self.context.GetDisplayNode()
        d.SetOpacity2DFill(0.0)
        d.SetOpacity2DOutline(0.6)
        d.SetOpacity3D(0.15)

    def set_matrix(self, m):
        self.transform.SetMatrixTransformToParent(matrix4(m))


class Review:
    """A patient's rows and the selected track; the timeline and the animation."""

    def __init__(self, out, patient_id, region, log=print):
        self.out, self.patient_id, self.region, self.log = Path(out), patient_id, region, log
        self.tdir = batch.tracking_dir(out, patient_id, region)
        self.data = batch.read_json(self.tdir / "tracks.json") or {}
        self.tps = self.data.get("timepoints") or []
        self.tracks = {t["id"]: t for t in self.data.get("tracks") or []}
        self.rows = {}
        self.track = None
        self.margin = 0.3
        self.mode = "timeline"
        self._regs = {}
        self._index = {}                             # k -> register.sample_index of row k's structures
        self.fade = CrossFade(self)

    # -- loading --

    def load(self, ks, progress=lambda text: None):
        clear_scene()
        self.rows = {}
        for tp in self.tps:
            if tp["k"] in ks:
                progress(f"loading T{tp['k']} ({tp.get('study_date')})…")
                self.rows[tp["k"]] = Row(self.out, tp, self.data.get("categories"))
                slicer.app.processEvents()
        from . import register
        for k in self.rows:                      # Local align's first press, ready in advance
            if k and k not in self._index:
                self._index[k] = register.sample_index(self.registration(k).get("candidates") or [], "fixed")

    def close(self):
        self.fade.stop()
        clear_scene()
        self.rows = {}

    # -- geometry --

    def registration(self, k):
        if k not in self._regs:
            self._regs[k] = batch.read_json(self.tdir / f"reg_T{k}_to_T0.json") or {}
        return self._regs[k]

    def placement(self, track, k):
        """``(matrix Tk -> T0, centre in T0's frame, node ids, reference name)`` for row k."""
        point = next((p for p in track["points"] if p["k"] == k), None)
        if point is not None:
            ref = point.get("reference")
            if ref == "identity":                    # the baseline: show what later rows align on
                ref = next((p.get("reference") for p in track["points"]
                            if p.get("reference") not in (None, "identity", "whole body")), ref)
            return point["matrix"], point.get("centroid_t0"), point["nodes"], ref
        # before the track began: where its first position falls in this study
        first = track["points"][0]
        c0 = first.get("centroid_t0")
        if k == 0 or c0 is None:
            return np.eye(4).tolist(), c0, [], "identity"
        from . import register
        reg = self.registration(k)
        name, fit, _d = register.choose_reference(c0, "fixed", reg.get("candidates") or [], reg.get("structures") or {})
        if fit is not None:
            return fit["matrix"], c0, [], name
        g = reg.get("global") or {}
        return g.get("matrix") or np.eye(4).tolist(), c0, [], "whole body"

    def track_box(self, track):
        """``(centre, half-extents (R, A, S))`` that frame every row of the track in T0's frame.

        The rows are linked, so they share one centre: the median of the track's positions,
        which the planes then cut through in most rows even when a mass shrinks to a residual
        node off its centre. The half-extents reach every corner of every box from there, plus
        the margin, at one zoom for all rows."""
        if track is None:
            return None, [60.0, 60.0, 60.0]
        cs = [p["centroid_t0"] for p in track["points"] if p.get("centroid_t0") and p["status"] != "merged"]
        cs = cs or [p["centroid_t0"] for p in track["points"] if p.get("centroid_t0")]
        if not cs:
            return None, [60.0, 60.0, 60.0]
        center = np.median(np.array(cs, float), axis=0)
        half = np.full(3, 10.0)
        for p in track["points"]:
            obb = p.get("obb_native")
            if not obb:
                continue
            origin, dirs, diam = np.array(obb[0]), np.array(obb[1]), np.array(obb[2])
            corners = np.array([origin + dirs @ (diam * np.array(b)) for b in
                                [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]])
            m = np.array(p["matrix"])
            c = corners @ m[:3, :3].T + m[:3, 3]
            half = np.maximum(half, np.abs(c - center).max(0))
        return center.tolist(), (half * (1 + self.margin)).tolist()

    # -- showing a track --

    def show(self, track_id):
        self.track = self.tracks.get(track_id)
        if self.track is None:
            return
        if self.mode == "animate":
            self.fade.place()
            return
        self.timeline()

    def timeline(self):
        self.mode = "timeline"
        self.fade.stop()
        ks = sorted(self.rows)
        if not ks:
            return
        # the layout first (it makes the rows' views), then everything else with one render at
        # the end, not one per change (6 s -> 0.7 s for six rows)
        set_layout(LAYOUT_ID, timeline_layout_xml([(k, f"T{k} {self.rows[k].tp.get('study_date') or ''}") for k in ks]))
        with slicer.util.RenderBlocker():
            self._timeline(ks)

    def _timeline(self, ks):
        lm = slicer.app.layoutManager()
        track = self.track
        center, half = self.track_box(track)
        hot_link([f"T{k}{short}" for k in ks for short, _o in ORIENTATIONS],
                 [three_d_widget(f"T{k}3D") for k in ks], group=TIMELINE_GROUP)
        for k in ks:
            row = self.rows[k]
            ids = []
            for short, _o in ORIENTATIONS:
                w = lm.sliceWidget(f"T{k}{short}")
                if w is None:
                    continue
                comp = w.mrmlSliceCompositeNode()
                comp.SetBackgroundVolumeID(row.volume.GetID())
                comp.SetForegroundVolumeID("")
                comp.SetLabelVolumeID("")
                ids.append(w.mrmlSliceNode().GetID())
            w3 = three_d_widget(f"T{k}3D")
            if w3 is not None:
                ids.append(w3.mrmlViewNode().GetID())
            row.show_in(ids)
            if track is None:
                continue
            m, _c0, node_ids, ref = self.placement(track, k)
            row.set_matrix(m)
            row.highlight(set(node_ids))
            row.set_reference(ref)
            if center is None:
                continue
            for short, _o in ORIENTATIONS:
                w = lm.sliceWidget(f"T{k}{short}")
                if w is not None:
                    fit_slice(w.mrmlSliceNode(), center, half)
            frame_3d(w3, center, half)
            if w3 is not None:
                annotate_3d(w3, self.row_text(k, f"aligned on {ref}" if ref else ""))

    def row_text(self, k, aligned=""):
        """The corner text of row k's 3D view: the track's volume there, and what the row is
        aligned on."""
        row = self.rows[k]
        lines = []
        if self.track is not None:
            point = next((p for p in self.track["points"] if p["k"] == k), None)
            lines += [self.track["name"], f"T{k} {row.tp.get('study_date') or ''}: "
                      + (f"{point['ml']:.2f} mL ({point['status']})" if point else "not yet seen")]
        else:
            lines.append(f"T{k} {row.tp.get('study_date') or ''}")
        if aligned:
            lines.append(aligned)
        return "\n".join(lines)

    # -- local alignment (the drag tool) --

    def local_fit(self, k, at):
        """``(structure, matrix Tk -> T0, rms mm)`` that align row k on the anatomy at ``at`` (a
        point in T0's frame), chosen as the LNQ PET/CT viewer's Local align chooses: the
        structures whose own voxels come nearest, trusted ones first, the first whose fit
        converged. T0 is the identity; with no structure fitted, the whole-body fit."""
        if k == 0:
            return "baseline", np.eye(4).tolist(), None
        from . import register
        reg = self.registration(k)
        if k not in self._index:
            self._index[k] = register.sample_index(reg.get("candidates") or [], "fixed")
        params = (reg.get("key") or {}).get("params") or {}
        name, fit, _d = register.choose_reference(
            at, "fixed", reg.get("candidates") or [], reg.get("structures") or {},
            min_improvement=params.get("min_improvement", 0.9), tries=params.get("tries", 6),
            distances=register.nearest_distances(at, self._index[k]))
        if fit is not None:
            return name, fit["matrix"], fit.get("rms_mm")
        g = reg.get("global") or {}
        if g.get("matrix"):
            return "whole body", g["matrix"], g.get("rms_mm")
        return "none", np.eye(4).tolist(), None

    def hide_references(self):
        """While a drag realigns the rows, their reference outlines would only lag behind (and
        moving them costs more than moving the CT): hidden until ``show_alignment``."""
        with slicer.util.RenderBlocker():
            for row in self.rows.values():
                row.context.GetDisplayNode().SetVisibility(False)

    def show_alignment(self, used):
        """After a drag: each row shows the structure it was aligned on (an outline in 2D, a faint
        surface in 3D) and says so. ``used`` is ``{k: (structure, rms)}``."""
        names = [n for k, (n, _r) in used.items() if k != 0 and n not in ("whole body", "none")]
        common = max(set(names), key=names.count) if names else None
        with slicer.util.RenderBlocker():
            self._show_alignment(used, common)

    def _show_alignment(self, used, common):
        for k, (name, rms) in used.items():
            row = self.rows.get(k)
            if row is None:
                continue
            ref = common if k == 0 else (name if name not in ("whole body", "none") else None)
            if ref:
                row.set_reference(ref)
            row.context.GetDisplayNode().SetVisibility(bool(ref))
            if self.mode == "timeline":
                w3 = three_d_widget(f"T{k}3D")
                if w3 is not None:
                    text = ("baseline" if k == 0 else f"aligned on {name}"
                            + (f" ({rms:.1f} mm)" if rms is not None else ""))
                    annotate_3d(w3, self.row_text(k, text))


def annotate_3d(widget, text):
    try:
        ca = widget.threeDView().cornerAnnotation()
        ca.SetText(vtk.vtkCornerAnnotation.UpperLeft, text)
        ca.GetTextProperty().SetFontSize(12)
        widget.threeDView().forceRender()
    except Exception:
        pass


def annotate_slice(name, text):
    w = slicer.app.layoutManager().sliceWidget(name)
    if w is None:
        return
    try:
        ca = w.sliceView().cornerAnnotation()
        ca.SetText(vtk.vtkCornerAnnotation.UpperRight, text)
        w.sliceView().forceRender()
    except Exception:
        pass


def clear_scene():
    for cls in ("vtkMRMLScalarVolumeNode", "vtkMRMLSegmentationNode", "vtkMRMLLinearTransformNode"):
        for node in list(slicer.util.getNodesByClass(cls)):
            if node.GetAttribute(TAG) == "1":
                slicer.mrmlScene.RemoveNode(node)


# ------------------------------------------------------------------------------------------------
# the cross-fade
# ------------------------------------------------------------------------------------------------


class CrossFade:
    """The 4-up, fading T<k> into T<k+1>, then T<k+1> into T<k+2>, ... and round again. The CT
    fades through the slice views' foreground opacity; the nodes fade in 2D and 3D with it."""

    VIEWS = ("Red", "Yellow", "Green")

    def __init__(self, review):
        self.review = review
        self.timer = qt.QTimer()
        self.timer.setInterval(40)
        self.timer.connect("timeout()", self._tick)
        self.fade_s = 1.5
        self.hold_s = 0.7
        self.k_index, self.t, self.held = 0, 0.0, 0.0

    @property
    def ks(self):
        return sorted(self.review.rows)

    def start(self):
        r = self.review
        r.mode = "animate"
        if len(self.ks) < 2:
            r.log("Animate needs at least two time points ticked.")
            return
        set_layout(FOUR_UP)
        self.k_index, self.t, self.held = 0, 0.0, 0.0
        self.place()
        self.timer.start()

    def stop(self):
        self.timer.stop()

    def toggle(self):
        if self.timer.isActive():
            self.timer.stop()
        else:
            self.start() if self.review.mode != "animate" else self.timer.start()

    def view_ids(self):
        lm = slicer.app.layoutManager()
        ids = [lm.sliceWidget(n).mrmlSliceNode().GetID() for n in self.VIEWS if lm.sliceWidget(n)]
        if lm.threeDViewCount:
            ids.append(lm.threeDWidget(0).mrmlViewNode().GetID())
        return ids

    def place(self):
        with slicer.util.RenderBlocker():
            self._place()

    def _place(self):
        """Transforms, centring and zoom for the selected track, on the 4-up views."""
        r = self.review
        track = r.track
        lm = slicer.app.layoutManager()
        ids = self.view_ids()
        center, half = r.track_box(track)
        hot_link(self.VIEWS)
        for k in self.ks:
            row = r.rows[k]
            row.show_in(ids)
            if track is not None:
                m, _c0, node_ids, ref = r.placement(track, k)
                row.set_matrix(m)
                row.highlight(set(node_ids))
                row.set_reference(ref)
        if center is not None:
            for n in self.VIEWS:
                w = lm.sliceWidget(n)
                if w is not None:
                    fit_slice(w.mrmlSliceNode(), center, half)
            if lm.threeDViewCount:
                frame_3d(lm.threeDWidget(0), center, half)
        self._apply()

    def _apply(self):
        with slicer.util.RenderBlocker():        # one render per step of the fade
            self._apply_step()

    def _apply_step(self):
        """Show the current pair at the current fraction."""
        r = self.review
        ks = self.ks
        if len(ks) < 2:
            return
        a, b = ks[self.k_index], ks[(self.k_index + 1) % len(ks)]
        lm = slicer.app.layoutManager()
        for n in self.VIEWS:
            w = lm.sliceWidget(n)
            if w is None:
                continue
            comp = w.mrmlSliceCompositeNode()
            comp.SetBackgroundVolumeID(r.rows[a].volume.GetID())
            comp.SetForegroundVolumeID(r.rows[b].volume.GetID())
            comp.SetForegroundOpacity(self.t)
        for k, row in r.rows.items():
            weight = (1 - self.t) if k == a else self.t if k == b else 0.0
            for seg in row.segmentations():
                d = seg.GetDisplayNode()
                d.SetVisibility(weight > 0.02)
                d.SetOpacity(max(0.0, min(1.0, weight)))
        track = r.track
        text = f"T{a} → T{b}"
        if track is not None:
            ml = {p["k"]: p["ml"] for p in track["points"]}
            text = (f"{track['name']}\nT{a} {r.rows[a].tp.get('study_date')}: {ml.get(a, 0):.2f} mL\n"
                    f"T{b} {r.rows[b].tp.get('study_date')}: {ml.get(b, 0):.2f} mL\nfade {self.t:.0%}")
        annotate_slice("Red", text)

    def _tick(self):
        dt = self.timer.interval / 1000.0
        if self.t < 1.0:
            self.t = min(1.0, self.t + dt / max(0.1, self.fade_s))
        else:
            self.held += dt
            if self.held >= self.hold_s:
                self.k_index = (self.k_index + 1) % max(1, len(self.ks) - 1)
                self.t, self.held = 0.0, 0.0
        self._apply()


# ------------------------------------------------------------------------------------------------
# the drag tool
# ------------------------------------------------------------------------------------------------


class LocalAlign:
    """The LNQ PET/CT viewer's Local align, for every time point at once: press and drag on any
    slice view showing the review's CT, and every row is aligned on the structure nearest the
    cursor (``Review.local_fit``: that structure's own rigid fit, Tk -> T0). While the button is
    down the other views jump to the point and a faint cross marks it there; the cross goes on
    release, and the alignment stays. Shift, Ctrl, Alt and double clicks are left to Slicer, and
    so is every view that is not showing the review."""

    EVENTS = ("LeftButtonPressEvent", "MouseMoveEvent", "LeftButtonReleaseEvent")
    COLOR = (1.0, 0.82, 0.5)                   # the PET/CT viewer's aiming colour
    OPACITY = 0.45
    GAP = 8                                    # px kept clear around the point

    def __init__(self, review, status=lambda text: None):
        self.review = review                   # () -> the current Review, or None
        self.status = status
        self.enabled = True
        self.active = False
        self._observed = {}                    # view name -> (interactor, {event: observer tag})
        self._crosses = {}                     # view name -> (renderer, actor)
        self._down = None                      # (view name, slice node) while the button is held
        self._at = None
        self._applied = {}                     # k -> structure applied during this drag
        self._used = {}
        self._connected = False
        self._paused = []                      # the 3D views paused for the drag
        self._timer = qt.QTimer()
        self._timer.setSingleShot(True)
        self._timer.setInterval(15)            # follow the mouse, but at most one update per 15 ms
        self._timer.connect("timeout()", lambda: self._update(jump=False))
        self._rest = qt.QTimer()               # the views jump to the point once the mouse rests
        self._rest.setSingleShot(True)
        self._rest.setInterval(200)
        self._rest.connect("timeout()", lambda: self._update(jump=True) if self._down else None)

    # -- observing the views --

    def setActive(self, on):
        self.active = bool(on)
        if self.active:
            self.install()
        else:
            self.uninstall()

    def install(self):
        """Observe every slice view; called again whenever the layout changes (new rows)."""
        lm = slicer.app.layoutManager()
        if lm is None:
            return
        if not self._connected:
            lm.connect("layoutChanged(int)", self._onLayout)
            self._connected = True
        for name in lm.sliceViewNames():
            w = lm.sliceWidget(name)
            if w is None:
                continue
            inter = w.sliceView().interactorStyle().GetInteractor()
            seen = self._observed.get(name)
            if seen is not None and seen[0] is inter:
                continue
            if seen is not None:
                self._forget(name)
            tags = {e: inter.AddObserver(e, lambda caller, event, n=name: self._on(n, caller, event), 1.0)
                    for e in self.EVENTS}
            self._observed[name] = (inter, tags)

    def uninstall(self):
        if self._down is not None:
            self._release()
        for name in list(self._observed):
            self._forget(name)

    def _onLayout(self, _layout):
        if self.active:
            self.install()

    def _forget(self, name):
        inter, tags = self._observed.pop(name)
        for t in tags.values():
            inter.RemoveObserver(t)

    def _abort(self, name, event):
        """Keep this event from Slicer's own handling (which observes at a lower priority)."""
        inter, tags = self._observed[name]
        inter.GetCommand(tags[event]).SetAbortFlag(1)

    # -- the gesture --

    def _on(self, name, inter, event):
        if event == "LeftButtonPressEvent":
            if self._grab(name, inter):
                self._abort(name, event)
            return
        if self._down is None or self._down[0] != name:
            return
        if event == "MouseMoveEvent":            # not aborted: the data probe still follows
            self._at = self._ras(self._down[1], inter)
            if not self._timer.isActive():
                self._timer.start()
            self._rest.start()
            return
        self._abort(name, event)                 # the release of a press Slicer never saw
        self._at = self._ras(self._down[1], inter)
        self._release()

    def _grab(self, name, inter) -> bool:
        if not (self.enabled and self.active):
            return False
        if inter.GetShiftKey() or inter.GetControlKey() or inter.GetAltKey() or inter.GetRepeatCount():
            return False
        r = self.review()
        if r is None or not r.rows:
            return False
        w = slicer.app.layoutManager().sliceWidget(name)
        if w is None:
            return False
        bg = slicer.mrmlScene.GetNodeByID(w.mrmlSliceCompositeNode().GetBackgroundVolumeID() or "")
        # the same node, not the same ID: a closed scene hands its IDs out again
        if bg is None or not any(row.volume is bg and row.volume.GetScene() for row in r.rows.values()):
            return False
        self._down = (name, w.mrmlSliceNode())
        self._applied = {}
        self._at = self._ras(self._down[1], inter)
        lm = slicer.app.layoutManager()
        self._paused = [lm.threeDWidget(i).threeDView() for i in range(lm.threeDViewCount)]
        for v in self._paused:                   # 3D catches up on release
            v.pauseRender()
        if hasattr(r, "hide_references"):        # stale once the structure changes; shown on release
            r.hide_references()
        self._update(jump=True)
        return True

    @staticmethod
    def _ras(slice_node, inter):
        x, y = inter.GetEventPosition()
        return list(slice_node.GetXYToRAS().MultiplyPoint((float(x), float(y), 0.0, 1.0))[:3])

    def _update(self, jump=False):
        """Align every row on the structure at the point, and move the crosses to it. With
        ``jump`` the other views' planes go through the point too: that reslices every row's
        CT, so it is done on press, when the mouse rests, and on release, not on every move."""
        r = self.review()
        at = self._at
        if r is None or at is None:
            return
        used = {}
        with slicer.util.RenderBlocker():        # one render for all of it, not one per change
            for k, row in r.rows.items():
                name, m, rms = r.local_fit(k, at)
                used[k] = (name, rms)
                if self._applied.get(k) != name:     # a fit only changes when the structure does
                    row.set_matrix(m)
                    self._applied[k] = name
            source = self._down[1] if self._down else None
            if jump:
                slicer.vtkMRMLSliceNode.JumpAllSlices(slicer.mrmlScene, at[0], at[1], at[2],
                                                      slicer.vtkMRMLSliceNode.OffsetJumpSlice,
                                                      source.GetViewGroup() if source else -1, source)
            self._show_crosses(at)
        self._used = used
        self.status(self.describe(used))

    def _release(self):
        self._timer.stop()
        self._rest.stop()
        if self._at is not None:
            self._update(jump=True)
        self._down = None
        self._hide_crosses()
        for v in self._paused:
            v.resumeRender()
        self._paused = []
        used, r = dict(self._used), self.review()
        if r is not None and used:
            qt.QTimer.singleShot(0, lambda: r.show_alignment(used))

    @staticmethod
    def describe(used) -> str:
        """``Local align · vertebrae_L3: T1 1.0 mm, T2 1.1 mm; aorta: T3 2.3 mm``."""
        by = {}
        for k, (name, rms) in sorted(used.items()):
            if k != 0:
                by.setdefault(name, []).append(f"T{k}" + (f" {rms:.1f} mm" if rms is not None else ""))
        if not by:
            return "Local align: only the baseline is loaded."
        return "Local align · " + "; ".join(f"{n}: {', '.join(v)}" for n, v in by.items())

    # -- the faint cross in the other views --

    def _cross(self, name, w):
        if name not in self._crosses:
            pts, lines = vtk.vtkPoints(), vtk.vtkCellArray()
            far, g = 10000.0, float(self.GAP)
            for x0, y0, x1, y1 in ((-far, 0, -g, 0), (g, 0, far, 0), (0, -far, 0, -g), (0, g, 0, far)):
                lines.InsertNextCell(2)
                lines.InsertCellPoint(pts.InsertNextPoint(x0, y0, 0.0))
                lines.InsertCellPoint(pts.InsertNextPoint(x1, y1, 0.0))
            poly = vtk.vtkPolyData()
            poly.SetPoints(pts)
            poly.SetLines(lines)
            mapper = vtk.vtkPolyDataMapper2D()
            mapper.SetInputData(poly)
            actor = vtk.vtkActor2D()
            actor.SetMapper(mapper)
            prop = actor.GetProperty()
            prop.SetColor(*self.COLOR)
            prop.SetOpacity(self.OPACITY)
            prop.SetLineWidth(1)
            actor.SetVisibility(False)
            renderer = w.sliceView().renderWindow().GetRenderers().GetItemAsObject(0)
            renderer.AddActor2D(actor)
            self._crosses[name] = (renderer, actor)
        return self._crosses[name][1]

    def _show_crosses(self, at):
        lm = slicer.app.layoutManager()
        inv = vtk.vtkMatrix4x4()
        for name in lm.sliceViewNames():
            w = lm.sliceWidget(name)
            if w is None or not w.isVisible():
                continue
            actor = self._cross(name, w)
            if self._down is not None and name == self._down[0]:
                actor.SetVisibility(False)
                continue
            vtk.vtkMatrix4x4.Invert(w.mrmlSliceNode().GetXYToRAS(), inv)
            x, y = inv.MultiplyPoint((at[0], at[1], at[2], 1.0))[:2]
            actor.SetPosition(x, y)
            actor.SetVisibility(True)
            w.sliceView().scheduleRender()

    def _hide_crosses(self):
        lm = slicer.app.layoutManager()
        for name, (_renderer, actor) in self._crosses.items():
            if actor.GetVisibility():
                actor.SetVisibility(False)
                w = lm.sliceWidget(name)
                if w is not None:
                    w.sliceView().scheduleRender()

    def crossVisible(self) -> dict:
        """``{view name: shown}``, for the tests."""
        return {n: bool(a.GetVisibility()) for n, (_r, a) in self._crosses.items()}


# ------------------------------------------------------------------------------------------------
# the tab
# ------------------------------------------------------------------------------------------------


class ReviewPanel:
    """The Review tab's widgets. ``out()`` gives the batch folder; ``log(line)`` writes to the
    module's log."""

    COLUMNS = ["Track", "Node", "Model", "Next to", "First mL", "Last mL", "Max mL", "Change %", "Time points",
               "Aligned on"]

    def __init__(self, out, log):
        self.out, self.log = out, log
        self.review = None
        self.widget = qt.QWidget()
        lay = qt.QVBoxLayout(self.widget)
        row = qt.QHBoxLayout()
        self.patientCombo = qt.QComboBox()
        self.patientCombo.toolTip = ("Patients the batch has tracked (two or more measured time points), region by "
                                     "region: each region is tracked on the series that shows it best.")
        self._entries = []                            # (patient id, region) per combo item
        refresh = qt.QPushButton("Refresh")
        refresh.connect("clicked()", self.refreshPatients)
        self.loadButton = qt.QPushButton("Load")
        self.loadButton.toolTip = "Load the ticked time points' CT and nodes into the scene."
        self.loadButton.connect("clicked()", self.onLoad)
        row.addWidget(qt.QLabel("Patient:"))
        row.addWidget(self.patientCombo, 1)
        row.addWidget(refresh)
        row.addWidget(self.loadButton)
        lay.addLayout(row)
        self.timepointList = qt.QListWidget()
        self.timepointList.setMaximumHeight(90)
        self.timepointList.toolTip = "The time points to show as rows (and to animate between)."
        lay.addWidget(self.timepointList)
        self.patientCombo.connect("currentIndexChanged(int)", lambda _i: self.fillTimepoints())

        filters = qt.QHBoxLayout()
        self.categoryCombo = qt.QComboBox()
        self.categoryCombo.addItem("all categories")
        self.minSpin = qt.QDoubleSpinBox()
        self.minSpin.setRange(0, 1000)
        self.minSpin.setDecimals(2)
        self.minSpin.setSingleStep(0.1)
        self.minSpin.suffix = " mL"
        self.minSpin.toolTip = "Only tracks at least this large at some time point."
        self.marginSpin = qt.QSpinBox()
        self.marginSpin.setRange(0, 300)
        self.marginSpin.setValue(30)
        self.marginSpin.suffix = " %"
        self.marginSpin.toolTip = "How much room to leave around the node."
        for w_ in (self.categoryCombo, self.minSpin):
            w_.connect("currentIndexChanged(int)" if w_ is self.categoryCombo else "valueChanged(double)",
                       lambda *_: self.fillTracks())
        self.marginSpin.connect("valueChanged(int)", self.onMargin)
        filters.addWidget(self.categoryCombo)
        filters.addWidget(qt.QLabel("min"))
        filters.addWidget(self.minSpin)
        filters.addWidget(qt.QLabel("margin"))
        filters.addWidget(self.marginSpin)
        lay.addLayout(filters)

        self.model = qt.QStandardItemModel(0, len(self.COLUMNS))
        self.model.setHorizontalHeaderLabels(self.COLUMNS)
        self.proxy = qt.QSortFilterProxyModel()
        self.proxy.setSourceModel(self.model)
        self.proxy.setSortRole(SORT_ROLE)
        self.table = qt.QTableView()
        self.table.setModel(self.proxy)
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(qt.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(qt.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(qt.QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setMinimumHeight(220)
        self.table.selectionModel().connect("currentRowChanged(QModelIndex,QModelIndex)", self.onRow)
        lay.addWidget(self.table, 1)

        modes = qt.QHBoxLayout()
        self.timelineButton = qt.QPushButton("Timeline")
        self.timelineButton.toolTip = "One row per time point: axial, sagittal, coronal and 3D, on the node."
        self.timelineButton.connect("clicked()", self.onTimeline)
        self.animateButton = qt.QPushButton("Animate 4-up")
        self.animateButton.toolTip = "Cross-fade from each time point to the next in the 4-up layout."
        self.animateButton.connect("clicked()", self.onAnimate)
        self.playButton = qt.QPushButton("Pause")
        self.playButton.connect("clicked()", self.onPlay)
        self.speedSlider = qt.QSlider(qt.Qt.Horizontal)
        self.speedSlider.setRange(2, 50)              # tenths of a second per fade
        self.speedSlider.setValue(15)
        self.speedSlider.toolTip = "Seconds per fade."
        self.speedSlider.connect("valueChanged(int)", self.onSpeed)
        for w_ in (self.timelineButton, self.animateButton, self.playButton):
            modes.addWidget(w_)
        modes.addWidget(qt.QLabel("fade"))
        modes.addWidget(self.speedSlider, 1)
        lay.addLayout(modes)
        self.alignCheck = qt.QCheckBox("Local align: drag on a slice view")
        self.alignCheck.checked = True
        self.alignCheck.toolTip = (
            "Press and drag anywhere on a slice view: every time point is aligned on the structure "
            "nearest the cursor (bone, airway, vessel or organ), with that structure's own rigid fit, "
            "as the LNQ PET/CT viewer's Local align does. While the button is down the other views "
            "follow the point and a faint cross marks it. Shift, Ctrl and Alt drags, and double "
            "clicks, are Slicer's as usual; untick for Slicer's own left-drag (window/level).")
        self.alignCheck.connect("toggled(bool)", self.onAlign)
        lay.addWidget(self.alignCheck)
        self.alignLabel = qt.QLabel("")
        self.alignLabel.wordWrap = True
        self.alignLabel.setStyleSheet("color: gray;")
        lay.addWidget(self.alignLabel)
        self.align = LocalAlign(lambda: self.review, lambda text: setattr(self.alignLabel, "text", text))
        self._closeTag = slicer.mrmlScene.AddObserver(slicer.mrmlScene.EndCloseEvent, lambda *_: self.onSceneClosed())
        self.info = qt.QLabel("")
        self.info.wordWrap = True
        self.info.setStyleSheet("color: gray;")
        lay.addWidget(self.info)

    # -- patients and time points --

    def refreshPatients(self):
        current = self.patientCombo.currentText
        self.patientCombo.clear()
        out = self.out()
        if not out:
            self.info.text = "Set the batch's output folder on the Batch tab first."
            return
        found = patients(out)
        self._entries = []
        for pid, region, n_tp, n_tracks in found:
            self.patientCombo.addItem(f"{pid} · {region}  ({n_tp} time points, {n_tracks} tracks)", pid)
            self._entries.append((pid, region))
        i = self.patientCombo.findText(current)
        if i >= 0:
            self.patientCombo.setCurrentIndex(i)
        self.info.text = "" if found else "No tracked patients yet: the batch tracks a patient once two studies are measured."
        self.fillTimepoints()

    def entry(self):
        i = self.patientCombo.currentIndex
        return self._entries[i] if 0 <= i < len(self._entries) else (None, None)

    def patientId(self):
        return self.entry()[0]

    def regionId(self):
        return self.entry()[1]

    def find(self, patient_id, region=None, track_id=None) -> int:
        """The combo index of a patient's region: the one named, else the one holding the track,
        else the first."""
        rows = [i for i, (p, _r) in enumerate(self._entries) if p == patient_id]
        for i in rows:
            if region and self._entries[i][1] == region:
                return i
        if track_id:
            for i in rows:
                data = batch.read_json(batch.tracking_dir(self.out(), patient_id, self._entries[i][1]) / "tracks.json") or {}
                if any(t.get("id") == track_id for t in data.get("tracks") or []):
                    return i
        return rows[0] if rows else -1

    def fillTimepoints(self):
        self.timepointList.clear()
        pid, region = self.entry()
        if not pid:
            return
        data = batch.read_json(batch.tracking_dir(self.out(), pid, region) / "tracks.json") or {}
        tps = data.get("timepoints") or []
        show = {tp["k"] for tp in tps} if len(tps) <= 6 else {0} | {tp["k"] for tp in tps[-5:]}
        for tp in tps:
            item = qt.QListWidgetItem(f"T{tp['k']}  {tp.get('study_date')}  day {tp.get('days')}  "
                                      f"{tp.get('accession') or ''}  #{tp.get('series_number')} "
                                      f"{tp.get('series_description') or ''} ({tp.get('slice_thickness')} mm)")
            item.setFlags(item.flags() | qt.Qt.ItemIsUserCheckable)
            item.setCheckState(qt.Qt.Checked if tp["k"] in show else qt.Qt.Unchecked)
            item.setData(qt.Qt.UserRole, tp["k"])
            self.timepointList.addItem(item)

    def checkedKs(self):
        return {self.timepointList.item(i).data(qt.Qt.UserRole) for i in range(self.timepointList.count)
                if self.timepointList.item(i).checkState() == qt.Qt.Checked}

    # -- tracks --

    def onLoad(self):
        pid, region = self.entry()
        if not pid:
            return
        if self.review is not None:
            self.review.close()
        self.review = Review(self.out(), pid, region, self.log)
        self.review.margin = self.marginSpin.value / 100.0
        self.review.fade.fade_s = self.speedSlider.value / 10.0
        cats = sorted({t["category"] for t in self.review.tracks.values()})
        self.categoryCombo.blockSignals(True)
        self.categoryCombo.clear()
        self.categoryCombo.addItem("all categories")
        for c in cats:
            self.categoryCombo.addItem(c)
        self.categoryCombo.blockSignals(False)
        self.review.load(self.checkedKs(), progress=lambda text: setattr(self.info, "text", text))
        regs = self.review.data.get("registrations") or {}
        self.info.text = (f"{pid} · {region}: {len(self.review.tps)} time points, {len(self.review.tracks)} tracks. "
                          + " ".join(f"T{k}: {r.get('converged')}/{r.get('structures')} structures fitted"
                                     for k, r in sorted(regs.items(), key=lambda kv: int(kv[0]))))
        self.fillTracks()
        self.review.timeline()

    def fillTracks(self):
        self.model.removeRows(0, self.model.rowCount())
        if self.review is None:
            return
        cat = self.categoryCombo.currentText if self.categoryCombo.currentIndex > 0 else None
        for t in sorted(self.review.tracks.values(), key=lambda t: -t["max_ml"]):
            if cat and t["category"] != cat or t["max_ml"] < self.minSpin.value:
                continue
            ref = next((p.get("reference") for p in t["points"] if p["k"] > 0 and p.get("reference")), "")
            rms = next((p.get("reference_rms_mm") for p in t["points"] if p["k"] > 0 and p.get("reference")), None)
            values = [(t["id"], t["id"]), (t["name"], t["name"]), (t["model"], t["model"]),
                      (t.get("adjacent") or "", t.get("adjacent") or ""),
                      (f"{t['first_ml']:.2f}", t["first_ml"]), (f"{t['last_ml']:.2f}", t["last_ml"]),
                      (f"{t['max_ml']:.2f}", t["max_ml"]),
                      ("" if t.get("pct_change") is None else f"{t['pct_change']:+.0f}", t.get("pct_change") or 0.0),
                      (t["statuses"], t["statuses"]),
                      (f"{ref} {rms:.1f} mm" if ref and rms is not None else ref, ref)]
            items = []
            for text, key in values:
                item = qt.QStandardItem(str(text))
                item.setData(key, SORT_ROLE)
                item.setData(t["id"], KEY_ROLE)
                items.append(item)
            self.model.appendRow(items)
        self.table.resizeColumnsToContents()

    def onRow(self, current, _previous):
        if self.review is None or not current.isValid():
            return
        tid = self.proxy.data(current, KEY_ROLE)
        self.review.show(tid)

    def select(self, track_id):
        for r in range(self.proxy.rowCount()):
            if self.proxy.data(self.proxy.index(r, 0), KEY_ROLE) == track_id:
                self.table.selectRow(r)
                return

    # -- modes --

    def onTimeline(self):
        if self.review:
            self.review.timeline()

    def onAnimate(self):
        if self.review:
            self.review.fade.start()
            self.playButton.text = "Pause"

    def onPlay(self):
        if self.review:
            self.review.fade.toggle()
            self.playButton.text = "Pause" if self.review.fade.timer.isActive() else "Play"

    def onSpeed(self, value):
        if self.review:
            self.review.fade.fade_s = value / 10.0

    def onMargin(self, value):
        if self.review:
            self.review.margin = value / 100.0
            if self.review.track:
                self.review.show(self.review.track["id"])

    def onSceneClosed(self):
        """The scene was closed (File > Close Scene, or a test): the review's nodes are gone."""
        if self.review is not None:
            self.review.fade.stop()
            self.review.rows = {}
            self.review = None
        self.alignLabel.text = ""

    def onAlign(self, on):
        self.align.enabled = bool(on)
        self.alignLabel.text = "" if on else "Local align is off: left-drag is Slicer's again."

    def cleanup(self):
        self.align.setActive(False)
        slicer.mrmlScene.RemoveObserver(self._closeTag)
        if self.review is not None:
            self.review.fade.stop()
