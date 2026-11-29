"""analyze.py and track.py on synthetic studies: real ``.seg.nrrd`` files, a known motion between
time points, nodes that shrink, resolve and appear. Needs numpy, scipy and SimpleITK, which
haversack's environment has:

    ~/.slicer-haversack/env/bin/python -m pytest HaversackSegment/Testing/Python
"""
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
sitk = pytest.importorskip("SimpleITK")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HaversackSegmentLib import analyze, batch, register, track  # noqa: E402

PROFILE = batch.load_profile()
DIMS = (60, 80, 80)                       # (z, y, x) voxels at 2 mm
SP = 2.0
#  name: (value, x0, x1, y0, y1, z0, z1) inclusive voxel boxes
ANATOMY = {"vertebrae_L1": (1, 10, 21, 50, 61, 15, 26), "aorta": (2, 30, 39, 30, 39, 20, 39),
           "liver": (3, 50, 69, 20, 59, 10, 49), "spleen": (4, 50, 59, 62, 71, 30, 39),
           "kidney_left": (5, 5, 14, 5, 14, 5, 14), "kidney_right": (6, 60, 69, 5, 14, 40, 49),
           "heart": (7, 30, 41, 60, 71, 45, 56)}
NODE_A = (40, 43, 32, 35, 28, 31)          # touches the aorta
NODE_A_SMALL = (40, 42, 32, 34, 28, 30)
NODE_B = (22, 24, 52, 54, 18, 20)          # touches the vertebra
NODE_D = (52, 55, 22, 25, 12, 15)          # inside the liver (TotalSegmentator would call it liver)
NODE_E = (5, 8, 40, 43, 40, 43)            # appears later
SPECK = (2, 2, 2, 2, 2, 2)


def box(arr, b, value):
    x0, x1, y0, y1, z0, z1 = b
    arr[z0:z1 + 1, y0:y1 + 1, x0:x1 + 1] = value


def image(arr, shift_ras):
    img = sitk.GetImageFromArray(arr.astype(np.uint8))
    img.SetSpacing((SP, SP, SP))
    img.SetOrigin((-100.0 - shift_ras[0], -120.0 - shift_ras[1], -300.0 + shift_ras[2]))   # LPS
    return img


def write(path, arr, shift, names):
    analyze.write_seg(path, arr, image(arr, shift),
                      [{"value": v, "id": n, "name": n, "color": (1, 1, 1)} for v, n in names.items()])


def make_series(out, date, uid, shift, nodes, *, liver_shift=0):
    rec = {"patient_id": "P1", "study_uid": f"st-{uid}", "study_date": date, "accession": f"A{uid}",
           "series_uid": f"se-{uid}", "series_number": "3", "series_description": "1mm", "slice_thickness": "1"}
    sdir = batch.series_dir(out, rec)
    sdir.mkdir(parents=True)
    st = batch.new_state(rec, True)
    anat = np.zeros(DIMS, np.uint8)
    for name, (v, *b) in ANATOMY.items():
        box(anat, b, v)
    write(sdir / batch.task_file("ts.v3:total"), anat, shift, {v: n for n, (v, *_b) in ANATOMY.items()})
    cads = np.zeros(DIMS, np.uint8)
    v, x0, x1, y0, y1, z0, z1 = ANATOMY["liver"]
    box(cads, (x0 + liver_shift, x1 + liver_shift, y0, y1, z0, z1), 5)
    box(cads, ANATOMY["spleen"][1:], 1)
    write(sdir / batch.task_file("cads:organs"), cads, shift, {5: "liver", 1: "spleen"})
    med = np.zeros(DIMS, np.uint8)
    for b in nodes:
        box(med, b, 1)
    write(sdir / batch.task_file("lnq:mediastinal-v1"), med, shift, {1: "mediastinal_ln"})
    for task in ("ts.v3:total", "cads:organs", "lnq:mediastinal-v1"):
        batch.record_model(st, task, "ok")
    batch.save_state(sdir, st)
    return sdir


def segment_statistics(sdir):
    """What Slicer's Segment Statistics writes to nodes.csv, near enough: each node's RAS
    centroid and its (here axis-aligned) bounding box."""
    labels, aff, names, _img = analyze.read_seg(sdir / batch.nodes_file("mediastinal"))
    analysis = batch.read_json(sdir / "analysis.json")
    meta = {n["label"]: n for n in analysis["nodes"]}
    rows = []
    for value in sorted(names):
        ras = register.to_ras(aff, np.argwhere(labels == value))
        lo, hi = ras.min(0) - SP / 2, ras.max(0) + SP / 2
        m = meta[value]
        row = {"node_id": m["node_id"], "segment": m["segment"], "category": m["category"], "model": m["model"],
               "adjacent": m["adjacent"], "volume_cm3": len(ras) * SP ** 3 / 1000}
        row.update(batch.flatten_stats({"centroid_ras": ras.mean(0).tolist(), "obb_origin_ras": lo.tolist(),
                                        "obb_diameter_mm": (hi - lo).tolist(), "obb_direction_ras_x": [1, 0, 0],
                                        "obb_direction_ras_y": [0, 1, 0], "obb_direction_ras_z": [0, 0, 1]}))
        rows.append(row)
    batch.write_csv(sdir / "nodes.csv", rows)


def test_analyze_splits_nodes_and_names_their_neighbours(tmp_path):
    sdir = make_series(tmp_path, "20220101", 1, (0, 0, 0), [NODE_A, NODE_B, NODE_D, SPECK], liver_shift=1)
    res = analyze.analyze_series(sdir, PROFILE)
    cat = res["categories"]["mediastinal"]
    assert cat["n_nodes"] == 3 and cat["n_specks"] == 1 and cat["largest_ml"] == pytest.approx(0.512)
    by_adjacent = {n["adjacent"]: n for n in res["nodes"]}
    assert set(by_adjacent) == {"aorta", "vertebrae_L1", "liver"}
    assert by_adjacent["liver"]["inside"] == {"liver": pytest.approx(0.512)}
    assert by_adjacent["aorta"]["adjacent_mm"] == 0
    liver = res["organs"]["ts.v3:total"]["liver"]
    assert liver["node_overlap_ml"] == pytest.approx(0.512)
    assert liver["minus_nodes_ml"] == pytest.approx(liver["ml"] - 0.512)
    dice = {(a["organ"]): a["dice"] for a in res["agreement"]}
    assert dice["liver"] == pytest.approx(0.95) and dice["spleen"] == pytest.approx(1.0)
    assert res["coverage"]["abdomen_in_fov"] == 1 and res["coverage"]["chest_in_fov"] == 0
    labels, _aff, names, _ = analyze.read_seg(sdir / batch.nodes_file("mediastinal"))
    assert sorted(names) == [1, 2, 3] and any("aorta" in n for n in names.values())
    assert int(labels.max()) == 3


def test_tracking_follows_nodes_through_time(tmp_path):
    t0 = make_series(tmp_path, "20220101", 1, (0, 0, 0), [NODE_A, NODE_B, NODE_D])
    t1 = make_series(tmp_path, "20220701", 2, (10, -6, 4), [NODE_A_SMALL, NODE_B])          # D resolved
    t2 = make_series(tmp_path, "20230101", 3, (-4, 8, -2), [NODE_A_SMALL, NODE_B, NODE_E])  # E is new
    for sdir in (t0, t1):
        analyze.analyze_series(sdir, PROFILE)
        segment_statistics(sdir)
    first = track.track_patient(tmp_path, "P1", PROFILE)["regions"]["chest"]     # mediastinal nodes
    assert [tp["series_uid"] for tp in first["timepoints"]] == ["se-1", "se-2"]
    ids_before = {t["id"]: t["adjacent"] for t in first["tracks"]}
    assert all(i.startswith("C") for i in ids_before)

    analyze.analyze_series(t2, PROFILE)                     # the next export arrives
    segment_statistics(t2)
    both = track.track_patient(tmp_path, "P1", PROFILE)["regions"]
    assert both["abdomen"]["tracks"] == [] and len(both["abdomen"]["timepoints"]) == 3   # no abdominal nodes
    res = both["chest"]
    assert [tp["days"] for tp in res["timepoints"]] == [0, 181, 365]
    tracks = {t["adjacent"]: t for t in res["tracks"]}
    assert {t["id"]: t["adjacent"] for t in res["tracks"] if t["created_at"] == 0} == ids_before

    a = tracks["aorta"]
    assert a["statuses"] == "●●●"
    assert a["first_ml"] == pytest.approx(0.512) and a["last_ml"] == pytest.approx(0.216)
    for p in a["points"][1:]:
        assert p["match_mm"] < 3                              # the registration took out the motion
        assert p["reference"] == "aorta"                      # mapped with the structure beside it
    # T1 moved by (10, -6, 4) mm: the row transform takes T1 back onto T0
    m1 = np.array(a["points"][1]["matrix"])
    assert m1[:3, 3] == pytest.approx([-10, 6, -4], abs=1.0)
    assert tracks["vertebrae_L1"]["statuses"] == "●●●"
    d = tracks["liver"]
    assert d["statuses"] == "●○○" and d["points"][1]["ml"] == 0
    assert d["points"][1]["centroid_native"] is not None      # where to look for it
    new = [t for t in res["tracks"] if t["created_at"] == 2]
    assert len(new) == 1 and new[0]["statuses"] == "+" and "new at T2" in new[0]["name"]

    rows = batch.read_csv(batch.tracking_dir(tmp_path, "P1", "chest") / "tracks.csv")
    assert len(rows) == 3 + 3 + 3 + 1 and {r["region"] for r in rows} == {"chest"}
    assert (batch.tracking_dir(tmp_path, "P1", "chest") / "reg_T2_to_T0.json").is_file()
    assert (batch.tracking_dir(tmp_path, "P1") / "regions.json").is_file()
    landmarks = batch.read_json(batch.tracking_dir(tmp_path, "P1") / "landmarks.json")
    assert landmarks["se-1"]["ml"]["heart"] == pytest.approx(12 * 12 * 12 * 8 / 1000, abs=0.01)

    batch.rebuild_summaries(tmp_path, PROFILE)
    series = batch.read_csv(tmp_path / "summary_series.csv")
    assert {r["tracking"] for r in series} == {"abdomen chest"}
    assert len(batch.read_csv(tmp_path / "summary_tracks.csv")) == len(rows)

    # nothing changed: the registrations come from the cache
    reg = batch.tracking_dir(tmp_path, "P1", "chest") / "reg_T1_to_T0.json"
    before = reg.stat().st_mtime_ns
    track.track_patient(tmp_path, "P1", PROFILE)
    assert reg.stat().st_mtime_ns == before


def test_obb_overlap():
    a = (np.zeros(3), np.eye(3), np.array([10.0, 10, 10]))
    b = (np.array([5.0, 0, 0]), np.eye(3), np.array([10.0, 10, 10]))
    iou, contain = track.box_iou(a, b)
    assert iou == pytest.approx(1 / 3, abs=0.07) and contain == pytest.approx(0.5, abs=0.07)
    inner = (np.array([2.0, 2, 2]), np.eye(3), np.array([3.0, 3, 3]))
    iou, contain = track.box_iou(a, inner)
    assert contain == pytest.approx(1.0) and iou < 0.06                # not one half


def test_a_shrinking_mass_keeps_its_track_among_the_small_nodes_in_its_box():
    """A 2 L conglomerate shrinks to 0.7 L; small nodes sit inside its box at both time points.
    The mass's track must take what is left of the mass, not a 1 mL node beside it."""
    def node(c, d, cat="abdominopelvic", ml=1.0):
        c, d = np.array(c, float), np.array(d, float)
        return {"id": str(c), "category": cat, "ml": ml, "c0": c, "obb0": (c - d / 2, np.eye(3), d)}
    mass0 = node([0, 0, 0], [175, 220, 330], ml=2158)
    small0 = [node([-60, 40, 10], [12, 12, 12]), node([60, 30, -20], [10, 10, 10]), node([20, -50, 60], [8, 8, 8])]
    mass1 = node([8, -8, 12], [133, 167, 252], ml=732)
    small1 = [node([-55, 38, 15], [10, 10, 10]), node([30, 60, -100], [9, 9, 9])]
    tracks = [(i, n["c0"], n["obb0"], n["category"]) for i, n in enumerate([mass0] + small0)]
    assigned, _splits, _merges = track.match(tracks, [mass1] + small1, track.batch.load_profile()["matching"])
    assert assigned[0][0] == 0                                # the mass's track has the mass
    assert assigned[1][0] == 1                                # the small node 7 mm away is its own


def test_a_node_that_merges_into_a_mass_is_not_counted_twice():
    def node(nid, c, d, ml):
        c, d = np.array(c, float), np.array(d, float)
        return {"id": nid, "category": "abdominopelvic", "model": "m", "segment": nid, "ml": ml, "centroid": c,
                "obb": (c - d / 2, np.eye(3), d)}
    tps = [{"k": 0}, {"k": 1}, {"k": 2}]
    nodes = {0: [node("mass", [0, 0, 0], [60, 60, 60], 50.0), node("small", [20, 0, 0], [6, 6, 6], 0.1)],
             1: [node("mass", [2, 0, 0], [70, 70, 70], 80.0)],                    # the mass grew over it
             2: [node("mass", [0, 0, 0], [50, 50, 50], 30.0), node("small", [20, 0, 0], [6, 6, 6], 0.1)]}
    tracks = {t["segment"]: t for t in track.build_tracks(tps, nodes, {}, batch.load_profile(), prefix="A")}
    mass, small = tracks["mass"], tracks["small"]
    assert [p["ml"] for p in mass["points"]] == [50.0, 80.0, 30.0]
    merged = small["points"][1]
    assert merged["status"] == "merged" and merged["ml"] == 0 and merged["merged_into"] == mass["id"]
    assert small["points"][2]["status"] == "matched"            # found again where it was