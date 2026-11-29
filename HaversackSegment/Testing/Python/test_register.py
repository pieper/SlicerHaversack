"""register.py, the Python port of LNQ-PETCT's per-structure registration.

The recovery tests are SlicerLive's ``logic/registration/distance-map.test.ts``, ported: move a
shape by a known rigid motion and check the registration finds it again, with the same
tolerances. They need numpy and scipy (haversack's environment has both):

    ~/.slicer-haversack/env/bin/python -m pytest HaversackSegment/Testing/Python
"""
import math
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HaversackSegmentLib import register  # noqa: E402

DIMS = (48, 48, 48)
SP = 2.0


def shape(shift=(0, 0, 0), rot_deg=0.0, dims=DIMS, sp=SP):
    """An L-shaped solid (so rotation is pinned), as labels in (k, j, i) order, moved by
    ``shift`` mm and rotated about z by ``rot_deg``."""
    k, j, i = np.meshgrid(*(np.arange(n) for n in dims[::-1]), indexing="ij")
    c = [24, 24, 24]
    x = i - c[0] - shift[0] / sp
    y = j - c[1] - shift[1] / sp
    z = k - c[2] - shift[2] / sp
    a = math.radians(rot_deg)
    rx, ry = math.cos(a) * x + math.sin(a) * y, -math.sin(a) * x + math.cos(a) * y
    long_ = (rx >= -9) & (rx <= 9) & (ry >= -3) & (ry <= 3) & (z >= -3) & (z <= 3)
    foot = (rx >= 4) & (rx <= 9) & (ry >= 3) & (ry <= 11) & (z >= -3) & (z <= 3)
    return (long_ | foot).astype(np.uint8)


def affine(origin=(0, 0, 0), sp=SP):
    m = np.diag([sp, sp, sp, 1.0])
    m[:3, 3] = origin
    return m


def iso(labels, aff, iso_mm=2.0, pad_mm=24.0):
    from scipy import ndimage
    bbox = ndimage.find_objects(labels)[0]
    return register.iso_mask(labels, aff, 1, bbox, iso=iso_mm, pad_mm=pad_mm)


def fit(fixed, moving, f_aff=None, m_aff=None, iso_mm=2.0):
    f_aff = affine() if f_aff is None else f_aff
    m_aff = affine() if m_aff is None else m_aff
    return register.fit_masks(iso(fixed, f_aff, iso_mm), iso(moving, m_aff, iso_mm))


class TestDistanceMap:
    def test_the_signed_distance_map_is_exact_negative_inside(self):
        m = np.zeros((9, 9, 9), dtype=bool)
        m[4, 4, 4] = True                                 # (k, j, i)
        d = register.sdf(m, (4.0, 2.0, 1.0))              # spacing in array order: z=4, y=2, x=1
        assert d[4, 4, 4] == pytest.approx(-1)            # nearest background centre: 1 mm in x
        assert d[4, 4, 5] == pytest.approx(1)
        assert d[4, 6, 4] == pytest.approx(4)
        assert d[6, 4, 4] == pytest.approx(8)
        assert d[4, 6, 6] == pytest.approx(math.hypot(2, 4))   # exact, not a chamfer

    def test_a_pure_translation_is_recovered(self):
        f = fit(shape((8, -6, 4)), shape())
        assert f["translation_mm"] == pytest.approx([8, -6, 4], abs=1.2)
        assert f["mse"] < f["mse_initial"]
        assert f["rms_mm"] < 1.5

    def test_a_rotation_is_recovered(self):
        f = fit(shape(rot_deg=20), shape())
        assert f["rotation_deg"] == pytest.approx(20, abs=4)
        assert f["mse"] < 0.3 * f["mse_initial"]

    def test_rotation_and_translation_and_the_matrix_maps_points(self):
        fixed, moving = shape((6, 4, -4), 15), shape()
        f = fit(fixed, moving)
        assert f["rms_mm"] < 2
        m = np.array(f["matrix"])
        assert np.linalg.det(m[:3, :3]) == pytest.approx(1, abs=1e-6)
        cf = register.to_ras(affine(), np.argwhere(fixed)).mean(0)
        cm = register.to_ras(affine(), np.argwhere(moving)).mean(0)
        moved = register.apply(m, cm)[0]
        assert np.linalg.norm(moved - cf) < 0.25 * np.linalg.norm(cm - cf)

    def test_an_aligned_pair_is_left_alone(self):
        s = shape()
        f = fit(s, s)
        assert f["rotation_deg"] < 2
        assert np.linalg.norm(f["translation_mm"]) < 1.5

    def test_an_empty_mask_gives_no_fit(self):
        assert register.iso_mask(np.zeros(DIMS, np.uint8), affine(), 1, None) is None
        with pytest.raises(ValueError):
            register.fit_masks(register.IsoMask(np.zeros((4, 4, 4)), (0, 0, 0), 2),
                               register.IsoMask(np.ones((4, 4, 4)), (0, 0, 0), 2))

    def test_the_origin_only_changes_where_the_motion_is_expressed(self):
        a = fit(shape((8, 0, 0)), shape())
        o = (-300, 125, -1000)
        b = fit(shape((8, 0, 0)), shape(), affine(o), affine(o))
        assert b["translation_mm"][0] == pytest.approx(a["translation_mm"][0], abs=0.4)
        assert b["rotation_deg"] == pytest.approx(a["rotation_deg"], abs=1.5)

    def test_a_structure_far_outside_the_other_grid_still_registers(self):
        """The two studies' grids are 60 mm apart in z (as two scans started at different table
        positions); with each structure on its own grid nothing is clipped."""
        dims = (40, 40, 40)
        k, j, i = np.meshgrid(*(np.arange(n) for n in dims), indexing="ij")

        def blob(ox, oy, oz):
            x, y, z = i - 20 - ox, j - 20 - oy, k - 20 - oz
            return (x * x / 64 + y * y / 25 + z * z / 16 <= 1).astype(np.uint8)
        f = fit(blob(0, 0, 0), blob(2, -1, 0), affine((0, 0, 0)), affine((0, 0, -60)))
        assert f["translation_mm"] == pytest.approx([-4, 2, 60], abs=2.5)
        assert f["rms_mm"] < 2.5

    def test_different_spacings_need_no_common_grid(self):
        """A 1.25 mm study against a 2 mm one (the same L, in mm): each structure is resampled
        on its own, so no shared grid is needed."""
        def shape_mm(dims, sp, shift):
            k, j, i = np.meshgrid(*(np.arange(n) for n in dims[::-1]), indexing="ij")
            x, y, z = i * sp - 48 - shift[0], j * sp - 48 - shift[1], k * sp - 48 - shift[2]
            long_ = (x >= -18) & (x <= 18) & (y >= -6) & (y <= 6) & (z >= -6) & (z <= 6)
            foot = (x >= 8) & (x <= 18) & (y >= 6) & (y <= 22) & (z >= -6) & (z <= 6)
            return (long_ | foot).astype(np.uint8)
        fixed = shape_mm((80, 80, 80), 1.25, (6, -4, 2))
        moving = shape_mm(DIMS, 2.0, (0, 0, 0))
        f = register.fit_masks(iso(fixed, affine(sp=1.25), 1.5), iso(moving, affine(), 1.5))
        assert f["translation_mm"] == pytest.approx([6, -4, 2], abs=1.2)
        assert f["rms_mm"] < 1.5


class TestHorn:
    def test_a_known_rigid_motion_is_recovered(self):
        rng = np.random.default_rng(1)
        pts = rng.uniform(-100, 100, (12, 3))
        R = register.rodrigues(np.radians([5, -8, 12]))
        t = np.array([20.0, -35.0, 410.0])
        moved = pts @ R.T + t
        f = register.horn_fit(pts, moved, np.ones(12))
        m = np.array(f["matrix"])
        assert np.allclose(m[:3, :3], R, atol=1e-9)
        assert np.allclose(m[:3, 3], t, atol=1e-6)
        assert f["rms_mm"] < 1e-6

    def test_three_points_suffice(self):
        pts = np.array([[27.0, 35, -5], [-37, 35, -5], [0, -42, 11]])
        f = register.horn_fit(pts, pts + [6, -4, -3])
        assert f is not None and np.array(f["matrix"])[:3, 3] == pytest.approx([6, -4, -3])

    def test_collinear_or_too_few_points_are_refused(self):
        assert register.horn_fit([[0, 0, 0], [1, 0, 0]], [[0, 0, 0], [1, 0, 0]]) is None
        line = [[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]]
        assert register.horn_fit(line, line) is None


class TestReferences:
    def test_structure_classes(self):
        assert register.structure_class("vertebrae_L1") == "bone"
        assert register.structure_class("trachea") == "airway"
        assert register.structure_class("inferior_vena_cava") == "vessel"
        assert register.structure_class("iliac_vena_left") == "vessel"
        assert register.structure_class("kidney_left") == "organ"
        for never in ("small_bowel", "colon", "stomach", "urinary_bladder", "gallbladder", "kidney_cyst_left"):
            assert register.structure_class(never) is None

    def test_truncated_structures_are_untrusted(self):
        box = lambda size, ml=50.0: {"ml": ml, "size": size, "samples": [[0, 0, 0]]}  # noqa: E731
        c = register.candidates({"femur_left": box([40, 40, 300]), "aorta": box([30, 30, 300])},
                                {"femur_left": box([40, 40, 150]), "aorta": box([30, 30, 290])})
        by = {x["name"]: x for x in c}
        assert not by["femur_left"]["trusted"] and by["aorta"]["trusted"]

    def test_a_trusted_structure_further_away_beats_a_truncated_one_underfoot(self):
        cands = [{"name": "skull", "trusted": False, "fixed_samples": [[0, 0, 0]], "moving_samples": [[0, 0, 0]]},
                 {"name": "vertebrae_C1", "trusted": True, "fixed_samples": [[0, 0, 30]], "moving_samples": [[0, 0, 30]]}]
        fits = {"skull": {"improvement": 0.99}, "vertebrae_C1": {"improvement": 0.97}}
        name, _fit, dist = register.choose_reference([0, 0, 1], "fixed", cands, fits)
        assert name == "vertebrae_C1" and dist == pytest.approx(29)
        fits["vertebrae_C1"]["improvement"] = 0.5            # did not converge: the next one
        assert register.choose_reference([0, 0, 1], "fixed", cands, fits)[0] == "skull"

    def test_all_candidates_measured_at_once_agree_with_one_at_a_time(self):
        rng = np.random.default_rng(3)
        cands = [{"name": f"s{i}", "trusted": bool(i % 2), "fixed_samples": rng.normal(i * 20, 5, (n, 3)).tolist()}
                 for i, n in enumerate((1, 64, 7, 30))]
        cands.append({"name": "empty", "trusted": True, "fixed_samples": []})
        index = register.sample_index(cands)
        fits = {c["name"]: {"improvement": 0.95} for c in cands}
        for point in rng.normal(30, 30, (20, 3)):
            got = register.nearest_distances(point, index)
            assert set(got) == {"s0", "s1", "s2", "s3"}
            for c in cands[:4]:
                assert got[c["name"]] == pytest.approx(register.nearest_distance(point, c["fixed_samples"]))
            assert (register.choose_reference(point, "fixed", cands, fits, distances=got)
                    == register.choose_reference(point, "fixed", cands, fits))

    def test_register_pair_on_two_structures(self):
        """End to end on synthetic labels: two L-shapes, a known motion, both found."""
        a = shape()
        b = shape((0, 0, 0), dims=DIMS)
        fixed = np.zeros(DIMS, np.uint8)
        moving = np.zeros(DIMS, np.uint8)
        fixed[a > 0] = 1                                   # "vertebrae_L1"
        moving[shape((-4, 6, 2)) > 0] = 1
        names = {1: "vertebrae_L1"}
        out = register.register_pair((fixed, affine(), names), (moving, affine(), names),
                                     {"min_structure_ml": 0.1, "iso_mm": 2.0, "pad_mm": 24.0})
        f = out["structures"]["vertebrae_L1"]
        assert f["translation_mm"] == pytest.approx([4, -6, -2], abs=1.2)
        assert f["trusted"]
        del b
