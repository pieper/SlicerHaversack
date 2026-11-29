"""batch.py: which series run, where results go, what is already done, and the summaries.

Standard library only:  python -m pytest HaversackSegment/Testing/Python/test_batch.py
"""
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from HaversackSegmentLib import batch  # noqa: E402

PROFILE = batch.load_profile()
RULE = PROFILE["series_rule"]
AXIAL = [1, 0, 0, 0, 1, 0]


def tags(**kw):
    t = {"modality": "CT", "sop_class": "1.2.840.10008.5.1.4.1.1.2", "image_type": ["ORIGINAL", "PRIMARY", "AXIAL"],
         "series_description": "ABD PELVIS 5mm", "iop": AXIAL, "n_instances": 80, "kernel": "B30f"}
    t.update(kw)
    return t


class TestSeriesRule:
    def test_an_axial_ct_runs(self):
        ok, reasons, notes = batch.classify_series(tags(), RULE)
        assert ok and not reasons and "kernel=B30f" in notes

    @pytest.mark.parametrize("override, reason", [
        ({"image_type": ["ORIGINAL", "PRIMARY", "LOCALIZER"]}, "localizer"),
        ({"series_description": "Topogram 0.6 T20f"}, "localizer"),
        ({"modality": "SR"}, "modality=SR"),
        ({"sop_class": "1.2.840.10008.5.1.4.1.1.7"}, "sop_class=1.2.840.10008.5.1.4.1.1.7"),
        ({"iop": [1, 0, 0, 0, 0, -1]}, "orientation=coronal"),
        ({"iop": [0, 1, 0, 0, 0, -1]}, "orientation=sagittal"),
        ({"n_instances": 3}, "too_few_slices=3"),
        ({"series_description": "VNC 1mm"}, "spectral=vnc"),
        ({"series_description": "AX MIP 10mm"}, "reformat=mip"),
        # seen in the study's own exports
        ({"series_description": "AX MIPS", "image_type": ["DERIVED", "SECONDARY", "OTHER", "CSA MIP THIN"]},
         "reconstruction (DERIVED\\SECONDARY)"),
        ({"series_description": "ABP COR 3 MM", "image_type": ["DERIVED", "SECONDARY", "REFORMATTED", "AVERAGE"]},
         "reconstruction (DERIVED\\SECONDARY)"),
        ({"series_description": "CR Vessel Suppress", "image_type": ["DERIVED", "SECONDARY", "C2001"]},
         "reconstruction (DERIVED\\SECONDARY)"),
        ({"series_description": "Recon 5: CHEST QC", "image_type": ["ORIGINAL", "PRIMARY", "AXIAL", "GSI MD"]},
         "spectral=material_density"),
        # named as a sagittal/coronal/MIP reconstruction, whatever the geometry tags say
        ({"series_description": "CHEST 2.5MM SAGITTAL"}, "reformat=sagittal"),
        ({"series_description": "cor neck"}, "reformat=coronal"),
        ({"series_description": "AX MIPS"}, "reformat=mip"),
        ({"iop_last": [1, 0, 0, 0, 0, -1]}, "orientation=coronal"),          # a series mixing planes
    ])
    def test_what_does_not_run_and_why(self, override, reason):
        ok, reasons, _ = batch.classify_series(tags(**override), RULE)
        assert not ok and reasons == [reason]

    def test_reconstructions_can_be_allowed_by_the_profile(self):
        rule = dict(RULE, reject_derived_secondary=False)
        ok, _, notes = batch.classify_series(tags(image_type=["DERIVED", "SECONDARY", "AXIAL"]), rule)
        assert ok and "derived_secondary" in notes

    @pytest.mark.parametrize("description, image_type", [
        ("PV 5 Soft AbdPel", ["DERIVED", "PRIMARY", "AXIAL", "CT_SOM5 SPI"]),     # Siemens' primary axial
        ("ABP CA-FU PV 5 MM STND", ["ORIGINAL", "PRIMARY", "AXIAL"]),
        ("CORONARY CTA 0.6", ["ORIGINAL", "PRIMARY", "AXIAL"]),                    # not "COR"
        ("CHEST QC", ["ORIGINAL", "PRIMARY", "AXIAL", "GSI QC"]),                  # GE's 70 keV-like default
    ])
    def test_axial_primaries_run(self, description, image_type):
        ok, reasons, _ = batch.classify_series(tags(series_description=description, image_type=image_type), RULE)
        assert ok, reasons

    def test_without_landmarks_the_thinnest_soft_tissue_series_is_tracked(self):
        s = [dict(study_uid="st", series_uid="5mm", slice_thickness="5", n_instances=80, series_number=2,
                  eligible=True),
             dict(study_uid="st", series_uid="1mm-lung", slice_thickness="1", kernel="B70f LUNG", n_instances=400,
                  series_number=4, eligible=True),
             dict(study_uid="st", series_uid="1mm", slice_thickness="1.0", kernel="B30f", n_instances=400,
                  series_number=3, eligible=True),
             dict(study_uid="st", series_uid="0.6-scout", slice_thickness="0.6", eligible=False),
             dict(study_uid="st2", series_uid="other", slice_thickness="3", eligible=True)]
        assert batch.region_choice(s, {"id": "all", "landmarks": []}, RULE) == {"st": "1mm", "st2": "other"}

    def test_each_region_is_tracked_on_the_series_that_shows_it(self):
        # a study split by region: neck thins (the thinnest), a chest series, an abdomen-pelvis
        # 5 mm; later a 1 mm abdomen-pelvis beside the 5 mm, and a study with no pelvis at all
        chest = {"id": "chest", "landmarks": ["lung_upper_lobe_left", "heart", "scapula_left"]}
        abdomen = {"id": "abdomen", "landmarks": ["liver", "kidney_left", "hip_left"]}
        def ser(study, uid, mm, **ml):
            return dict(study_uid=study, series_uid=uid, slice_thickness=mm, n_instances=300, eligible=True,
                        landmarks_ml=ml)
        s = [ser("s1", "neck", "1.25", lung_upper_lobe_left=300, scapula_left=150),
             ser("s1", "chest", "2.5", lung_upper_lobe_left=1500, heart=600, scapula_left=160, liver=900),
             ser("s1", "abdpel5", "5", lung_upper_lobe_left=100, heart=150, liver=1800, kidney_left=170, hip_left=600),
             ser("s2", "abdpel1", "1", liver=1700, kidney_left=165, hip_left=590),
             ser("s2", "abdpel5b", "5", liver=1750, kidney_left=170, hip_left=600),
             ser("s3", "chestonly", "1", lung_upper_lobe_left=1480, heart=590, scapula_left=158, liver=500)]
        assert batch.region_choice(s, chest, RULE) == {"s1": "chest", "s3": "chestonly"}
        assert batch.region_choice(s, abdomen, RULE) == {"s1": "abdpel5", "s2": "abdpel1"}
        # one exam day exported as a study per region (neck, chest, abdomen-pelvis): one time point
        day = [dict(x, study_uid=f"{x['study_uid']}-{x['series_uid']}", study_date="20200101") for x in s[:3]]
        assert batch.region_choice(day, chest, RULE) == {"20200101": "chest"}
        assert batch.region_choice(day, abdomen, RULE) == {"20200101": "abdpel5"}
        profile = {"categories": {"mediastinal": {}, "abdominopelvic": {}},
                   "tracking_regions": [dict(chest, categories=["mediastinal"]),
                                        dict(abdomen, categories=["abdominopelvic"])]}
        assert batch.region_of(profile) == {"mediastinal": "chest", "abdominopelvic": "abdomen"}
        assert batch.tracking_dir("/o", "P1", "chest").parts[-3:] == ("P1", "tracking", "chest")


REC = {"patient_id": "LNQ 001/x", "study_uid": "1.2.3", "study_date": "20220715", "accession": "A12345",
       "series_uid": "1.2.3.4", "series_number": "3", "series_description": "Abd/Pel 1.0 B30f"}


class TestLayoutAndState:
    def test_folders_are_safe_and_deterministic(self, tmp_path):
        d = batch.series_dir(tmp_path, REC)
        assert d == batch.series_dir(tmp_path, dict(REC))
        assert d.relative_to(tmp_path).parts[:3] == ("subjects", "LNQ_001_x", "20220715_A12345")
        assert d.name.startswith("003_Abd_Pel_1.0_B30f_")

    def test_pending_models(self, tmp_path):
        tasks = ["lnq:mediastinal-v1", "ts.v3:total", "cads:organs"]
        st = batch.new_state(REC, True)
        assert batch.pending_models(st, tmp_path, tasks) == tasks
        batch.record_model(st, "lnq:mediastinal-v1", "ok", done={"present": [1]})
        (tmp_path / batch.task_file("lnq:mediastinal-v1")).write_text("x")
        batch.record_model(st, "ts.v3:total", "ok")            # but its file is gone
        batch.record_model(st, "cads:organs", "failed", message="boom")
        assert batch.pending_models(st, tmp_path, tasks) == ["ts.v3:total"]
        assert batch.pending_models(st, tmp_path, tasks, retry_failed=True) == ["ts.v3:total", "cads:organs"]
        assert batch.series_status(st, tmp_path, tasks) == "partial"
        (tmp_path / batch.task_file("ts.v3:total")).write_text("x")
        assert batch.series_status(st, tmp_path, tasks) == "partial"          # not measured yet
        st["stats"] = {"status": "ok"}
        assert batch.series_status(st, tmp_path, tasks) == "done, 1 failed"
        assert batch.series_status(st, tmp_path, tasks[:2]) == "done"
        assert batch.series_status(st, tmp_path, ["cads:organs"]) == "failed"

    def test_state_round_trip_is_atomic(self, tmp_path):
        st = batch.new_state(REC, True, notes=["kernel=B30f"])
        batch.save_state(tmp_path, st)
        assert batch.load_state(tmp_path) == json.loads(json.dumps(st))
        assert not list(tmp_path.glob("*.partial"))

    def test_analysis_and_stats_follow_their_inputs(self, tmp_path):
        st = batch.new_state(REC, True)
        assert not batch.analysis_needed(st, tmp_path, PROFILE)          # nothing to analyze yet
        f = tmp_path / batch.task_file("lnq:mediastinal-v1")
        f.write_text("labels")
        batch.record_model(st, "lnq:mediastinal-v1", "ok")
        assert batch.analysis_needed(st, tmp_path, PROFILE)
        st["analysis"] = {"status": "ok", "inputs": batch.file_signature(batch.analysis_inputs(tmp_path, PROFILE))}
        (tmp_path / "analysis.json").write_text("{}")
        assert not batch.analysis_needed(st, tmp_path, PROFILE)
        f.write_text("labels, re-run")                                    # a new output: analyze again
        assert batch.analysis_needed(st, tmp_path, PROFILE)
        assert batch.stats_needed(st, tmp_path, PROFILE)


class TestRows:
    def test_vectors_become_columns(self):
        row = batch.flatten_stats({"volume_cm3": 2.5, "centroid_ras": (1, 2, 3), "obb_direction_ras_x": [1, 0, 0],
                                   "principal_moments": (4, 5, 6)})
        assert row == {"volume_cm3": 2.5, "centroid_ras_r": 1, "centroid_ras_a": 2, "centroid_ras_s": 3,
                       "obb_direction_ras_x_r": 1, "obb_direction_ras_x_a": 0, "obb_direction_ras_x_s": 0,
                       "principal_moments_0": 4, "principal_moments_1": 5, "principal_moments_2": 6}

    def test_coverage(self):
        chest = batch.coverage_flags(["lung_upper_lobe_left", "scapula_left", "liver"])
        assert chest["chest_in_fov"] and chest["axilla_in_fov"] and not chest["inguinal_in_fov"]
        assert batch.coverage_flags(["femur_left", "hip_left"])["inguinal_in_fov"] == 1


def _series(out, rec, models_ok, stats_rows, analysis):
    sdir = batch.series_dir(out, rec)
    st = batch.new_state(rec, True)
    for t in models_ok:
        batch.record_model(st, t, "ok")
        (sdir / batch.task_file(t)).parent.mkdir(parents=True, exist_ok=True)
        (sdir / batch.task_file(t)).write_text("x")
    st["stats"] = {"status": "ok"}
    batch.save_state(sdir, st)
    base = batch.series_columns(rec)
    batch.write_csv(sdir / "stats.csv", [{**base, **r} for r in stats_rows], batch.BASE_COLUMNS)
    batch.write_json(sdir / "analysis.json", analysis)
    return sdir


class TestSummaries:
    def test_rebuild_with_the_clinical_sheet(self, tmp_path):
        r1 = dict(REC)
        r2 = dict(REC, study_uid="1.2.4", study_date="20230115", accession="A2", series_uid="1.2.4.5")
        ok = ["lnq:mediastinal-v1", "lnq:axillary-v1", "ts.v3:total"]
        for rec, med in ((r1, 12.0), (r2, 4.0)):
            _series(tmp_path, rec, ok,
                    [{"model": "lnq:mediastinal-v1", "role": "nodes", "structure": "mediastinal", "volume_cm3": med},
                     {"model": "ts.v3:total", "role": "organs", "structure": "spleen", "volume_cm3": 410.0}],
                    {"categories": {"mediastinal": {"n_nodes": 3, "largest_ml": med / 2, "n_specks": 1}},
                     "organs": {"ts.v3:total": {"spleen": {"node_overlap_ml": 1.5, "minus_nodes_ml": 408.5}}},
                     "coverage": batch.coverage_flags(["lung_upper_lobe_left", "liver"]),
                     "agreement": [{"organ": "spleen", "model_a": "ts.v3:total", "model_b": "cads:organs",
                                    "dice": 0.93}]})
        clinical = tmp_path / "clinical.csv"
        clinical.write_text("Accession Number,iwCLL SPD,Overall response\nA12345,3400,SD\nA2,1800,PR\n")
        counts = batch.rebuild_summaries(tmp_path, PROFILE, clinical)
        assert counts["series"] == 2 and counts["clinical_matched"] == 2 and not counts["problems"]
        rows = {r["accession"]: r for r in batch.read_csv(tmp_path / "summary_series.csv")}
        assert rows["A12345"]["mediastinal_ml"] == "12" and rows["A2"]["days_from_baseline"] == "184"
        assert rows["A12345"]["axillary_ml"] == "0"               # ran, found nothing
        assert rows["A12345"]["abdominopelvic_ml"] == ""          # did not run
        assert rows["A2"]["total_node_ml"] == "4"
        assert rows["A2"]["spleen_ml__ts_v3_total"] == "410"
        assert rows["A2"]["spleen_node_overlap_ml__ts_v3_total"] == "1.5"
        assert rows["A2"]["clin_iwCLL_SPD"] == "1800" and rows["A2"]["clin_Overall_response"] == "PR"
        assert rows["A2"]["inguinal_region_in_fov"] == "0"
        subject = batch.subject_dir(tmp_path, REC["patient_id"]) / "LNQ_001_x.csv"
        assert len(batch.read_csv(subject)) == 4
        assert batch.read_csv(tmp_path / "agreement.csv")[0]["dice"] == "0.93"

        from HaversackSegmentLib import dashboard
        data = dashboard.build_data(tmp_path, PROFILE)
        assert [r["cats"]["mediastinal"] for r in data["series"]] == [12.0, 4.0]
        assert data["clinical"] == ["clin_iwCLL_SPD"]              # numeric columns only
        assert data["series"][1]["clin_text"] == {"clin_Overall_response": "PR"}
        assert data["agreement"][0]["mean"] == pytest.approx(0.93)
        html = dashboard.build_html(tmp_path, PROFILE)
        assert "echarts" in html and "A12345" in html and "%%" not in html
        assert "cdn" not in html.split("<script>", 2)[1][:200].lower()   # the library is inlined

    def test_a_series_not_measured_yet_takes_its_volumes_from_the_analysis(self, tmp_path):
        # segmented on the cluster, Segment Statistics not run yet: analyze.py counted the same
        # voxels; a category it has no record of is blank, not "found nothing"
        _series(tmp_path, REC, ["lnq:mediastinal-v1", "lnq:axillary-v1", "ts.v3:total"], [],
                {"categories": {"mediastinal": {"total_ml": 9.5, "n_nodes": 3, "largest_ml": 6.0, "n_specks": 0}},
                 "organs": {"ts.v3:total": {"spleen": {"ml": 410.0, "node_overlap_ml": 0.0,
                                                       "minus_nodes_ml": 410.0}}}})
        batch.rebuild_summaries(tmp_path, PROFILE)
        row = batch.read_csv(tmp_path / "summary_series.csv")[0]
        assert row["mediastinal_ml"] == "9.5" and row["total_node_ml"] == "9.5"
        assert row["axillary_ml"] == ""
        assert row["spleen_ml__ts_v3_total"] == "410" and row["mediastinal_nodes"] == "3"

    def test_a_clinical_sheet_without_accession_numbers_is_reported(self, tmp_path):
        p = tmp_path / "c.csv"
        p.write_text("Patient,SPD\n1,2\n")
        assert batch.read_clinical(p)[1]


def test_results_back_through_dropbox_are_not_stale(tmp_path):
    """Dropbox keeps modification times to the second: an analysis done on the cluster must still
    count as current on the workstation after the round trip; a real change must not."""
    sdir = tmp_path / "s"
    sdir.mkdir()
    f = sdir / batch.task_file("lnq:mediastinal-v1")
    f.write_bytes(b"x" * 100)
    os.utime(f, ns=(1_764_300_000_123_456_789, 1_764_300_000_123_456_789))
    sig = batch.file_signature([f])
    (sdir / "analysis.json").write_text("{}")
    state = {"analysis": {"status": "ok", "inputs": json.loads(json.dumps(sig))}}
    profile = batch.load_profile()
    os.utime(f, ns=(1_764_300_000_000_000_000, 1_764_300_000_000_000_000))   # truncated to the second
    assert not batch.analysis_needed(state, sdir, profile)
    f.write_bytes(b"y" * 101)                                                # new content
    assert batch.analysis_needed(state, sdir, profile)
    assert batch.same_files(sig, sig) and not batch.same_files(sig, {}) and not batch.same_files(None, sig)


def test_a_later_pull_keeps_the_workstations_measurements(tmp_path):
    """The cluster's series.json replaces the workstation's on every pull: the Segment Statistics
    record survives in stats.json, and only new model results make a series need measuring again."""
    sdir = tmp_path / "s"
    sdir.mkdir()
    profile = batch.load_profile()
    task = "lnq:mediastinal-v1"
    (sdir / batch.task_file(task)).write_bytes(b"x" * 100)
    (sdir / "ct.nrrd").write_bytes(b"c" * 100)
    cluster = {"eligible": True, "models": {task: {"status": "ok"}}, "analysis": {}, "stats": {}}
    state = json.loads(json.dumps(cluster))
    (sdir / "stats.csv").write_text("x\n")
    batch.record_stats(sdir, state, {"status": "ok",
                                     "inputs": batch.file_signature(batch.stats_inputs(sdir, profile))})
    assert not batch.stats_needed(state, sdir, profile)
    batch.save_state(sdir, cluster)                                         # the pull
    assert not batch.stats_needed(batch.load_state(sdir), sdir, profile)
    assert batch.series_status(batch.load_state(sdir), sdir, [task]) == "done"
    retried = "lnq:axillary-v1"                                             # a retry's result arrives
    (sdir / batch.task_file(retried)).write_bytes(b"y" * 50)
    cluster["models"][retried] = {"status": "ok"}
    batch.save_state(sdir, cluster)
    assert batch.stats_needed(batch.load_state(sdir), sdir, profile)
