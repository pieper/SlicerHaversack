"""The cluster runner (``cluster/``): staging DICOM without Slicer, one series' segmentation with a
stand-in haversack, the lock that keeps two arrays off one series, and the status/ETA arithmetic.
Needs numpy, scipy, SimpleITK and pydicom (haversack's environment has them all)."""
import json
import os
import stat
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("scipy")
pytest.importorskip("SimpleITK")
pydicom = pytest.importorskip("pydicom")

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "HaversackSegment"))
sys.path.insert(0, str(REPO / "cluster"))

import segment  # noqa: E402
import stage  # noqa: E402
import status  # noqa: E402
from HaversackSegmentLib import batch  # noqa: E402

PROFILE = batch.load_profile()


def write_series(folder, number, desc, n, *, iop=(1, 0, 0, 0, 1, 0), image_type=("ORIGINAL", "PRIMARY", "AXIAL")):
    from pydicom.dataset import Dataset, FileMetaDataset
    from pydicom.uid import ExplicitVRLittleEndian, generate_uid
    folder.mkdir(parents=True)
    series = generate_uid()
    for i in range(n):
        ds = Dataset()
        ds.file_meta = FileMetaDataset()
        ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        ds.file_meta.MediaStorageSOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.file_meta.MediaStorageSOPInstanceUID = ds.SOPInstanceUID = generate_uid()
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.2"
        ds.PatientID, ds.StudyInstanceUID, ds.SeriesInstanceUID = "P9", "1.2.3", series
        ds.StudyDate, ds.AccessionNumber, ds.SeriesNumber, ds.SeriesDescription = "20240102", "A9", number, desc
        ds.Modality, ds.ImageType, ds.ImageOrientationPatient = "CT", list(image_type), list(iop)
        ds.ImagePositionPatient = [-32, -32, 3.0 * (n - 1 - i)]          # written out of order on purpose
        ds.PixelSpacing, ds.SliceThickness, ds.Rows, ds.Columns = [2, 2], 3, 32, 32
        ds.SamplesPerPixel, ds.PhotometricInterpretation = 1, "MONOCHROME2"
        ds.BitsAllocated, ds.BitsStored, ds.HighBit, ds.PixelRepresentation = 16, 16, 15, 1
        ds.RescaleIntercept, ds.RescaleSlope = -1024, 1
        ds.PixelData = np.full((32, 32), 1024 + i, dtype=np.int16).tobytes()
        ds.save_as(str(folder / f"{i:03d}.dcm"), enforce_file_format=True)


@pytest.fixture
def staged(tmp_path):
    dicom = tmp_path / "dicom"
    write_series(dicom / "a", 3, "ABD 3mm", 24)
    write_series(dicom / "b", 4, "COR 3mm", 24, iop=(1, 0, 0, 0, 0, -1), image_type=("DERIVED", "SECONDARY"))
    write_series(dicom / "c", 1, "Topogram", 1, image_type=("ORIGINAL", "PRIMARY", "LOCALIZER"))
    out = tmp_path / "batch"
    res = stage.stage(dicom, out, PROFILE, workers=1, log=lambda m: None)
    return out, res


def test_stage_writes_what_the_module_expects(staged):
    import SimpleITK as sitk
    out, res = staged
    assert res == {"series": 1, "failed": 0, "held": 0}
    rows = status.series_rows(out)
    assert len(rows) == 1 and rows[0]["series_dir"].startswith("subjects/P9/20240102_A9/003_ABD_3mm_")
    sdir = out / rows[0]["series_dir"]
    st = batch.load_state(sdir)
    assert st["eligible"] and st["series"]["accession"] == "A9"
    img = sitk.ReadImage(str(sdir / "ct.nrrd"))
    arr = sitk.GetArrayFromImage(img)
    assert img.GetSize() == (32, 32, 24) and img.GetPixelIDTypeAsString() == "16-bit signed integer"
    assert list(arr[:, 0, 0]) == list(range(23, -1, -1))           # sorted along the normal, rescaled
    index = {r["series_description"]: r for r in batch.read_csv(out / "manifest" / "series_index.csv")}
    assert index["COR 3mm"]["decision"] == "skip" and "SECONDARY" in index["COR 3mm"]["why"]
    assert index["Topogram"]["why"] == "localizer"
    assert stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=lambda m: None)["series"] == 1  # re-run
    assert batch.load_state(sdir)["staged_files"] == 24


def test_a_series_that_gained_files_is_staged_again(staged):
    """Staged while its download was still running: more files later -> ct.nrrd rebuilt, and the
    results computed from the incomplete volume dropped."""
    import shutil
    import SimpleITK as sitk
    out, _ = staged
    sdir = out / status.series_rows(out)[0]["series_dir"]
    st = batch.load_state(sdir)
    batch.record_model(st, "lnq:mediastinal-v1", "ok")
    st["staged_files"] = 20                                         # as if 4 files were still on their way
    batch.save_state(sdir, st)
    messages = []
    stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=messages.append)
    st = batch.load_state(sdir)
    assert any("20 -> 24 files" in m for m in messages)
    assert st["models"] == {} and st["staged_files"] == 24
    assert sitk.ReadImage(str(sdir / "ct.nrrd")).GetSize()[2] == 24
    shutil.rmtree(out.parent / "dicom" / "c")                       # fewer series is fine too
    assert stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=lambda m: None)["series"] == 1


FAKE = '''#!{python}
import json, sys
sys.path.insert(0, {repo!r})
import SimpleITK as sitk, numpy as np
from HaversackSegmentLib import analyze
a = sys.argv[1:]
task, out = a[a.index("--task") + 1], a[a.index("-o") + 1]
if task == "cads:organs":
    print("Error: no weights", file=sys.stderr); sys.exit(1)
ct = sitk.ReadImage(a[1])
lab = np.zeros(sitk.GetArrayFromImage(ct).shape, np.uint8)
lab[5:12, 10:20, 10:20] = 1
name = "mediastinal_ln" if task.startswith("lnq") else "liver"
analyze.write_seg(out, lab, ct, [{{"value": 1, "id": name, "name": name, "color": (1, 1, 1)}}])
print("haversack> " + json.dumps({{"event": "done", "present": [1], "timings": {{"total": 0.1}}}}), file=sys.stderr)
'''


def test_segment_runs_what_is_pending_and_records_it(staged, tmp_path, monkeypatch):
    out, _ = staged
    fake = tmp_path / "haversack"
    fake.write_text(FAKE.format(python=sys.executable, repo=str(REPO / "HaversackSegment")))
    fake.chmod(fake.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("SLURM_JOB_ID", "77")
    tasks = ["lnq:mediastinal-v1", "ts.v3:total", "cads:organs"]
    assert status.pending_spec(out, PROFILE, tasks) == "0"
    segment.segment_series(out, 0, PROFILE, tasks, device="cpu", haversack=str(fake))
    sdir = out / status.series_rows(out)[0]["series_dir"]
    st = batch.load_state(sdir)
    assert {t: e["status"] for t, e in st["models"].items()} == {
        "lnq:mediastinal-v1": "ok", "ts.v3:total": "ok", "cads:organs": "failed"}
    assert "no weights" in st["models"]["cads:organs"]["message"]
    assert st["analysis"]["status"] == "ok" and st["analysis"]["nodes"] == 1
    assert not (sdir / ".segment.lock").exists()
    assert status.pending_spec(out, PROFILE, tasks) == ""                       # done (one failure kept)
    assert status.pending_spec(out, PROFILE, tasks, retry=True) == "0"
    timing = list((out / "manifest" / "timing").glob("*.jsonl"))
    assert len(timing) == 1 and len(timing[0].read_text().splitlines()) == 3
    text = status.report(out, PROFILE, tasks)
    assert "measured, 1 runs" in text and "cads:organs" in text and "failed (1" in text


def test_a_series_held_by_a_running_job_is_skipped(staged, monkeypatch):
    out, _ = staged
    sdir = out / status.series_rows(out)[0]["series_dir"]
    batch.write_json(sdir / ".segment.lock", {"job": "123", "host": "rtx-01"})
    monkeypatch.setenv("SLURM_JOB_ID", "456")
    monkeypatch.setattr(segment, "slurm_job_alive", lambda job: job == "123")
    assert not segment.take_lock(sdir)
    monkeypatch.setattr(segment, "slurm_job_alive", lambda job: False)   # the holder was killed
    assert segment.take_lock(sdir)
    assert json.loads((sdir / ".segment.lock").read_text())["job"] == "456"


def test_cost_fit_and_array_spec():
    recs = [{"litres": L, "seconds": 30 + 5 * L} for L in (20, 40, 60, 80, 100)]
    a, b = status.fit(recs)
    assert a == pytest.approx(30) and b == pytest.approx(5)
    a, b = status.fit([{"litres": 50, "seconds": 300}])
    assert (a, b) == (0.0, 6.0)


def test_pending_spec_compresses_ranges(tmp_path, monkeypatch):
    rows = [{"index": i, "series_dir": f"s{i}", "patient_id": "p", "litres": 1.0} for i in range(8)]
    monkeypatch.setattr(status, "series_rows", lambda out: rows)
    todo = {0, 1, 2, 5, 7}
    monkeypatch.setattr(batch, "load_state", lambda sdir: {"x": os.path.basename(str(sdir))})
    monkeypatch.setattr(batch, "pending_models", lambda st, sdir, tasks, retry=False:
                        [1] if int(st["x"][1:]) in todo else [])
    monkeypatch.setattr(batch, "analysis_needed", lambda st, sdir, profile: False)
    assert status.pending_spec(tmp_path, PROFILE, ["t"]) == "0-2,5,7"
    assert status.pending_spec(tmp_path, PROFILE, ["t"], limit=2) == "0-1"


# ---- staging while the download is still running, and while segment jobs run --------------------


def test_files_rclone_is_still_writing_are_ignored(tmp_path):
    dicom = tmp_path / "dicom"
    write_series(dicom / "a", 3, "ABD 3mm", 24)
    last = sorted((dicom / "a").glob("*.dcm"))[-1]
    last.rename(last.with_name(last.name + ".a1b2c3d4.partial"))         # rclone's in-progress name
    out = tmp_path / "batch"
    stage.stage(dicom, out, PROFILE, workers=1, log=lambda m: None)
    sdir = out / status.series_rows(out)[0]["series_dir"]
    assert batch.load_state(sdir)["staged_files"] == 23


def test_same_count_more_bytes_is_staged_again_and_old_results_deleted(staged):
    """An older rclone (or --inplace) writes under the final name: the count is right before the
    file is complete, so the byte total decides."""
    out, _ = staged
    sdir = out / status.series_rows(out)[0]["series_dir"]
    st = batch.load_state(sdir)
    batch.record_model(st, "lnq:mediastinal-v1", "ok")
    st["analysis"] = {"status": "ok"}
    st["staged_bytes"] -= 1000
    batch.save_state(sdir, st)
    for name in ("lnq-mediastinal-v1.seg.nrrd", "nodes-mediastinal.seg.nrrd", "analysis.json", "stats.csv"):
        (sdir / name).write_text("from the incomplete volume")
    messages = []
    stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=messages.append)
    st = batch.load_state(sdir)
    assert any("staging it again" in m for m in messages)
    assert st["models"] == {} and st["analysis"] == {}
    assert sorted(p.name for p in sdir.iterdir()) == ["ct.nrrd", "series.json"]
    assert status.pending_spec(out, PROFILE, ["lnq:mediastinal-v1"]) == "0"


def test_a_series_a_job_is_segmenting_is_left_for_the_next_stage(staged):
    out, _ = staged
    sdir = out / status.series_rows(out)[0]["series_dir"]
    st = batch.load_state(sdir)
    batch.record_model(st, "lnq:mediastinal-v1", "ok")
    st["staged_files"] = 20
    batch.save_state(sdir, st)
    ct = (sdir / "ct.nrrd").stat().st_mtime_ns
    res = stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=lambda m: None, holder=lambda s: "991")
    st = batch.load_state(sdir)
    assert res["held"] == 1 and (sdir / "ct.nrrd").stat().st_mtime_ns == ct
    assert st["staged_files"] == 20 and st["models"]["lnq:mediastinal-v1"]["status"] == "ok"
    assert len(status.series_rows(out)) == 1                              # still listed
    stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=lambda m: None, holder=lambda s: None)
    st = batch.load_state(sdir)
    assert st["staged_files"] == 24 and st["models"] == {}


def test_manifest_rows_keep_their_numbers_when_series_arrive(staged):
    """An array submitted earlier still finds its series after a later stage run."""
    out, _ = staged
    first = status.series_rows(out)[0]["series_dir"]
    write_series(out.parent / "dicom" / "d", 2, "CHEST 2mm", 24)          # sorts before series 3
    stage.stage(out.parent / "dicom", out, PROFILE, workers=1, log=lambda m: None)
    rows = {r["index"]: r["series_dir"] for r in status.series_rows(out)}
    assert rows[0] == first and "002_CHEST_2mm_" in rows[1]
    assert segment.series_row(out, 0)["series_dir"] == first


def test_a_result_from_a_volume_staged_again_meanwhile_is_not_recorded(staged, monkeypatch):
    import shutil
    out, _ = staged
    sdir = out / status.series_rows(out)[0]["series_dir"]

    def run_model(haversack, ct, task, out_file, device, folds=None):
        shutil.copy(ct, sdir / "new.nrrd")
        os.replace(sdir / "new.nrrd", ct)                                 # stage.py, mid-run
        Path(out_file).write_text("seg")
        return True, {"event": "done"}, ""
    monkeypatch.setattr(segment, "run_model", run_model)
    monkeypatch.setattr(segment, "gpu_name", lambda: "")
    segment.segment_series(out, 0, PROFILE, ["lnq:mediastinal-v1", "ts.v3:total"], device="cpu")
    assert batch.load_state(sdir)["models"] == {}
    assert not (sdir / ".segment.lock").exists()
