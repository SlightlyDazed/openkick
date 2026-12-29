"""Engine v2.3, lumbar share: the share has one home, the default does not change by accident,
v2.1 is reproduced exactly, and the "heading" lean is the same whichever way the person faces."""
import inspect
import json
from pathlib import Path

import numpy as np
import pytest

from openkick.multiview import export, lumbar
from openkick.multiview import opensim_job

R = pytest.importorskip("scipy.spatial.transform").Rotation


def coords_for(heading_deg, tilt_deg, list_deg=0.0):
    """OpenSim pelvis coordinates (tilt, list, rotation) of a pelvis that first turns to
    `heading_deg` about the vertical and then leans `tilt_deg` forward in its own frame."""
    rot = R.from_euler("YXZ", np.radians(np.column_stack(np.broadcast_arrays(heading_deg, list_deg, tilt_deg))))
    t, l, r = np.degrees(rot.as_euler("ZXY")).T
    return t, l, r


def first_solve(n=200, heading=0.0, seed=0):
    """A .mot of the first solve: the person bends forward and back up (lean 0..40°)."""
    rng = np.random.default_rng(seed)
    lean = 20 - 20 * np.cos(np.linspace(0, 4 * np.pi, n))
    t, l, r = coords_for(np.broadcast_to(heading, n), lean)
    hip = 10 + 1.5 * lean + rng.normal(0, 0.5, n)
    return {"time": np.arange(n) / 30, "pelvis_tilt": t, "pelvis_list": l, "pelvis_rotation": r,
            lumbar.LUMBAR: np.zeros(n), "hip_flexion_r": hip, "hip_flexion_l": hip + 1}, lean


def test_share_has_one_home():
    assert lumbar.SHARE == 0.5
    assert export.LUMBAR_SHARE is lumbar.SHARE
    for f in (export.bend_lumbar, export.run_opensim):
        defaults = {k: v.default for k, v in inspect.signature(f).parameters.items()}
        assert lumbar.SHARE in defaults.values()
        assert lumbar.DEFAULT_MODE in defaults.values()
    assert inspect.signature(lumbar.lumbar_target).parameters["share"].default == lumbar.SHARE


def test_default_mode_needs_an_approved_validation():
    """"heading" becomes the default only with an approved validation on new participants."""
    assert lumbar.DEFAULT_MODE in lumbar.MODES
    approved = Path(__file__).resolve().parents[1] / "docs" / "validation" / "lumbar_heading_approved.json"
    if lumbar.DEFAULT_MODE != "legacy_v21":
        assert approved.exists() and json.loads(approved.read_text()).get("approved") is True


def test_legacy_is_v21_exactly():
    col, _ = first_solve(heading=35.0)
    trunk = col["pelvis_tilt"] + col[lumbar.LUMBAR]                 # v2.1, copied as it was
    hip = (col["hip_flexion_r"] + col["hip_flexion_l"]) / 2
    upright = hip <= np.nanpercentile(hip, 10)
    v21 = 0.5 * (trunk - np.nanmedian(trunk[upright]))
    out = lumbar.lumbar_target(col, "legacy_v21")
    assert out.meta["applied"] and np.array_equal(out.target, v21)


def test_off_and_missing_columns_leave_the_first_solve():
    col, _ = first_solve()
    assert lumbar.lumbar_target(col, "off").target is None
    assert lumbar.lumbar_target(col, "heading", share=0).target is None
    del col["pelvis_rotation"]
    assert lumbar.lumbar_target(col, "heading").target is None
    with pytest.raises(ValueError):
        lumbar.lumbar_target(col, "sideways")


@pytest.mark.parametrize("heading", [0, 30, 60, 90, 135, 180, -150, -90])
def test_heading_lean_does_not_depend_on_direction(heading):
    col, lean = first_solve(heading=float(heading))
    assert np.allclose(lumbar.sagittal_tilt(col["pelvis_tilt"], col["pelvis_list"], col["pelvis_rotation"]), lean, atol=1e-9)
    ref = lumbar.lumbar_target(first_solve(heading=0.0)[0], "heading").target
    assert np.allclose(lumbar.lumbar_target(col, "heading").target, ref, atol=1e-9)
    if abs(heading) >= 60:      # the v2.1 lean is wrong when the person does not face +X
        assert not np.allclose(lumbar.lumbar_target(col, "legacy_v21").target, ref, atol=1.0)


def test_heading_ramp_and_wrap_through_180():
    n = 300
    heading = np.linspace(-170, 530, n)                          # turns twice, crossing ±180°
    lean = 15 + 10 * np.sin(np.linspace(0, 6 * np.pi, n))
    t, l, r = coords_for(heading, lean, list_deg=3.0)
    r_wrapped = (r + 180) % 360 - 180
    for rot in (r, r_wrapped, np.degrees(np.unwrap(np.radians(r)))):
        assert np.allclose(lumbar.sagittal_tilt(t, l, rot), lean, atol=1e-9)


def test_nan_frames_stay_nan_and_all_nan_does_nothing():
    col, _ = first_solve()
    col["pelvis_tilt"][50:60] = np.nan
    out = lumbar.lumbar_target(col, "heading")
    assert np.isnan(out.target[50:60]).all() and np.isfinite(out.target[:50]).all()
    for k in ("pelvis_tilt", "pelvis_list", "pelvis_rotation"):
        col[k][:] = np.nan
    assert lumbar.lumbar_target(col, "heading").target is None


def test_no_upright_frame_is_flagged():
    """Cycling: the hip never extends, so the 'upright' baseline is not upright."""
    col, _ = first_solve()
    col["hip_flexion_r"] = col["hip_flexion_r"] + 60
    col["hip_flexion_l"] = col["hip_flexion_l"] + 60
    assert lumbar.lumbar_target(col, "heading").meta["upright_found"] is False
    assert lumbar.lumbar_target(first_solve()[0], "heading").meta["upright_found"] is True


def test_convention_matches_the_opensim_model():
    """The pelvis of Pose2Sim's model turns exactly as scipy's intrinsic Z-X-Y."""
    osim = pytest.importorskip("opensim")
    Pose2Sim = pytest.importorskip("Pose2Sim")
    osim.Logger.setLevelString("error")
    model = osim.Model(str(Path(Pose2Sim.__file__).parent / "OpenSim_Setup" / "Model_Pose2Sim_simple.osim"))
    state = model.initSystem()
    cs = model.getCoordinateSet()
    pelvis = model.getBodySet().get("pelvis")
    rng = np.random.default_rng(1)
    for tilt, lst, rot in rng.uniform([-40, -20, -180], [40, 20, 180], (20, 3)):
        for name, v in (("pelvis_tilt", tilt), ("pelvis_list", lst), ("pelvis_rotation", rot)):
            cs.get(name).setValue(state, float(np.radians(v)), False)
        model.realizePosition(state)
        M = pelvis.getTransformInGround(state).R()
        got = np.array([[M.get(i, j) for j in range(3)] for i in range(3)])
        want = R.from_euler("ZXY", np.radians([tilt, lst, rot])).as_matrix()
        assert np.allclose(got, want, atol=1e-9)


def test_job_passes_the_mode_and_reports_it(tmp_path, monkeypatch):
    seen = {}

    def fake_run(folder, trc, h, m, lumbar_mode, lumbar_share):
        seen.update(mode=lumbar_mode, share=lumbar_share)
        kin = Path(folder) / "kinematics"
        kin.mkdir(parents=True)
        (kin / "lumbar.json").write_text(json.dumps({"mode": lumbar_mode, "share": lumbar_share}))
        return {"osim": [], "mot": [], "dir": kin}

    monkeypatch.setattr(export, "run_opensim", fake_run)
    opensim_job.main([str(tmp_path), "x.trc", "1.7", "--lumbar", "heading", "--share", "0.75"])
    assert seen == {"mode": "heading", "share": 0.75}
    opensim_job.main([str(tmp_path / "b"), "x.trc", "1.7"])
    assert seen == {"mode": lumbar.DEFAULT_MODE, "share": lumbar.SHARE}
