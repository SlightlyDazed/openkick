"""Regression tests for scene focal estimation and per-view camera profiles."""

import cv2
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from openkick.multiview.camera_calibration import CalibrationUnavailable, LensProfile, _stationary, estimate_focals
from openkick.multiview.session import Session
from tests.test_multiview import _app, make


def fundamental(focals, xyz_rotation, translation):
    a, b = [LensProfile(1280, 720, f, f, 640, 360) for f in focals]
    Ka, Kb = [p.camera(p)[0] for p in (a, b)]
    x, y, z = translation
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    E = skew @ Rotation.from_euler("xyz", xyz_rotation, degrees=True).as_matrix()
    return np.linalg.inv(Kb).T @ E @ np.linalg.inv(Ka)


def test_different_focals():
    F = fundamental((800., 1150.), [14., -36., 5.], [-1., 0.24, 0.37])
    matrices = estimate_focals(F, [(1280, 720)]*2)
    np.testing.assert_allclose([K[0, 0] for K in matrices], [800, 1150], rtol=.005)


def test_no_focal_constraint_from_parallel_cameras():
    F = fundamental((800., 1150.), [0., 0., 0.], [-1., 0., 0.])
    with pytest.raises(CalibrationUnavailable, match="lens"):
        estimate_focals(F, [(1280, 720)]*2)


def test_zoom_is_detected():
    rng = np.random.default_rng(7)
    pixels = rng.uniform(0, 700, (60, 2))
    descriptors = rng.random((60, 64), dtype=np.float32)
    _stationary([(pixels, descriptors), (pixels.copy(), descriptors)], (1280, 720))
    with pytest.raises(CalibrationUnavailable, match="moving"):
        _stationary([(pixels, descriptors), (pixels * 1.2, descriptors)], (1280, 720))


def test_profile_roundtrip_and_distortion(tmp_path):
    session, _ = make()
    view = session.views[0]
    profile = LensProfile(view.meta.width, view.meta.height, 600, 601, 420, 232, (-.1, .01, 0, 0, 0), "test")
    view.K, view.distortion = profile.camera(view.meta)
    coords = np.array([[.20, .10], [-.28, .07]])
    from openkick.multiview.geometry import normalize
    np.testing.assert_allclose(normalize(view.pixels(coords), view.K, view.distortion), coords, atol=0.00001)
    session.lens_calibration = {"source": "estimated"}
    path = tmp_path/"lens.ok3d"
    session.save(path)
    loaded = Session.load(path, require_videos=False)
    assert loaded.metric_preview
    np.testing.assert_array_equal(loaded.views[0].K, view.K)
    np.testing.assert_array_equal(loaded.views[0].distortion, view.distortion)
    with pytest.raises(ValueError, match="proportions"):
        profile.camera(session.views[1].meta)


def test_setup_forwards_manual_profile_and_uses_preview(monkeypatch):
    app = _app()
    from PySide6.QtWidgets import QDialog
    from openkick.ui.camera_profiles import CameraProfileDialog
    from openkick.ui.multiview import MultiviewWindow

    session, _ = make()
    first = session.views[0].meta
    second = session.views[1].meta
    monkeypatch.setattr("openkick.ui.camera_profiles.probe", lambda path: {"a.mp4": first, "b.mp4": second}[path])
    dialog = CameraProfileDialog(["a.mp4", "b.mp4"])
    for _meta, fields in dialog.fields:
        fields[3].setText("900")
        fields[4].setText("900")
    dialog.accept()
    assert dialog.result() == QDialog.Accepted
    assert [p.focal_x for p in dialog.profiles] == [900, 900]
    session.lens_calibration = {"source": "profile"}
    assert session.metric_preview
    assert MultiviewWindow._metric_hint(session)
    app.processEvents()


def test_build_uses_scene_geometry(monkeypatch):
    from openkick.multiview import build
    from openkick.multiview.camera_calibration import SceneCalibration
    from openkick.multiview.session import Pair

    session, reference = make(noise=0.)
    views = {"a": session.views[0], "b": session.views[1]}
    for path, view in views.items():
        view.meta.path = path
    monkeypatch.setattr(build, "probe", lambda path: views[path].meta)
    monkeypatch.setattr(build.D, "detect", lambda meta, *_args: (
        views[meta.path].t, views[meta.path].xy, views[meta.path].score
    ))
    monkeypatch.setattr(build.D, "camera_motion", lambda *_args, **_kwargs: np.eye(3))
    monkeypatch.setattr(build.D, "is_handheld", lambda *_args: False)

    def synchronize(pair):
        pair.offset = reference["offset"]

    monkeypatch.setattr(Pair, "synchronize", synchronize)
    monkeypatch.setattr(Pair, "refine_offset", lambda _pair: None)
    pose = SceneCalibration(tuple(v.K for v in views.values()), (np.empty(0), np.empty(0)),
                            reference["R"], reference["t"]/np.linalg.norm(reference["t"]), 50, 30.)
    monkeypatch.setattr("openkick.multiview.camera_calibration.calibrate_scene", lambda *_args, **_kwargs: pose)

    result = build.build(["a", "b"], session.height_m, calibration_mode="auto")
    assert result.solved
    assert result.lens_calibration["source"] == "estimated"
    assert result.metric_preview
    np.testing.assert_allclose(result.cams[1][0], reference["R"])


def test_shared_focal_is_optional_for_matching_lenses():
    F = fundamental((930., 930.), [14., -36., 5.], [-1., 0.24, 0.37])
    matrices = estimate_focals(F, [(1280, 720)] * 2, shared_focal=True)
    np.testing.assert_allclose([K[0, 0] for K in matrices], [930, 930], rtol=.005)


def test_large_body_reprojection_rejects_scene_pose():
    from openkick.multiview.camera_calibration import require_body_agreement

    session, _ = make()
    session.err_px = [np.full((100, 26), view.body_px() * 0.01) for view in session.views]
    require_body_agreement(session)
    session.err_px[1] = np.full((100, 26), session.views[1].body_px() * 0.18)
    with pytest.raises(CalibrationUnavailable, match="body_agreement"):
        require_body_agreement(session)
