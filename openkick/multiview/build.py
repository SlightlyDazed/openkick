"""From the video files to a solved session (the automatic first attempt)."""

from __future__ import annotations

from pathlib import Path
from typing import Callable

from openkick.core.video import probe
from openkick.multiview import detect as D
from openkick.multiview.session import MAX_VIEWS, Session, View


def steps(count: int) -> list[str]:
    """Names of the stages reported while building a session of `count` videos."""
    return [f"detect_{k}" for k in range(count)] + ["motion", "solve"]


def build(videos: list, height_m: float, mode: str = "balanced", progress: Callable | None = None,
          cancelled: Callable[[], bool] | None = None, *, calibration_mode: str = "legacy",
          profiles=None, level_camera=False) -> Session | None:
    """`progress(step, done, total, rgb=None, xy=None)` reports every stage. None if cancelled."""
    if not 2 <= len(videos) <= MAX_VIEWS:
        raise ValueError(f"between 2 and {MAX_VIEWS} videos are needed")
    if calibration_mode not in ("legacy", "auto", "profile"):
        raise ValueError("Unknown camera calibration mode.")
    if calibration_mode != "legacy" and len(videos) != 2:
        raise ValueError("Scene calibration uses exactly two videos.")

    def say(step, i, n, rgb=None, xy=None):
        if progress:
            progress(step, i, n, rgb, xy)
    found = []
    corrections = []
    for k, path in enumerate(videos):
        meta = probe(path)
        if meta.frame_count < 10:
            raise ValueError(f"{Path(path).name}: the video is too short")
        roll = 0.
        if level_camera:
            from openkick.multiview.orientation import estimate_roll
            roll = estimate_roll(meta, cancelled)
        corrections.append(roll)
        detection_options = {"roll_degrees": roll} if roll else {}
        res = D.detect(meta, mode, lambda i, n, rgb, xy, k=k: say(f"detect_{k}", i + 1, n, rgb, xy),
                       cancelled, **detection_options)
        if res is None:
            return None
        say(f"detect_{k}", meta.frame_count, meta.frame_count)
        found.append((meta, *res))
    views = []
    for k, (meta, t, xy, score) in enumerate(found):
        T = D.camera_motion(meta, xy, progress=lambda i, n, k=k: say("motion", k * n + i + 1, len(found) * n), cancelled=cancelled)
        if T is None:
            return None
        views.append(View(meta, t, xy, score, T if D.is_handheld(T, meta) else None))
    say("motion", 1, 1)
    s = Session(views, height_m)
    if cancelled and cancelled():
        return None
    if calibration_mode == "legacy":
        s.solve(progress=lambda i, n: say("solve", i, n))
    else:
        from openkick.multiview.camera_calibration import (body_agreement, calibrate_scene,
                                                          CalibrationUnavailable, require_body_agreement)
        manual = calibration_mode == "profile"
        if manual:
            if profiles is None or len(profiles) != len(views):
                raise ValueError("Choose one profile for each video.")
            for view, profile in zip(views, profiles):
                view.K, view.distortion = profile.camera(view.meta)
        fallback_lenses = [(view.K, view.distortion) for view in views]
        diagnostics = {}
        try:
            if any(view.handheld for view in views):
                raise CalibrationUnavailable("moving")
            result = calibrate_scene([view.meta for view in views], profiles=profiles, cancelled=cancelled,
                                     diagnostics=diagnostics)
            if result is None:
                return None
            s.use_scene_calibration(result, "profile" if manual else "estimated",
                                    profile_names=[profile.name for profile in (profiles or [])])
            diagnostics["body_reprojection_pct"] = body_agreement(s)
            require_body_agreement(s)
        except CalibrationUnavailable as error:
            for view, (matrix, distortion) in zip(views, fallback_lenses):
                view.K, view.distortion = matrix, distortion
            s.lens_calibration = {"source": "unverified", "reason": error.reason,
                                  "profiles": [profile.name for profile in (profiles or [])],
                                  "diagnostics": diagnostics}
            try:
                s.solve(progress=lambda i, n: say("solve", i, n))
            except ValueError as failure:
                from openkick.multiview.camera_calibration import CAPTURE_GUIDANCE
                from openkick.i18n import tr
                raise ValueError(tr("We could not verify depth.") + " " +
                                 tr(CAPTURE_GUIDANCE[error.reason])) from failure
        else:
            s.lens_calibration["diagnostics"] = diagnostics
    say("solve", 1, 1)
    s.detector_roll_degrees = corrections
    return s
