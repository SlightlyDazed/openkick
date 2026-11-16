"""A 3D session taken apart into its videos: each one as a 2D project whose skeleton is the 3D
reconstruction seen from that camera.

The 2D project of a video gets, frame by frame, the 3D points projected onto it (complete even
where that camera did not see a point, and the same skeleton in every view), their depth from that
camera (so the 2D analysis knows which leg is the far one), the phases the 3D analysis found and the
angles of both legs. The points the 3D skeleton does not have (hands, mouth, the corners of the
eyes) stay empty. The real 3D angles of the same joints are kept apart, per frame of that video, to
go next to the 2D ones in its CSV and its report.
"""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import numpy as np

from openkick.core import landmarks as L
from openkick.core.project import SRC_AUTO, SRC_NONE, Phase, Project
from openkick.multiview import geometry as G

# HALPE-26 (3D) -> the 2D skeleton's points. The big toe stands for the 2D "foot index".
TO_2D = {"nose": "nose", "left_eye": "left_eye", "right_eye": "right_eye", "left_ear": "left_ear",
         "right_ear": "right_ear", "left_shoulder": "left_shoulder", "right_shoulder": "right_shoulder",
         "left_elbow": "left_elbow", "right_elbow": "right_elbow", "left_wrist": "left_wrist",
         "right_wrist": "right_wrist", "left_hip": "left_hip", "right_hip": "right_hip",
         "left_knee": "left_knee", "right_knee": "right_knee", "left_ankle": "left_ankle",
         "right_ankle": "right_ankle", "left_heel": "left_heel", "right_heel": "right_heel",
         "left_toe": "left_foot_index", "right_toe": "right_foot_index"}
# the joints measured on both legs when the session's template lists none
DEFAULT_ANGLES = [["right_hip", "right_knee", "right_ankle"], ["right_shoulder", "right_hip", "right_knee"],
                  ["right_knee", "right_ankle", "right_foot_index"]]


def frame_rows(s, k: int) -> np.ndarray:
    """For every frame of video `k`, the reconstruction row shown at that moment, or −1 outside
    the time the videos share."""
    v = s.views[k]
    n = len(v.t)
    if not len(s.t):
        return np.full(n, -1)
    t = v.t + s.offsets[k]
    rows = np.searchsorted(s.t, t).clip(1, len(s.t) - 1)
    rows = np.where(np.abs(s.t[rows - 1] - t) <= np.abs(s.t[rows] - t), rows - 1, rows)
    half = 0.5 * float(np.median(np.diff(s.t))) if len(s.t) > 1 else 0.0
    inside = (t >= s.t[0] - half) & (t <= s.t[-1] + half)
    return np.where(inside, rows, -1)


def view_points(s, k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The 3D skeleton seen from video `k`: (xy (frames, 33, 2) in pixels, z (frames, 33) the depth
    from that camera relative to the hip, the row of each frame)."""
    v = s.views[k]
    rows = frame_rows(s, k)
    n = len(rows)
    xy = np.full((n, L.COUNT, 2), np.nan, np.float32)
    z = np.full((n, L.COUNT), np.nan, np.float32)
    if s.cams is None:
        return xy, z, rows
    R, t = (np.asarray(a, float) for a in s.cams[k])
    pairs = [(G.IDX[a], L.INDEX[b]) for a, b in TO_2D.items()]
    src = [a for a, _ in pairs]
    dst = [b for _, b in pairs]
    hips = [G.IDX["left_hip"], G.IDX["right_hip"]]
    ok = rows >= 0
    X = s.X[rows[ok]] / s.scale                                    # (m, 26, 3) in the cameras' units
    cam = X @ R.T + t                                              # in the camera of video k
    with np.errstate(invalid="ignore", divide="ignore"):
        n_xy = cam[..., :2] / cam[..., 2:3]
    px = n_xy * np.array([v.K[0, 0], v.K[1, 1]]) + v.K[:2, 2]
    frames = np.flatnonzero(ok)
    if v.motion is not None:                                       # a hand-held camera: back into each frame
        px = np.stack([v.to_frame(int(f), px[i]) for i, f in enumerate(frames)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        depth = cam[..., 2] - np.nanmean(cam[:, hips, 2], axis=1, keepdims=True)
    unit = float(np.linalg.norm(s.cams[s.base][1])) or 1.0          # in units of the camera spacing
    xy[np.ix_(frames, dst)] = px[:, src]
    z[np.ix_(frames, dst)] = depth[:, src] / unit
    return xy, z, rows


def _angles(template) -> list[list[str]]:
    """The template's angles on both legs (the 3D sees both)."""
    from openkick.core.templates import mirrored
    base = [list(a) for a in (template.angles if template and template.angles else DEFAULT_ANGLES)]
    out = []
    for a in base + [[mirrored(n) for n in a] for a in base]:
        if a not in out and all(n in L.INDEX for n in a):
            out.append(a)
    return out


def view_project(s, k: int, name: str = "", activity=None) -> Project:
    """Video `k` of the session as a 2D project: its skeleton from the 3D, the phases of the 3D
    analysis (`activity`: its Cycling, Gait or Kick result, or None) and the angles of both legs."""
    from openkick.core import templates
    v = s.views[k]
    p = Project(copy.copy(v.meta))
    xy, z, rows = view_points(s, k)
    seen = np.isfinite(xy[..., 0])
    p.pose.xy[:] = xy
    p.pose.raw_xy[:] = xy
    p.pose.z[:] = np.nan_to_num(z, nan=0.0)
    p.pose.visibility[:] = np.where(seen, 1.0, 0.0)
    p.pose.source[:] = np.where(seen, SRC_AUTO, SRC_NONE)
    p.pose.detector = "3d"
    if s.subject is not None:
        from openkick.core.subject import Subject
        p.subject = Subject.from_dict(s.subject.to_dict())
    tpl = templates.find(s.template) if s.template and s.template != "other" else None
    angles = _angles(tpl)
    custom = templates.Template(id=tpl.id if tpl else "3d-view", name=tpl.name if tpl else "3D",
                                angles=angles, trajectories=list(tpl.trajectories) if tpl else [],
                                convention=tpl.convention if tpl else "", hip_reference=tpl.hip_reference if tpl else "",
                                cutoff_hz=tpl.cutoff_hz if tpl else 0.0)
    templates.apply(p, custom)
    p.template = tpl.id if tpl else None
    if activity is not None:
        p.phases = _phases(s, k, getattr(activity, "phases", []))
        p.subphases = _phases(s, k, getattr(activity, "subphases", []))
    return p


def _phases(s, k: int, phases) -> list:
    out = []
    for ph in phases:
        a, b = s.frame_of(k, int(ph.start)), s.frame_of(k, int(ph.end))
        if b > a:
            out.append(Phase(name=ph.name, start=a, end=b, color=ph.color, kind=getattr(ph, "kind", "")))
    return out


def angles_3d(s, k: int, project: Project) -> list[tuple[str, np.ndarray]]:
    """The real 3D angle of every standard joint the 2D project measures, per frame of video `k`:
    [(name, values)] with NaN outside the time the videos share."""
    from openkick.core import analysis as A
    from openkick.core.joints import clinical_3d
    from openkick.multiview.export import to_world
    rows = frame_rows(s, k)
    up = to_world(s.X)[1]["R"][1]
    style, hip = A.convention(project)
    back = {L.INDEX[b]: G.IDX[a] for a, b in TO_2D.items()}          # 2D point -> 3D point
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for m in project.measurements:
            found = A.joint(m)
            if found is None:
                continue
            if style == "interior":                                   # as the 2D measures it: inside the joint
                ia, io, ib = (back.get(r.landmark) for r in m.points)
                if None in (ia, io, ib):
                    continue
                per_row = A.angle_between(s.X[:, ia], s.X[:, io], s.X[:, ib])
            else:
                per_row = clinical_3d(s.X, G.IDX, found[0], found[1], up, hip)
            values = np.where(rows >= 0, per_row[rows.clip(0)], np.nan)
            out.append((m.name, values))
    return out


def export_view(s, k: int, folder: str | Path, base: str, activity=None, video: bool = True,
                progress=None) -> dict:
    """Write video `k` as a 2D analysis in `folder`: the project (.okick), its CSV with the 2D and
    the 3D angles, its PDF report and, if `video`, the video with the skeleton drawn. Returns the
    paths written. `progress(done, total)` follows the video."""
    from openkick.formats import csvexport
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{base}_video{k + 1}"
    p = view_project(s, k, activity=activity)
    a3 = angles_3d(s, k, p)
    out = {"project": folder / f"{stem}.okick", "csv": folder / f"{stem}.csv", "pdf": folder / f"{stem}.pdf"}
    p.save(out["project"])                  # from here on its title is the file's name
    csvexport.export_measurements(p, out["csv"], extra=[(f"{name} 3D (°)", v) for name, v in a3])
    from types import SimpleNamespace

    from openkick.ui.report import project_document
    from openkick.ui.results import Chart
    chart = Chart(SimpleNamespace(project=p, frame=0))
    project_document(p, chart, angles3d=a3).save(str(out["pdf"]))
    if video:
        from openkick.ui.exporters import VideoExportWorker
        out["video"] = folder / f"{stem}_esqueleto.mp4"
        layers = {"skeleton": True, "angles": True, "trajectories": True, "distances": True,
                  "markers": False, "notes": False}
        worker = VideoExportWorker(p, str(out["video"]), layers)
        if progress:                        # progress() returning False stops the video
            worker.progress.connect(lambda done, total: progress(done, total) is False and worker.stop())
        worker._run()                       # here, not in a thread: the caller shows the progress
    return out
