"""Engine v2.3: how much of the trunk's forward lean the lower back takes.

Pose2Sim's skeleton holds the lumbar joint still, so the inverse kinematics puts the whole lean
of the trunk in the pelvis and the hip comes out too flexed. After the first solve, OpenKick asks
the lower back for a share of that lean and solves again (export.bend_lumbar). This module only
computes the target for the lumbar joint; it needs nothing but numpy (and scipy for "heading").

Modes
  off         no second solve: Pose2Sim's result as it is.
  legacy_v21  as engine v2.1: lean = pelvis_tilt + lumbar. pelvis_tilt turns about the floor's
              fixed Z axis (OpenSim's ground_pelvis joint is Z-X-Y), so it is the forward lean only
              while the person faces +X of the lab; facing elsewhere it mixes with the side lean.
  heading     lean measured in the person's own heading, frame by frame: the pelvis orientation
              taken apart in the order rotation (Y), list (X), tilt (Z). The same for any
              walking direction, turns included.

The default stays legacy_v21 until a validation with new participants is approved."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ENGINE = "2.3"
SHARE = 0.5                       # part of the trunk's lean given to the lower back
MODES = ("off", "legacy_v21", "heading")
DEFAULT_MODE = "legacy_v21"
LUMBAR = "L5_S1_Flex_Ext"
UPRIGHT_PERCENTILE = 10           # the most upright frames: lowest mean hip flexion


@dataclass
class LumbarTarget:
    target: np.ndarray | None     # degrees, one per frame; None: leave the first solve
    meta: dict = field(default_factory=dict)


def sagittal_tilt(tilt, list_, rotation) -> np.ndarray:
    """Forward lean of the pelvis in its own heading (degrees). Inputs are OpenSim's pelvis_tilt,
    pelvis_list and pelvis_rotation (degrees, ground_pelvis = intrinsic Z-X-Y)."""
    from scipy.spatial.transform import Rotation
    e = np.radians(np.column_stack([tilt, list_, rotation]).astype(float))
    ok = np.all(np.isfinite(e), axis=1)
    out = np.full(len(e), np.nan)
    if ok.any():
        out[ok] = np.degrees(Rotation.from_euler("ZXY", e[ok]).as_euler("YXZ")[:, 2])
    return out


def lumbar_target(col: dict, mode: str = DEFAULT_MODE, share: float = SHARE) -> LumbarTarget:
    """Target of the lumbar joint for every frame. `col` maps the .mot columns of the first solve
    to arrays (degrees). Returns target None when nothing must change."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # all-NaN slices: handled below
        return _lumbar_target(col, mode, share)


def _lumbar_target(col: dict, mode: str, share: float) -> LumbarTarget:
    if mode not in MODES:
        raise ValueError(f"unknown lumbar mode {mode!r}; one of {MODES}")
    meta = {"engine": ENGINE, "mode": mode, "share": float(share)}
    needed = ("pelvis_tilt", LUMBAR, "hip_flexion_r", "hip_flexion_l")
    if mode == "off" or not share or any(k not in col for k in needed) or len(col["pelvis_tilt"]) < 2:
        meta["applied"] = False
        return LumbarTarget(None, meta)
    lumbar = np.asarray(col[LUMBAR], float)
    if mode == "legacy_v21":
        trunk = col["pelvis_tilt"] + col[LUMBAR]           # same operations, same order as v2.1
    else:
        if "pelvis_list" not in col or "pelvis_rotation" not in col:
            meta["applied"] = False
            return LumbarTarget(None, meta)
        trunk = sagittal_tilt(col["pelvis_tilt"], col["pelvis_list"], col["pelvis_rotation"]) + lumbar
        rot = np.asarray(col["pelvis_rotation"], float)
        meta["heading_range_deg"] = float(np.nanmax(rot) - np.nanmin(rot))
    hip = (col["hip_flexion_r"] + col["hip_flexion_l"]) / 2
    upright = hip <= np.nanpercentile(hip, UPRIGHT_PERCENTILE)
    base = np.nanmedian(trunk[upright])
    target = share * (trunk - base)
    if not np.isfinite(base) or not np.isfinite(target).any():
        meta["applied"] = False
        return LumbarTarget(None, meta)
    meta.update(applied=True, upright_hip_deg=float(np.nanmax(hip[upright])),
                min_hip_deg=float(np.nanmin(hip)))
    # cycling and other seated tasks: no standing frame, the baseline is not upright
    meta["upright_found"] = bool(meta["upright_hip_deg"] < 25.0)
    return LumbarTarget(target, meta)
