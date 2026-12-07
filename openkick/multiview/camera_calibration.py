"""Estimate two fixed cameras from shared image features, or use supplied lens profiles."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares

from openkick.core.video import VideoReader
from openkick.multiview.geometry import guess_intrinsics, normalize

CAPTURE_GUIDANCE = {
    "overlap": "Show more of the same room in both videos. Keep the full body in view.",
    "viewpoint": "Move the second phone a little to the side. Keep the full body in both videos.",
    "moving": "Keep both phones still and use 1× without changing zoom.",
    "lens": "Record at 1× without changing zoom, or load a profile for this camera.",
    "body_agreement": "The cameras disagree on the body. Move the second phone to a view that shows the same room and the full body.",
}
MIN_MATCHES = 30
FRAME_FRACTIONS = (0.15, 0.38, 0.62, 0.85)


class CalibrationUnavailable(ValueError):
    """The images do not constrain a reliable calibration."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


@dataclass
class LensProfile:
    width: int
    height: int
    focal_x: float
    focal_y: float
    center_x: float
    center_y: float
    distortion: tuple = ()
    name: str = ""

    def __post_init__(self):
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Profile image size must be positive.")
        if not np.isfinite([self.focal_x, self.focal_y, self.center_x, self.center_y]).all():
            raise ValueError("Profile parameters must be finite.")
        if min(self.focal_x, self.focal_y) <= 0:
            raise ValueError("Focal lengths must be positive, in pixels.")
        if not (0 <= self.center_x <= self.width and 0 <= self.center_y <= self.height):
            raise ValueError("The optical center must be inside the profile image.")
        self.distortion = tuple(float(v) for v in self.distortion)
        if len(self.distortion) not in (0, 4, 5, 8) or not np.isfinite(self.distortion).all():
            raise ValueError("Enter 4, 5 or 8 OpenCV distortion coefficients.")

    @classmethod
    def read(cls, path):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("A camera profile must be a JSON object.")
        try:
            return cls(**data)
        except (TypeError, OverflowError) as error:
            raise ValueError("Invalid camera profile fields.") from error

    def camera(self, meta):
        # A different aspect ratio implies an unknown crop, even for the same device.
        x, y = meta.width / self.width, meta.height / self.height
        if not np.isclose(x, y, rtol=0.005, atol=0):
            raise ValueError("The profile and video must have the same image proportions.")
        return (np.array([[self.focal_x*x, 0, self.center_x*x],
                          [0, self.focal_y*y, self.center_y*y], [0, 0, 1]]),
                np.asarray(self.distortion, dtype=float))


@dataclass
class SceneCalibration:
    matrices: tuple
    distortion: tuple
    rotation: np.ndarray
    translation: np.ndarray
    matches: int
    parallax_deg: float


def _features(meta, fractions, cancelled, background_mask):
    sift = cv2.SIFT_create(nfeatures=4500)
    reader = VideoReader(meta)
    try:
        groups = []
        for fraction in fractions:
            if cancelled and cancelled():
                return None
            frame = reader.frame(round(fraction * (meta.frame_count - 1)))
            gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            mask = background_mask(frame) if background_mask else None
            points, desc = sift.detectAndCompute(gray, mask)
            groups.append((np.array([point.pt for point in points]), desc))
        return groups
    finally:
        reader.close()


def _matches(left, right):
    pixels_a, a = left
    pixels_b, b = right
    if a is None or b is None or min(len(a), len(b)) < 2:
        return np.empty((0, 2)), np.empty((0, 2))
    matcher = cv2.BFMatcher()

    def ratio_matches(first, second):
        return {m.queryIdx: m.trainIdx for pair in matcher.knnMatch(first, second, k=2)
                if len(pair) == 2 for m, n in [pair] if m.distance < 0.75 * n.distance}

    forward, reverse = ratio_matches(a, b), ratio_matches(b, a)
    pairs = np.asarray([(i, j) for i, j in forward.items() if reverse.get(j) == i], dtype=int)
    if not pairs.size:
        return np.empty((0, 2)), np.empty((0, 2))
    return pixels_a[pairs[:, 0]], pixels_b[pairs[:, 1]]


def _stationary(groups, size):
    # Within each clip stationary background matches retain their pixel positions.
    for i in range(1, len(groups)):
        a, b = _matches(groups[0], groups[i])
        if len(a) < MIN_MATCHES:
            continue
        shifts = np.linalg.norm(a - b, axis=1)
        if np.median(shifts) > max(2.5, 0.0025*np.hypot(*size)):
            raise CalibrationUnavailable("moving")


def _well_distributed(points, size):
    return np.all(np.ptp(points, axis=0) >= 0.25 * np.asarray(size))


def _fundamental(a, b, sizes, diagnostics=None):
    if diagnostics is not None:
        diagnostics["matches"] = len(a)
    if len(a) < MIN_MATCHES:
        raise CalibrationUnavailable("overlap")
    F, inliers = cv2.findFundamentalMat(a, b, cv2.USAC_MAGSAC, 1.5, 0.999, 4000)
    if F is None or inliers is None:
        raise CalibrationUnavailable("overlap")
    inside = inliers.ravel().astype(bool)
    a, b = a[inside], b[inside]
    if diagnostics is not None:
        diagnostics["epipolar_inliers"] = len(a)
    if len(a) < MIN_MATCHES or not all(_well_distributed(p, size) for p, size in zip((a, b), sizes)):
        raise CalibrationUnavailable("overlap")
    _, plane = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
    if diagnostics is not None and plane is not None:
        diagnostics["planar_fraction"] = float(plane.mean())
    if plane is not None and plane.mean() > 0.88:
        raise CalibrationUnavailable("viewpoint")
    return F, a, b


def estimate_focals(F, sizes, *, shared_focal=False, diagnostics=None):
    """Fit the equal singular-value constraint on K₂ᵀ F K₁ with fixed image centers."""
    priors = tuple(guess_intrinsics(*size) for size in sizes)
    F = priors[1].T @ F @ priors[0]
    F /= np.linalg.norm(F)

    def residual(log_ratios):
        if shared_focal:
            log_ratios = np.repeat(log_ratios, 2)
        a, b = np.exp(log_ratios)
        essential = np.diag([b, b, 1]) @ F @ np.diag([a, a, 1])
        essential /= np.linalg.norm(essential)
        return (essential @ essential.T @ essential - 0.5*essential).ravel()

    low, high = np.log(0.45), np.log(2.6)
    starts = [(0,), (-0.45,), (0.45,)] if shared_focal else [
        (0, 0), (-0.45, -0.45), (0.45, 0.45), (0.45, -0.45), (-0.45, 0.45)]
    fits = [least_squares(residual, initial, bounds=(low, high), max_nfev=80) for initial in starts]
    result = min(fits, key=lambda fit: (np.linalg.norm(fit.fun), np.linalg.norm(fit.x)))
    sensitivity = np.linalg.svd(result.jac, compute_uv=False)[-1]
    residual_norm = float(np.linalg.norm(result.fun))
    at_bound = np.min(result.x - low) < 0.035 or np.min(high - result.x) < 0.035
    ratios = np.exp(np.repeat(result.x, 2) if shared_focal else result.x)
    if diagnostics is not None:
        diagnostics.update(focal_candidate_px=[float(K[0, 0]*scale) for K, scale in zip(priors, ratios)],
                           sensitivity=float(sensitivity), lens_residual=residual_norm)
    if not result.success or residual_norm > 0.025 or sensitivity < 0.002 or at_bound:
        if diagnostics is not None:
            diagnostics["stage"] = ("lens_bounds" if at_bound else "lens_conditioning" if sensitivity < 0.002
                                    else "lens_fit")
        raise CalibrationUnavailable("lens")
    matrices = tuple(K.copy() for K in priors)
    for K, ratio in zip(matrices, ratios):
        K[0, 0] *= ratio
        K[1, 1] *= ratio
    return matrices


def _recover(a, b, matrices, distortion, F=None, diagnostics=None):
    pa, pb = [normalize(points, K, dist) for points, K, dist in zip((a, b), matrices, distortion)]
    if F is None:
        threshold = 1.5 / np.mean([K[0, 0] for K in matrices])
        E, mask = cv2.findEssentialMat(pa, pb, np.eye(3), cv2.RANSAC, 0.999, threshold)
    else:
        E = matrices[1].T @ F @ matrices[0]
        u, _, v = np.linalg.svd(E)
        E = u @ np.diag([1., 1., 0.]) @ v
        mask = np.ones((len(pa), 1), np.uint8)
    if E is None or mask is None:
        if diagnostics is not None:
            diagnostics["stage"] = "essential"
        raise CalibrationUnavailable("viewpoint")
    candidates = [cv2.recoverPose(e, pa, pb, np.eye(3), mask=mask.copy()) for e in E.reshape(-1, 3, 3)]
    count, rotation, translation, front = max(candidates, key=lambda value: value[0])
    if diagnostics is not None:
        diagnostics["positive_depth_inliers"] = int(count)
    if count < MIN_MATCHES or count < 0.5 * int(np.count_nonzero(mask)):
        if diagnostics is not None:
            diagnostics["stage"] = "positive_depth"
        raise CalibrationUnavailable("viewpoint")
    front = front.ravel().astype(bool)
    rays_a = np.column_stack((pa[front], np.ones(count)))
    rays_b = np.column_stack((pb[front], np.ones(count))) @ rotation
    cosine = (rays_a*rays_b).sum(axis=1) / (np.linalg.norm(rays_a, axis=1)*np.linalg.norm(rays_b, axis=1))
    parallax = np.degrees(np.arccos(np.clip(abs(cosine), 0, 1)))
    if np.median(parallax) < 3:
        if diagnostics is not None:
            diagnostics["stage"] = "parallax"
        raise CalibrationUnavailable("viewpoint")
    return rotation, translation.ravel(), count, float(np.median(parallax))


def calibrate_scene(metas, profiles=None, cancelled=None, *, background_mask=None,
                    diagnostics=None, shared_focal=False):
    """Recover a fixed two-camera geometry, leaving translation at unit length."""
    if len(metas) != 2:
        raise CalibrationUnavailable("viewpoint")
    if diagnostics is None:
        diagnostics = {}
    sizes = [(m.width, m.height) for m in metas]
    left, right = [_features(meta, FRAME_FRACTIONS, cancelled, background_mask) for meta in metas]
    if left is None or right is None:
        return None
    for observations, size in zip((left, right), sizes):
        _stationary(observations, size)
    groups = [_matches(a, b) for a, b in zip(left, right)]
    diagnostics["matches_per_frame"] = [len(points) for points, _ in groups]
    a, b = [np.concatenate(v) for v in zip(*groups)]
    # Repeated background features must not get four votes in the robust estimate.
    _, take = np.unique(np.rint(np.column_stack((a, b))/4).astype(int), axis=0, return_index=True)
    a, b = a[take], b[take]

    if profiles is not None:
        if len(profiles) != 2:
            raise ValueError("Choose one profile for each video.")
        matrices, distortion = zip(*(profile.camera(meta) for profile, meta in zip(profiles, metas)))
        _fundamental(a, b, sizes, diagnostics)
        return SceneCalibration(matrices, distortion, *_recover(a, b, matrices, distortion, diagnostics=diagnostics))

    F, a, b = _fundamental(a, b, sizes, diagnostics)
    matrices = estimate_focals(F, sizes, shared_focal=shared_focal, diagnostics=diagnostics)
    focus = np.array([K[0, 0] for K in matrices])
    estimates = []
    for one, two in groups:
        try:
            local_F, _, _ = _fundamental(one, two, sizes)
            local = estimate_focals(local_F, sizes, shared_focal=shared_focal)
        except CalibrationUnavailable:
            continue
        estimates.append([K[0, 0] for K in local])
    diagnostics["focal_estimates_per_frame_px"] = estimates
    if len(estimates) < 2 or np.max(np.ptp(np.log(np.asarray(estimates)/focus), axis=0)) > np.log(1.35):
        diagnostics["stage"] = "lens_repeatability"
        raise CalibrationUnavailable("lens")
    if np.max(abs(np.log(np.median(estimates, axis=0)/focus))) > np.log(1.18):
        diagnostics["stage"] = "lens_repeatability"
        raise CalibrationUnavailable("lens")
    distortion = (np.empty(0), np.empty(0))
    return SceneCalibration(matrices, distortion, *_recover(a, b, matrices, distortion, F, diagnostics))


def body_agreement(session):
    """Summarize reprojection independently of the scene features used to fit the cameras."""
    from openkick.multiview.geometry import IDX
    joints = [IDX[f"{side}_{joint}"] for side in ("left", "right")
              for joint in ("hip", "knee", "ankle", "shoulder")]
    median_percent = []
    for view, err in zip(session.views, session.err_px):
        normalized = (err[:, joints] / max(view.body_px(), 1)) * 100
        clean = normalized[np.isfinite(normalized)]
        median_percent.append(float(np.median(clean)) if len(clean) >= 30 else None)
    return median_percent


def require_body_agreement(session):
    values = body_agreement(session)
    # A large error against raw detections contradicts the pose established by the scene.
    if any(value is None or value > 5. for value in values):
        raise CalibrationUnavailable("body_agreement")
