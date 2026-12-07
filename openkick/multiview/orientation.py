"""Estimate a fixed camera roll from long, near-vertical edges of the scene."""
from __future__ import annotations

import cv2
import numpy as np

from openkick.core.video import VideoReader


def frame_roll(rgb):
    height, width = rgb.shape[:2]
    scale = min(1., 900/max(width, height))
    image = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    detected = cv2.createLineSegmentDetector().detect(gray)[0]
    if detected is None:
        return None
    segments = detected.reshape(-1, 4)
    dx, dy = (segments[:, 2:] - segments[:, :2]).T
    dx = np.where(dy < 0, -dx, dx)
    angles = np.degrees(np.arctan2(dx, abs(dy)))
    lengths = np.hypot(dx, dy)
    long = (lengths > .045*gray.shape[0]) & (abs(angles) < 34)
    if long.sum() < 6:
        return None
    angles, lengths = angles[long], lengths[long]
    middle = (segments[long, 0] + segments[long, 2]) / 2
    bins = np.arange(-34., 35.)
    support = np.abs(angles[:, None]-bins) <= 3.
    weight = lengths @ support
    best = int(weight.argmax())
    selected = support[:, best]
    if (selected.sum() < 6 or weight[best] < .40 * lengths.sum()
            or np.ptp(middle[selected]) < .25*gray.shape[1]):
        return None
    if np.max(weight[abs(bins-bins[best]) > 7]) > .8*weight[best]:
        return None
    return float(np.average(angles[selected], weights=lengths[selected]))


def estimate_roll(meta, cancelled=None):
    """Return the correction in degrees, or zero when the background is inconclusive."""
    reader = VideoReader(meta)
    try:
        angles = []
        indices = np.linspace(0, meta.frame_count-1, 5).round().astype(int)
        for index in indices:
            if cancelled and cancelled():
                return 0.
            angle = frame_roll(reader.frame(int(index)))
            if angle is not None:
                angles.append(angle)
    finally:
        reader.close()
    if len(angles) < 3 or np.ptp(angles) > 5.:
        return 0.
    median = float(np.median(angles))
    return round(-median, 1) if abs(median) >= 5. else 0.


def expanded_rotation(width, height, degrees):
    """Rotation around the image center with an output canvas that preserves every pixel."""
    center = (width/2, height/2)
    matrix = cv2.getRotationMatrix2D(center, degrees, 1.)
    corners = np.array([[0,0], [width,0], [0,height], [width,height]], dtype=float)
    transformed = transform_points(corners, matrix)
    minimum = np.floor(transformed.min(axis=0))
    maximum = np.ceil(transformed.max(axis=0))
    matrix[:, 2] -= minimum
    return matrix, tuple(int(v) for v in maximum-minimum)


def transform_points(points, matrix):
    return np.asarray(points) @ matrix[:, :2].T + matrix[:, 2]
