"""Two pedalling sessions side by side, stroke against stroke: what the comparison video shows.

Each session is seen from its side camera. Their strokes are lined up by the moment of the pedal
stroke (the near leg's knee most stretched starts each one), not by the clock, so at every instant of
the video both show the same moment. The angles are the ones of the pedal stroke analysis
(cycling.py): inside the knee, the trunk–thigh angle at the hip and the shank–foot angle at the
ankle, from the 3D; the knee is shown as flexion (0° a straight leg).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

from openkick.core.analysis import angle_between, lowpass
from openkick.multiview import geometry as G

I = G.IDX
# key -> (label, side, unit of the joint the note points at)
ANGLES = {
    "knee_left": ("Rodilla izq.", "left", "left_knee"), "knee_right": ("Rodilla der.", "right", "right_knee"),
    "hip_left": ("Cadera izq.", "left", "left_hip"), "hip_right": ("Cadera der.", "right", "right_hip"),
    "ankle_left": ("Tobillo izq.", "left", "left_ankle"), "ankle_right": ("Tobillo der.", "right", "right_ankle"),
}
# moments of the stroke, as a share of it from the near leg's bottom: (key, label, from, to)
MOMENTS = [("bottom", "Abajo", -0.08, 0.08), ("recovery", "Recobro", 0.08, 0.42), ("top", "Arriba", 0.42, 0.58),
           ("push", "Empuje", 0.58, 0.92)]


def moment_of(phase: float) -> str:
    f = phase % 1.0
    for key, _, a, b in MOMENTS:
        if a <= f < b or a <= f - 1 < b:
            return key
    return "bottom"


def moment_label(key: str) -> str:
    return next(lb for k, lb, _, _ in MOMENTS if k == key)


def angles(X: np.ndarray, t: np.ndarray) -> dict[str, np.ndarray]:
    """Per row, the angles of both legs (degrees): knee as flexion, hip trunk–thigh, ankle shank–foot."""
    fps = 1.0 / float(np.median(np.diff(t))) if len(t) > 1 else 60.0
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for side in ("left", "right"):
            P = {k: X[:, I[f"{side}_{k}"]] for k in ("shoulder", "hip", "knee", "ankle", "toe")}

            def smooth(v):
                ok = np.isfinite(v)
                if ok.sum() < 10:
                    return v
                full = np.interp(np.arange(len(v)), np.flatnonzero(ok), v[ok])
                return lowpass(full, fps)
            out[f"knee_{side}"] = 180.0 - smooth(angle_between(P["hip"], P["knee"], P["ankle"]))
            out[f"hip_{side}"] = smooth(angle_between(P["shoulder"], P["hip"], P["knee"]))
            out[f"ankle_{side}"] = smooth(angle_between(P["knee"], P["ankle"], P["toe"]))
    return out


def side_view(s) -> int:
    """The video whose camera looks at the rider from the side: the two hips nearly on top of each
    other in it, relative to the size of the body."""
    best, score = 0, np.inf
    for k, v in enumerate(s.views):
        rows = np.linspace(0, len(s.t) - 1, min(60, len(s.t))).astype(int)
        gaps = []
        for r in rows:
            P = s.projection(k, int(r))
            hips = np.linalg.norm(P[I["left_hip"]] - P[I["right_hip"]])
            body = np.linalg.norm(P[I["neck"]] - (P[I["left_ankle"]] + P[I["right_ankle"]]) / 2)
            if np.isfinite(hips) and body > 0:
                gaps.append(hips / body)
        if gaps and np.median(gaps) < score:
            best, score = k, float(np.median(gaps))
    return best


def near_side(s, view: int) -> str:
    """The leg nearer the camera `view` (its points are the closer ones)."""
    R, t = (np.asarray(a, float) for a in s.cams[view])
    depth = lambda j: np.nanmedian(((s.X[:, I[j]] / s.scale) @ R.T + t)[:, 2])   # noqa: E731
    return "left" if depth("left_hip") + depth("left_knee") < depth("right_hip") + depth("right_knee") else "right"


def bottoms(knee_flexion: np.ndarray, fps: float) -> np.ndarray:
    """Rows where the leg is most stretched in each stroke (least knee flexion)."""
    from scipy.signal import find_peaks
    v = np.where(np.isfinite(knee_flexion), knee_flexion, np.nanmedian(knee_flexion))
    swing = np.percentile(v, 95) - np.percentile(v, 5)
    rows, _ = find_peaks(-v, distance=max(2, int(0.35 * fps)), prominence=max(10.0, 0.3 * swing))
    return rows


def pick(starts: np.ndarray, n: int) -> np.ndarray:
    """n consecutive strokes from the middle of the clip whose lengths are the most regular."""
    if len(starts) < n + 1:
        return starts
    gaps = np.diff(starts)
    best, cost = 0, np.inf
    for i in range(len(starts) - n):
        g = gaps[i:i + n]
        c = np.std(g) / np.mean(g) + 0.15 * abs(i + n / 2 - len(gaps) / 2) / len(gaps)
        if c < cost:
            best, cost = i, c
    return starts[best:best + n + 1]


@dataclass
class Side:
    """One of the two sessions as the video uses it."""
    session: object
    label: str
    view: int
    near: str
    series: dict
    starts: np.ndarray                     # rows that begin each chosen stroke (n + 1 of them)
    curves: dict = field(default_factory=dict)      # key -> (mean, sd) over 0..100 % of the stroke, every stroke

    def row_at(self, phase: float) -> int:
        """The row shown at `phase` (strokes, from 0 to n)."""
        k = int(min(max(phase, 0.0), len(self.starts) - 1.000001))
        a, b = self.starts[k], self.starts[k + 1]
        return int(round(a + (phase - k) * (b - a)))

    def at(self, key: str, phase: float) -> float:
        return float(self.series[key][self.row_at(phase)])

    def typical(self, key: str, phase: float) -> tuple[float, float]:
        m, sd = self.curves[key]
        i = int(round((phase % 1.0) * 100)) % 101
        return float(m[i]), float(sd[i])


def prepare(s, label: str, n: int = 5) -> Side:
    view = side_view(s)
    near = near_side(s, view)
    series = angles(s.X, s.t)
    fps = 1.0 / float(np.median(np.diff(s.t)))
    every = bottoms(series[f"knee_{near}"], fps)
    side = Side(s, label, view, near, series, pick(every, n))
    for key, v in series.items():                  # the typical stroke, from every stroke of the clip
        cycles = [np.interp(np.linspace(0, 1, 101), np.linspace(0, 1, b - a + 1), v[a:b + 1])
                  for a, b in zip(every[:-1], every[1:]) if b - a > 5]
        C = np.array(cycles) if cycles else np.full((1, 101), np.nan)
        side.curves[key] = (np.nanmean(C, axis=0), np.nanstd(C, axis=0))
    return side


def frames(a: Side, speed: float, fps: float) -> int:
    """Frames of the video: the strokes of `a` (the reference) at `speed`."""
    seconds = float(a.session.t[a.starts[-1]] - a.session.t[a.starts[0]])
    return max(2, int(round(seconds / speed * fps)))


def differences(a: Side, b: Side, key: str, moment: str, stat: str = "mean") -> tuple[float, float, bool]:
    """The typical value of `key` over `moment` (of the near leg's stroke) in each session, using
    `stat` ("min", "max" or "mean") over that stretch: (a, b, whether b − a is beyond what changes
    from one stroke to the next: twice the larger spread, at least 2°)."""
    _, _, lo, hi = next(m for m in MOMENTS if m[0] == moment)
    phases = np.linspace(lo, hi, 9) % 1.0
    fn = {"min": np.min, "max": np.max, "mean": np.mean}[stat]
    pa = [a.typical(key, p) for p in phases]
    pb = [b.typical(key, p) for p in phases]
    va, vb = fn([x for x, _ in pa]), fn([x for x, _ in pb])
    spread = max(np.mean([s for _, s in pa]), np.mean([s for _, s in pb]))
    return float(va), float(vb), abs(vb - va) > max(2 * spread, 2.0)


def at_extreme(a: Side, b: Side, key: str, ref: str, lo: float, hi: float, find: str = "min") -> tuple[float, float, bool]:
    """`key` at the instant `ref` is at its least (or most) between phases lo and hi, in each session,
    as the stroke analysis measures it (the ankle at the bottom of its own leg's stroke)."""
    out = []
    for s in (a, b):
        ph = np.linspace(lo, hi, 41)
        r = np.array([s.typical(ref, p)[0] for p in ph])
        p = ph[int(np.nanargmin(r) if find == "min" else np.nanargmax(r))]
        out.append(s.typical(key, p))
    (va, sa), (vb, sb) = out
    return float(va), float(vb), abs(vb - va) > max(2 * max(sa, sb), 2.0)


def default_notes(a: Side, b: Side) -> list[dict]:
    """The notes the video starts with, from the numbers: a list of {moment, panel ("a" or "b"),
    joint (a 3D point name the note points at, or ""), text}. They can be edited.
    The moments are those of the near leg; the far leg is half a turn away (its bottom is the near
    leg's top), so its notes go in the opposite moment."""
    near, far = a.near, ("right" if a.near == "left" else "left")
    nl = "izq." if near == "left" else "der."
    fl = "der." if near == "left" else "izq."
    notes = []

    def add(moment, panel, joint, text):
        notes.append({"moment": moment, "panel": panel, "joint": joint, "text": text})

    def small(sure):
        return "" if sure else " (dentro de la variación entre pedaladas)"
    # the near leg at the bottom (the far one at the top)
    va, vb, sure = differences(a, b, f"knee_{near}", "bottom", "min")
    d = vb - va
    add("bottom", "a", f"{near}_knee", f"Rodilla {nl} abajo: {va:.0f}° de flexión (referencia de bikefit: 30–40°).")
    add("bottom", "b", f"{near}_knee", f"Rodilla {nl} abajo: {vb:.0f}°, {abs(d):.1f}° "
        + ("más extendida: el sillín más alto aleja la cadera del pedal y la pierna se estira más." if d < 0
           else "más flexionada.") + small(sure))
    va, vb, sure = differences(a, b, f"hip_{far}", "bottom", "min")
    add("bottom", "a", f"{far}_hip", f"Pierna {fl} arriba: cadera (tronco–muslo) {va:.0f}°, la más cerrada.")
    add("bottom", "b", f"{far}_hip", f"Cadera {fl} arriba (tronco–muslo) {vb - va:+.1f}°{small(sure)}.")
    # the near leg at the top (the far one at the bottom)
    va, vb, sure = differences(a, b, f"knee_{near}", "top", "max")
    d = vb - va
    add("top", "a", f"{near}_knee", f"Rodilla {nl} arriba: {va:.0f}° de flexión.")
    add("top", "b", f"{near}_knee", f"Rodilla {nl} arriba {d:+.1f}°" + (": prácticamente igual." if abs(d) < 2 else small(sure) + "."))
    va, vb, sure = at_extreme(a, b, f"ankle_{far}", f"knee_{far}", 0.3, 0.7, "min")
    d = vb - va
    add("top", "b", f"{far}_ankle", f"Tobillo {fl} abajo {d:+.1f}° ({va:.0f}° → {vb:.0f}°): "
        + ("apunta el pie hacia abajo para alcanzar el pedal, en vez de extender la rodilla." if d > 2
           else "el pie queda más plano." if d < -2 else "casi igual.") + small(sure))
    va, vb, sure = at_extreme(a, b, f"knee_{far}", f"knee_{far}", 0.3, 0.7, "min")
    add("top", "a", f"{far}_knee", f"Rodilla {fl} abajo: {va:.0f}° de flexión (pierna del fondo: estimación menos directa).")
    # pushing and recovering (near leg)
    va, vb, sure = differences(a, b, f"knee_{near}", "push", "mean")
    d = vb - va
    add("push", "b", f"{near}_knee", f"Empuje: rodilla {nl} {abs(d):.1f}° "
        + ("más extendida" if d < 0 else "más flexionada") + f" en promedio{small(sure)}.")
    add("push", "a", f"{near}_knee", f"Empuje: la pierna {nl} baja el pedal y la rodilla se extiende.")
    va, vb, sure = differences(a, b, f"ankle_{near}", "recovery", "mean")
    add("recovery", "b", f"{near}_ankle", f"Recobro: tobillo {nl} {vb - va:+.1f}° al subir el pedal{small(sure)}.")
    add("recovery", "a", f"{near}_knee", f"Recobro: la pierna {nl} sube y la rodilla se dobla hasta arriba.")
    return notes
