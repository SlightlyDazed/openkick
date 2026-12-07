"""Kick phases and biomechanical measures from the 3D reconstruction of a soccer kick.

Detects the 5 canonical phases of the instep kick:
  1. Aproximación (Run-up)
  2. Armado (Backswing / PHE)
  3. Balanceo (Forward Swing)
  4. Impacto (Ball Impact / BI)
  5. Seguimiento (Follow-through)
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from openkick.core import landmarks as L
from openkick.core import templates as TPL
from openkick.core.project import Phase
from openkick.i18n import tr
from openkick.multiview.geometry import IDX
from openkick.multiview import template3d
from openkick.plugins import Result, Table

# Phase colors for the timeline blocks
COLOR_RUNUP = "#2563EB"       # Azul: Aproximación
COLOR_BACKSWING = "#F59E0B"   # Ámbar/Naranja: Armado (PHE)
COLOR_SWING = "#10B981"       # Verde esmeralda: Balanceo
COLOR_IMPACT = "#EF4444"      # Rojo: Impacto
COLOR_FOLLOW = "#8B5CF6"      # Púrpura: Seguimiento


@dataclass
class Kick:
    side: str                                         # "right" or "left" (kicking leg)
    events: dict                                      # detected event indices & times
    phases: list = field(default_factory=list)        # main cycle / stride equivalent
    subphases: list = field(default_factory=list)     # 5 distinct kick phases
    result: object = None                             # openkick.plugins.Result with summary tables
    measures: dict = field(default_factory=dict)      # scalar biomechanical metrics

    def phase_at(self, row: int):
        return next((p for p in self.phases if p.start <= row <= p.end), None)

    def subphase_at(self, row: int):
        return next((p for p in self.subphases if p.start <= row <= p.end), None)


def analyse(X: np.ndarray, t: np.ndarray, dominant: str = "right") -> Kick | None:
    """Analyse the kick motion from 3D coordinates.
    X: (N, 26, 3), t: (N,) in seconds.
    """
    if len(t) < 20 or len(X) < 20:
        return None

    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / 60.0
    fps = 1.0 / dt if dt > 0 else 60.0
    side = dominant if dominant in ("left", "right") else "right"

    # Distal landmark velocity (ankle)
    ankle_idx = IDX.get(f"{side}_ankle")
    if ankle_idx is None:
        return None

    ankle = X[:, ankle_idx]
    vel = np.gradient(ankle, dt, axis=0)
    spd = np.linalg.norm(vel, axis=1)

    # Angles from kick template
    tpl = TPL.find("kick")
    if tpl is None:
        return None

    ang_list = template3d.angles(X, t, tpl)
    rod = ang_list[0][1] if len(ang_list) > 0 else np.full(len(t), np.nan)
    cad = ang_list[1][1] if len(ang_list) > 1 else np.full(len(t), np.nan)

    # 1. Detect Ball Impact (BI) = peak ankle speed
    valid_spd = np.where(np.isfinite(spd), spd, -np.inf)
    if not np.isfinite(valid_spd).any() or np.max(valid_spd) <= 0:
        return None
    bi_frame = int(np.argmax(valid_spd))

    # 2. Detect Peak Hip Extension (PHE) = minimum hip angle before BI
    ventana = min(bi_frame, max(30, int(0.5 * fps)))
    inicio_ventana = max(0, bi_frame - ventana)
    seg_cad = cad[inicio_ventana:bi_frame]
    valid_cad = np.where(np.isfinite(seg_cad), seg_cad, np.inf)

    if np.isfinite(valid_cad).any() and not np.all(np.isinf(valid_cad)):
        phe_frame = inicio_ventana + int(np.argmin(valid_cad))
    else:
        phe_frame = max(0, bi_frame - int(0.2 * fps))

    # 3. Detect Start of Run-up / Plant Foot
    # Runup starts ~0.4s to 0.7s before PHE, or at beginning of clip
    runup_start = max(0, phe_frame - int(0.4 * fps))
    
    # 4. Impact Window (BI is ~1 to 2 frames around contact)
    impact_start = bi_frame
    impact_end = min(len(t) - 1, bi_frame + max(1, int(0.03 * fps)))

    # 5. Follow-through ends ~0.3s to 0.5s after BI or end of clip
    follow_end = min(len(t) - 1, impact_end + int(0.35 * fps))

    # Construct the subphases
    subphases = []
    
    # Phase 1: Aproximación (Run-up)
    if phe_frame > runup_start:
        subphases.append(Phase(
            name=tr("Run-up") if tr("Run-up") != "Run-up" else "Aproximación",
            start=runup_start,
            end=phe_frame - 1,
            color=COLOR_RUNUP,
            kind="runup"
        ))

    # Phase 2: Armado (Backswing / PHE)
    # The backswing reaches up to maximum knee flexion / PHE
    subphases.append(Phase(
        name=tr("Backswing") if tr("Backswing") != "Backswing" else "Armado (PHE)",
        start=phe_frame,
        end=min(bi_frame - 1, phe_frame + max(1, (bi_frame - phe_frame) // 3)),
        color=COLOR_BACKSWING,
        kind="backswing"
    ))

    # Phase 3: Balanceo (Forward Swing)
    swing_start = subphases[-1].end + 1
    if bi_frame - 1 >= swing_start:
        subphases.append(Phase(
            name=tr("Forward swing") if tr("Forward swing") != "Forward swing" else "Balanceo",
            start=swing_start,
            end=bi_frame - 1,
            color=COLOR_SWING,
            kind="swing"
        ))

    # Phase 4: Impacto (Ball Impact)
    subphases.append(Phase(
        name=tr("Impact") if tr("Impact") != "Impact" else "Impacto (BI)",
        start=impact_start,
        end=impact_end,
        color=COLOR_IMPACT,
        kind="impact"
    ))

    # Phase 5: Seguimiento (Follow-through)
    if follow_end > impact_end:
        subphases.append(Phase(
            name=tr("Follow-through") if tr("Follow-through") != "Follow-through" else "Seguimiento",
            start=impact_end + 1,
            end=follow_end,
            color=COLOR_FOLLOW,
            kind="follow"
        ))

    # Main phase (the whole kick gesture)
    main_phases = [
        Phase(
            name=tr("Soccer Kick") if tr("Soccer Kick") != "Soccer Kick" else "Patada de Fútbol",
            start=runup_start,
            end=follow_end,
            color="#1E40AF",
            kind="kick"
        )
    ]

    # Compute key measures for summary report
    t_bi = float(t[bi_frame])
    t_phe = float(t[phe_frame])
    dur_swing_ms = (t_bi - t_phe) * 1000.0

    knee_flex_max = float(np.nanmax(rod[:bi_frame])) if np.isfinite(rod[:bi_frame]).any() else np.nan
    knee_bi = float(rod[bi_frame]) if np.isfinite(rod[bi_frame]) else np.nan
    hip_phe = float(cad[phe_frame]) if np.isfinite(cad[phe_frame]) else np.nan
    hip_bi = float(cad[bi_frame]) if np.isfinite(cad[bi_frame]) else np.nan
    v_bi = float(spd[bi_frame]) if np.isfinite(spd[bi_frame]) else np.nan

    measures = {
        "v_foot_bi": v_bi,
        "knee_flex_max": knee_flex_max,
        "knee_bi": knee_bi,
        "hip_phe": hip_phe,
        "hip_bi": hip_bi,
        "swing_ms": dur_swing_ms,
    }

    # Build PluginResult table
    rows = [
        ["Velocidad tobillo en impacto (BI)", f"{v_bi:.2f} m/s", "19.6–25.0 m/s (metatarso)"],
        ["Flexión máx. rodilla (armado)", f"{knee_flex_max:.1f}°", "90–120°"],
        ["Rodilla en impacto (BI)", f"{knee_bi:.1f}°", "0–25°"],
        ["Extensión cadera en PHE", f"{hip_phe:.1f}°", "−20 a −30°"],
        ["Cadera en impacto (BI)", f"{hip_bi:.1f}°", "20–40°"],
        ["Duración balanceo (PHE→BI)", f"{dur_swing_ms:.0f} ms", "100–120 ms"],
    ]
    summary_table = Table(["Parámetro", "Valor Medido", "Referencia Literatura"], rows, "Cinemática de la Patada")
    result = Result(
        title="Análisis Cinemático 3D de la Patada",
        tables=[summary_table],
        summary="Fases biomecánicas automáticas detectadas a partir de la velocidad distal del pie y los ángulos articulares 3D."
    )

    events = {
        "runup_start": runup_start,
        "PHE": phe_frame,
        "BI": bi_frame,
        "follow_end": follow_end,
    }

    return Kick(
        side=side,
        events=events,
        phases=main_phases,
        subphases=subphases,
        result=result,
        measures=measures
    )

