"""Soccer kick analysis (2D): finds the 5 canonical phases of the kick.

A soccer instep kick recorded with a lateral or 2D camera.
Finds:
  - Run-up (Aproximación)
  - Backswing / PHE (Armado)
  - Forward swing (Balanceo)
  - Ball impact / BI (Impacto)
  - Follow-through (Seguimiento)
"""

from __future__ import annotations

import warnings
import numpy as np

from openkick.core import landmarks as L
from openkick.core.project import Phase
from openkick.i18n import tr
from openkick.plugins import AnalysisPlugin, Result, Table

COLOR_RUNUP = "#2563EB"       # Azul
COLOR_BACKSWING = "#F59E0B"   # Naranja/Ámbar
COLOR_SWING = "#10B981"       # Verde
COLOR_IMPACT = "#EF4444"      # Rojo
COLOR_FOLLOW = "#8B5CF6"      # Púrpura


class KickAnalysis(AnalysisPlugin):
    id = "kick"
    name = {"es": "Análisis de patada (fútbol)", "en": "Soccer kick analysis"}
    description = {"es": "Detecta las 5 fases de la patada de fútbol en 2D: aproximación, armado, balanceo, impacto y seguimiento.",
                   "en": "Detects the 5 soccer kick phases in 2D: run-up, backswing, forward swing, impact and follow-through."}

    def run(self, ctx):
        p, A = ctx.project, ctx.analysis
        fps = p.video.fps if p.video and p.video.fps else 60.0
        n = p.frame_count

        if not p.pose.has_data or n < 15:
            return Result(title=self.label, summary=tr("No pose data found or video is too short."))

        # 1. Identify kicking leg (side)
        side = "right"
        if getattr(p, "subject", None) and getattr(p.subject, "dominant", None):
            dom = p.subject.dominant
            if dom in ("left", "right"):
                side = dom

        xy = p.pose.xy.astype(np.float64)
        ankle_idx = L.INDEX.get(f"{side}_ankle", 28)
        knee_idx = L.INDEX.get(f"{side}_knee", 26)
        hip_idx = L.INDEX.get(f"{side}_hip", 24)

        ankle_xy = xy[:, ankle_idx]
        knee_xy = xy[:, knee_idx]
        hip_xy = xy[:, hip_idx]
        shoulder_idx = L.INDEX.get(f"{side}_shoulder", 12)
        shoulder_xy = xy[:, shoulder_idx]

        # Calculate 2D velocity of the ankle
        dt = 1.0 / fps
        vel_xy = np.gradient(ankle_xy, dt, axis=0)
        spd = np.linalg.norm(vel_xy, axis=1)

        # Smooth velocity
        from scipy.signal import savgol_filter
        fin = np.isfinite(spd)
        if fin.sum() >= 7:
            wl = min(9, fin.sum())
            if wl % 2 == 0: wl -= 1
            spd_smooth = savgol_filter(np.where(fin, spd, 0.0), window_length=wl, polyorder=2)
        else:
            spd_smooth = spd

        # 2. Detect Ball Impact (BI) = peak ankle velocity
        vals = np.where(np.isfinite(spd_smooth), spd_smooth, -np.inf)
        if not np.isfinite(vals).any() or np.max(vals) <= 0:
            bi_frame = n // 2
        else:
            bi_frame = int(np.argmax(vals))

        # 3. Detect Transition from Armado to Balanceo:
        # Biomechanically, backswing ends and forward swing begins at Peak Knee Flexion (PKF)
        # where the knee reaches maximum flexion (minimum angle) before accelerating into the ball.
        knee_ang = A.angle_between(hip_xy, knee_xy, ankle_xy)
        ventana = min(bi_frame, max(20, int(0.60 * fps)))
        inicio = max(0, bi_frame - ventana)
        seg_knee = knee_ang[inicio:bi_frame]
        valid_k = np.where(np.isfinite(seg_knee), seg_knee, np.inf)
        if np.isfinite(valid_k).any() and not np.all(np.isposinf(valid_k)):
            pkf_frame = inicio + int(np.nanargmin(seg_knee))
        else:
            pkf_frame = max(0, bi_frame - max(2, int(0.08 * fps)))

        # Ensure forward swing (Balanceo: PKF -> BI-1) has at least 2-3 frames
        min_swing_frames = max(2, int(0.08 * fps))
        if bi_frame - pkf_frame < min_swing_frames:
            pkf_frame = max(0, bi_frame - min_swing_frames)

        # Armado (Backswing) starts ~0.20s before PKF (minimum 3 frames)
        armado_dur = max(3, int(0.20 * fps))
        armado_start = max(0, pkf_frame - armado_dur)

        # Guarantee at least 1 frame for runup if video allows
        runup_start = max(0, armado_start - int(0.35 * fps))
        impact_start = bi_frame
        impact_end = min(n - 1, bi_frame + max(1, int(0.03 * fps)))
        follow_end = min(n - 1, impact_end + int(0.35 * fps))

        subphases = []
        if armado_start > runup_start:
            subphases.append(Phase(
                name=tr("Run-up") if tr("Run-up") != "Run-up" else "Aproximación",
                start=runup_start,
                end=armado_start - 1,
                color=COLOR_RUNUP,
                kind="runup"
            ))

        subphases.append(Phase(
            name=tr("Backswing") if tr("Backswing") != "Backswing" else "Armado (PHE)",
            start=armado_start,
            end=pkf_frame - 1,
            color=COLOR_BACKSWING,
            kind="backswing"
        ))

        subphases.append(Phase(
            name=tr("Forward swing") if tr("Forward swing") != "Forward swing" else "Balanceo",
            start=pkf_frame,
            end=bi_frame - 1,
            color=COLOR_SWING,
            kind="swing"
        ))

        subphases.append(Phase(
            name=tr("Impact") if tr("Impact") != "Impact" else "Impacto (BI)",
            start=impact_start,
            end=impact_end,
            color=COLOR_IMPACT,
            kind="impact"
        ))

        if follow_end > impact_end:
            subphases.append(Phase(
                name=tr("Follow-through") if tr("Follow-through") != "Follow-through" else "Seguimiento",
                start=impact_end + 1,
                end=follow_end,
                color=COLOR_FOLLOW,
                kind="follow"
            ))

        main_phases = [
            Phase(
                name=tr("Soccer Kick") if tr("Soccer Kick") != "Soccer Kick" else "Patada de Fútbol",
                start=runup_start,
                end=follow_end,
                color="#1E40AF",
                kind="kick"
            )
        ]

        # Apply automatically to the 2D project if not set
        if not p.phases:
            p.phases = main_phases
        if not p.subphases:
            p.subphases = subphases

        # Calculate summary parameters
        t_bi = bi_frame / fps
        t_pkf = pkf_frame / fps
        dur_ms = (t_bi - t_pkf) * 1000.0
        v_px_s = spd[bi_frame] if np.isfinite(spd[bi_frame]) else 0.0

        rows = [
            ["Fotograma de Impacto (BI)", f"Frame {bi_frame}", f"t = {t_bi:.2f} s"],
            ["Transición Balanceo (PKF)", f"Frame {pkf_frame}", f"t = {t_pkf:.2f} s"],
            ["Duración balanceo (PKF→BI)", f"{dur_ms:.0f} ms", "100–120 ms (ref. élite)"],
            ["Velocidad tobillo en BI", f"{v_px_s:.1f} px/s", "Velocidad en plano de imagen"],
        ]
        if p.calibration:
            v_m_s = v_px_s / p.calibration.px_per_m
            rows.append(["Velocidad calibrada en BI", f"{v_m_s:.2f} m/s", "19.6–25.0 m/s (ref. metatarso)"])

        tb = Table(["Evento / Parámetro", "Valor 2D", "Referencia"], rows, "Fases de la Patada")
        return Result(
            title="Análisis 2D de la Patada de Fútbol",
            summary=f"Se detectaron las 5 etapas canónicas de la patada (Aproximación, Armado, Balanceo, Impacto en frame {bi_frame} y Seguimiento).",
            tables=[tb]
        )


PLUGINS = [KickAnalysis()]

