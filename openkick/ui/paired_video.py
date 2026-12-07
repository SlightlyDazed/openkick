"""The comparison video: two pedalling sessions side by side, seen from their side cameras, stroke
against stroke, with the angles at the joints, notes that point at them, markers and the pedal's
position drawn over the pictures, kept off the rider. Also the window that shows it and edits the
notes before exporting it."""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QFont, QFontMetricsF, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView, QLabel,
                               QMessageBox, QPushButton, QSlider, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout)

from openkick import APP_NAME
from openkick.core.video import VideoReader
from openkick.multiview import geometry as G
from openkick.multiview import paired as PV
from openkick.ui import theme

I = G.IDX
W, H = 1920, 1080
CARD = QColor(12, 14, 18, 190)              # the notes' boxes: dark, letting the picture show through
EDGE = QColor(255, 255, 255, 40)
AMBER = QColor("#F2B05E")
SIDE = {"left": QColor(theme.LEFT), "right": QColor(theme.RIGHT)}
MOMENT_COLOR = {"bottom": QColor("#F2B05E"), "recovery": QColor("#7FB3F5"), "top": QColor("#A3C25A"),
                "push": QColor("#E07A72")}


def _font(px: float, weight: int = 400) -> QFont:
    f = theme.font(px, weight)
    return f


class PairedVideo:
    """Frames of the comparison video. a is the reference (left panel), b the other one."""

    def __init__(self, a: PV.Side, b: PV.Side, notes: list[dict], speed: float = 0.75, fps: float = 60.0):
        self.a, self.b, self.notes, self.speed, self.fps = a, b, notes, speed, fps
        self.n = len(a.starts) - 1
        self.count = PV.frames(a, speed, fps)
        self.readers = [VideoReader(s.session.views[s.view].meta) for s in (a, b)]
        self.panels = [QRectF(0, 0, W / 2, H), QRectF(W / 2, 0, W / 2, H)]
        self.crops = [self._crop(s, p) for s, p in zip((a, b), self.panels)]
        self._boxes: dict = {}

    def close(self):
        for r in self.readers:
            r.close()

    # ── where things are ──
    def phase(self, i: int) -> float:
        return self.n * i / max(1, self.count - 1)

    def _crop(self, s: PV.Side, panel: QRectF) -> QRectF:
        """The part of the video shown in the panel: the rider and the bike, with room around
        them for the notes, at the panel's shape."""
        v = s.session.views[s.view]
        rows = np.arange(s.starts[0], s.starts[-1] + 1, 3)
        pts = np.concatenate([s.session.projection(s.view, int(r)) for r in rows])
        pts = pts[np.isfinite(pts).all(axis=1)]
        x0, y0 = np.percentile(pts, 1, axis=0)
        x1, y1 = np.percentile(pts, 99, axis=0)
        w, h = x1 - x0, y1 - y0
        x0, x1 = x0 - 0.55 * w, x1 + 0.55 * w              # the wheels, and room for the notes
        y0, y1 = y0 - 0.12 * h, y1 + 0.10 * h
        aspect = panel.width() / panel.height()
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        w, h = x1 - x0, y1 - y0
        if w / h > aspect:
            h = w / aspect
        else:
            w = h * aspect
        vw, vh = v.meta.width, v.meta.height
        w, h = min(w, vw), min(h, vh)
        if w / h > aspect:
            w = h * aspect
        else:
            h = w / aspect
        cx, cy = min(max(cx, w / 2), vw - w / 2), min(max(cy, h / 2), vh - h / 2)
        return QRectF(cx - w / 2, cy - h / 2, w, h)

    def _map(self, k: int, p) -> QPointF:
        c, panel = self.crops[k], self.panels[k]
        return QPointF(panel.left() + (p[0] - c.left()) / c.width() * panel.width(),
                       panel.top() + (p[1] - c.top()) / c.height() * panel.height())

    def _rider_box(self, k: int, stroke: int, moment: str) -> QRectF:
        """Where the rider is in panel k over the stretch of `moment` in stroke `stroke`."""
        key = (k, stroke, moment)
        if key not in self._boxes:
            s = (self.a, self.b)[k]
            _, _, lo, hi = next(m for m in PV.MOMENTS if m[0] == moment)
            pts = []
            for f in np.linspace(lo, hi, 7):
                ph = min(max(stroke + f, 0.0), self.n - 1e-6)
                P = s.session.projection(s.view, s.row_at(ph))
                pts += [self._map(k, p) for p in P if np.isfinite(p).all()]
            xs, ys = [p.x() for p in pts], [p.y() for p in pts]
            self._boxes[key] = QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)).adjusted(-30, -30, 30, 30)
        return self._boxes[key]

    # ── one frame ──
    def frame(self, i: int) -> QImage:
        img = QImage(W, H, QImage.Format_RGB888)
        img.fill(QColor("#0E0F11"))
        p = QPainter(img)
        p.setRenderHint(QPainter.Antialiasing)
        p.setRenderHint(QPainter.SmoothPixmapTransform)
        phase = self.phase(i)
        stroke = min(int(phase), self.n - 1)
        moment = PV.moment_of(phase)
        for k, s in enumerate((self.a, self.b)):
            self._panel(p, k, s, phase, stroke, moment)
        p.setPen(QPen(QColor(0, 0, 0), 4))
        p.drawLine(QPointF(W / 2, 0), QPointF(W / 2, H))
        self._legend(p)
        p.end()
        return img

    def _panel(self, p: QPainter, k: int, s: PV.Side, phase: float, stroke: int, moment: str):
        panel = self.panels[k]
        row = s.row_at(phase)
        f = s.session.frame_of(s.view, row)
        rgb = np.ascontiguousarray(self.readers[k].frame(f))
        pic = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888)
        p.save()
        p.setClipRect(panel)
        p.drawImage(panel, pic, self.crops[k])
        shade = QColor(0, 0, 0, 40)
        p.fillRect(panel, shade)
        P = s.session.projection(s.view, row)
        self._skeleton(p, k, s, P)
        self._tags(p, k, s, P, phase)
        self._notes(p, k, s, P, phase, stroke, moment)
        self._header(p, k, s, stroke, moment)
        self._clock(p, k, phase, moment)
        p.restore()

    def _skeleton(self, p: QPainter, k: int, s: PV.Side, P):
        far = "right" if s.near == "left" else "left"
        for a, b in G.BONES:
            if not (np.isfinite(P[I[a]]).all() and np.isfinite(P[I[b]]).all()):
                continue
            side = "left" if a.startswith("left") or b.startswith("left") else "right" if (a.startswith("right") or b.startswith("right")) else ""
            c = QColor(SIDE[side]) if side else QColor(235, 235, 235)
            if side == far:
                c.setAlpha(150)
            if side and not (a.startswith(side) and b.startswith(side)):
                c = QColor(235, 235, 235, 200)
            p.setPen(QPen(c, 4.5 if side == s.near else 3.0, Qt.SolidLine, Qt.RoundCap))
            p.drawLine(self._map(k, P[I[a]]), self._map(k, P[I[b]]))
        for j in range(len(P)):
            if np.isfinite(P[j]).all() and j in G.BODY:
                name = G.HALPE26[j]
                c = SIDE.get(name.split("_")[0], QColor(235, 235, 235))
                p.setPen(QPen(QColor(15, 15, 15), 1.5))
                p.setBrush(c)
                p.drawEllipse(self._map(k, P[j]), 5.5, 5.5)
        # the near knee's angle drawn as an arc
        hip, knee, ankle = (self._map(k, P[I[f"{s.near}_{j}"]]) for j in ("hip", "knee", "ankle"))
        a1 = np.degrees(np.arctan2(-(hip.y() - knee.y()), hip.x() - knee.x()))
        a2 = np.degrees(np.arctan2(-(ankle.y() - knee.y()), ankle.x() - knee.x()))
        span = (a2 - a1 + 540) % 360 - 180
        c = QColor(SIDE[s.near])
        c.setAlpha(170)
        p.setPen(QPen(c, 3))
        p.setBrush(Qt.NoBrush)
        p.drawArc(QRectF(knee.x() - 38, knee.y() - 38, 76, 76), int(a1 * 16), int(span * 16))

    def _tag(self, p: QPainter, at: QPointF, text: str, color: QColor, sub: str = "", warn: bool = False):
        p.setFont(_font(19, 600))
        fm = QFontMetricsF(p.font())
        w = fm.horizontalAdvance(text) + 18
        sw = 0.0
        if sub:
            p.setFont(_font(16, 600))
            sw = QFontMetricsF(p.font()).horizontalAdvance(sub) + 14
        r = QRectF(at.x(), at.y() - 15, w + sw, 30)
        p.setPen(Qt.NoPen)
        p.setBrush(CARD)
        p.drawRoundedRect(r, 6, 6)
        p.setBrush(color)
        p.drawRoundedRect(QRectF(r.left(), r.top(), 5, r.height()), 2, 2)
        p.setFont(_font(19, 600))
        p.setPen(QColor(245, 245, 245))
        p.drawText(QRectF(r.left() + 10, r.top(), w - 10, r.height()), Qt.AlignVCenter | Qt.AlignLeft, text)
        if sub:
            p.setFont(_font(16, 600))
            p.setPen(AMBER if warn else QColor(200, 200, 200))
            p.drawText(QRectF(r.left() + w, r.top(), sw, r.height()), Qt.AlignVCenter | Qt.AlignLeft, sub)

    def _tags(self, p: QPainter, k: int, s: PV.Side, P, phase: float):
        far = "right" if s.near == "left" else "left"
        spots = [("knee", s.near, (30, 20)), ("hip", s.near, (-170, -50)), ("ankle", s.near, (34, 34)),
                 ("knee", far, (30, -52)), ("ankle", far, (34, -10))]
        for joint, side, (dx, dy) in spots:
            pt = P[I[f"{side}_{joint}"]]
            if not np.isfinite(pt).all():
                continue
            key = f"{joint}_{side}"
            v = s.series[key][s.row_at(phase)]
            name = {"knee": "Rodilla", "hip": "Cadera", "ankle": "Tobillo"}[joint]
            text = f"{name} {v:.0f}°"
            sub, warn = "", False
            if k == 1:                          # the difference of the typical strokes, as the notes give it
                ma, sda = self.a.typical(key, phase)
                mb, sdb = self.b.typical(key, phase)
                d = mb - ma
                warn = abs(d) > max(2 * max(sda, sdb), 2.0)
                sub = f"Δ {d:+.1f}°"
            q = self._map(k, pt)
            c = QColor(SIDE[side])
            if side == far:
                c.setAlpha(170)
            p.setPen(QPen(QColor(255, 255, 255, 120), 1.2))
            target = QPointF(q.x() + dx, min(q.y() + dy, H - 95))     # clear of the legend at the foot
            p.drawLine(q, QPointF(target.x(), target.y()))
            self._tag(p, target, text, c, sub, warn)

    def _notes(self, p: QPainter, k: int, s: PV.Side, P, phase: float, stroke: int, moment: str):
        panel = self.panels[k]
        mine = [n for n in self.notes if n["moment"] == moment and n["panel"] == ("a" if k == 0 else "b") and n["text"].strip()]
        if not mine:
            return
        _, _, lo, hi = next(m for m in PV.MOMENTS if m[0] == moment)
        f = phase % 1.0
        if moment == "bottom" and f > 0.5:
            f -= 1.0
        fade = max(0.0, min(1.0, (f - lo) / 0.035, (hi - f) / 0.035))
        box = self._rider_box(k, stroke, moment)
        width = 380.0
        free = [QRectF(panel.left() + 22, panel.top() + 130, box.left() - panel.left() - 44, panel.height() - 230),
                QRectF(box.right() + 22, panel.top() + 205, panel.right() - box.right() - 44, panel.height() - 305)]  # below the pedal clock
        free = [r for r in free if r.width() >= 230]
        p.setFont(_font(20))
        fm = QFontMetricsF(p.font())
        y = {id(r): r.top() for r in free}
        for n in mine:
            if not free:
                break
            region = max(free, key=lambda r: r.width() - (y[id(r)] - r.top()) * 0.5)
            w = min(width, region.width())
            text_r = fm.boundingRect(QRectF(0, 0, w - 30, 2000), Qt.TextWordWrap, n["text"])
            h = text_r.height() + 26
            r = QRectF(region.left() if region.left() < box.left() else region.right() - w, y[id(region)], w, h)
            if r.bottom() > region.bottom():
                continue
            y[id(region)] = r.bottom() + 16
            joint = n.get("joint") or ""
            alpha = int(255 * fade)
            accent = QColor(MOMENT_COLOR[moment])
            if joint and joint in I and np.isfinite(P[I[joint]]).all():
                q = self._map(k, P[I[joint]])
                anchor = QPointF(r.right() if r.center().x() < q.x() else r.left(), r.center().y())
                line = QColor(accent)
                line.setAlpha(int(220 * fade))
                p.setPen(QPen(line, 2.2, Qt.DashLine))
                p.drawLine(anchor, q)
                p.setPen(QPen(line, 2.5))
                p.setBrush(Qt.NoBrush)
                p.drawEllipse(q, 13, 13)
            bg = QColor(CARD)
            bg.setAlpha(int(CARD.alpha() * fade))
            p.setPen(QPen(QColor(255, 255, 255, int(40 * fade)), 1))
            p.setBrush(bg)
            p.drawRoundedRect(r, 8, 8)
            accent.setAlpha(alpha)
            p.setPen(Qt.NoPen)
            p.setBrush(accent)
            p.drawRoundedRect(QRectF(r.left(), r.top(), 6, r.height()), 3, 3)
            p.setPen(QColor(245, 245, 245, alpha))
            p.drawText(r.adjusted(18, 13, -12, -13), Qt.TextWordWrap, n["text"])

    def _header(self, p: QPainter, k: int, s: PV.Side, stroke: int, moment: str):
        panel = self.panels[k]
        r = QRectF(panel.left() + 22, panel.top() + 22, 420, 92)
        p.setPen(Qt.NoPen)
        p.setBrush(CARD)
        p.drawRoundedRect(r, 10, 10)
        p.setBrush(QColor(theme.ACCENT) if k == 1 else QColor(220, 220, 220))
        p.drawRoundedRect(QRectF(r.left(), r.top(), 7, r.height()), 3, 3)
        p.setPen(QColor(250, 250, 250))
        p.setFont(_font(32, 600))
        p.drawText(QRectF(r.left() + 20, r.top() + 8, r.width() - 24, 44), Qt.AlignVCenter, s.label.capitalize())
        p.setFont(_font(19))
        p.setPen(QColor(210, 210, 210))
        tag = "referencia" if k == 0 else f"comparado con {self.a.label}"
        p.drawText(QRectF(r.left() + 20, r.top() + 52, r.width() - 24, 30), Qt.AlignVCenter,
                   f"Pedalada {stroke + 1}/{self.n} · {tag}")

    def _clock(self, p: QPainter, k: int, phase: float, moment: str):
        """The pedal's position: the near leg's foot going round, from the bottom."""
        panel = self.panels[k]
        c = QPointF(panel.right() - 90, panel.top() + 92)
        R = 52
        p.setPen(Qt.NoPen)
        p.setBrush(CARD)
        p.drawEllipse(c, R + 18, R + 18)
        for key, _, lo, hi in PV.MOMENTS:
            col = QColor(MOMENT_COLOR[key])
            col.setAlpha(255 if key == moment else 70)
            p.setPen(QPen(col, 7, Qt.SolidLine, Qt.FlatCap))
            start = 270 - lo * 360               # the bottom of the circle is the start of the stroke
            p.drawArc(QRectF(c.x() - R, c.y() - R, 2 * R, 2 * R), int(start * 16), int(-(hi - lo) * 360 * 16))
        ang = np.radians(270 - (phase % 1.0) * 360)
        foot = QPointF(c.x() + R * np.cos(ang), c.y() - R * np.sin(ang))
        p.setPen(QPen(QColor(240, 240, 240), 3))
        p.drawLine(c, foot)
        p.setBrush(QColor(MOMENT_COLOR[moment]))
        p.drawEllipse(foot, 8, 8)
        p.setFont(_font(17, 600))
        p.setPen(QColor(240, 240, 240))
        p.drawText(QRectF(c.x() - 90, c.y() + R + 20, 180, 26), Qt.AlignCenter, PV.moment_label(moment))

    def _legend(self, p: QPainter):
        text = (f"Cámara lenta ×{self.speed:g} · pedaladas alineadas por la posición del pedal · ángulos 3D: rodilla en flexión "
                f"(0° = recta), cadera tronco–muslo, tobillo pierna–pie · Δ = {self.b.label} − {self.a.label} en la pedalada típica, "
                "en ámbar si supera la variación entre pedaladas")
        p.setFont(_font(16))
        fm = QFontMetricsF(p.font())
        w = min(W - 80, fm.horizontalAdvance(text) + 40)
        r = QRectF((W - w) / 2, H - 52, w, 36)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(12, 14, 18, 200))
        p.drawRoundedRect(r, 8, 8)
        p.setPen(QColor(220, 220, 220))
        p.drawText(r, Qt.AlignCenter, fm.elidedText(text, Qt.ElideRight, int(w - 30)))

    # ── the file ──
    def export(self, path: str, progress=None) -> int:
        import av
        with av.open(path, "w") as out:
            codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
            stream = out.add_stream(codec, rate=Fraction(self.fps).limit_denominator(1000))
            stream.width, stream.height, stream.pix_fmt = W, H, "yuv420p"
            if codec == "libx264":
                stream.options = {"crf": "18", "preset": "medium"}
            for i in range(self.count):
                img = self.frame(i)
                arr = np.frombuffer(img.constBits(), np.uint8).reshape(H, img.bytesPerLine())[:, :W * 3].reshape(H, W, 3)
                for packet in stream.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")):
                    out.mux(packet)
                if progress and progress(i + 1, self.count) is False:
                    break
            for packet in stream.encode():
                out.mux(packet)
        return self.count


class PairedVideoDialog(QDialog):
    """See the comparison video, edit its notes and export it."""

    def __init__(self, a_session, b_session, a_label: str, b_label: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Video comparativo")
        self.resize(1500, 900)
        self.sessions, self.labels = (a_session, b_session), (a_label, b_label)
        self.video = None
        lay = QHBoxLayout(self)
        left = QVBoxLayout()
        self.view = QLabel()
        self.view.setMinimumSize(960, 540)
        self.view.setAlignment(Qt.AlignCenter)
        self.view.setStyleSheet("background: #0E0F11;")
        left.addWidget(self.view, 1)
        row = QHBoxLayout()
        self.play_btn = QPushButton("▶")
        self.play_btn.setFixedWidth(44)
        self.play_btn.clicked.connect(self._play)
        row.addWidget(self.play_btn)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self._show)
        row.addWidget(self.slider, 1)
        row.addWidget(QLabel("Pedaladas"))
        self.strokes = QSpinBox()
        self.strokes.setRange(1, 12)
        self.strokes.setValue(5)
        row.addWidget(self.strokes)
        row.addWidget(QLabel("Velocidad"))
        self.speed = QComboBox()
        for v in (0.1, 0.15, 0.2, 0.25, 0.5, 0.75, 1.0):
            self.speed.addItem(f"×{v:g}", v)
        self.speed.setCurrentIndex(5)
        row.addWidget(self.speed)
        left.addLayout(row)
        lay.addLayout(left, 3)

        right = QVBoxLayout()
        right.addWidget(QLabel("<b>Notas del video</b> · se editan aquí; cada una aparece en su momento del pedaleo"))
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Momento", "Video", "Señala", "Texto"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QAbstractItemView.AllEditTriggers)
        hh = self.table.horizontalHeader()
        for c in range(3):
            hh.setSectionResizeMode(c, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.setWordWrap(True)
        self.table.itemChanged.connect(lambda *_: self._notes_changed())
        right.addWidget(self.table, 1)
        buttons = QHBoxLayout()
        add = QPushButton("Añadir nota")
        add.clicked.connect(self._add_note)
        buttons.addWidget(add)
        rm = QPushButton("Quitar nota")
        rm.clicked.connect(self._remove_note)
        buttons.addWidget(rm)
        reset = QPushButton("Restablecer")
        reset.setToolTip("Volver a las notas calculadas a partir de los resultados")
        reset.clicked.connect(self._reset)
        buttons.addWidget(reset)
        right.addLayout(buttons)
        export = QPushButton("Exportar video…")
        export.setProperty("primary", True)
        export.clicked.connect(self.export)
        right.addWidget(export)
        lay.addLayout(right, 2)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._tick)
        self.strokes.valueChanged.connect(self._build)
        self.speed.currentIndexChanged.connect(self._build)
        self._build()

    # the video and its notes
    def _build(self):
        if self.video:
            self.video.close()
        n = self.strokes.value()
        self.a, self.b = (PV.prepare(s, lb, n) for s, lb in zip(self.sessions, self.labels))
        if not hasattr(self, "notes"):
            self.notes = PV.default_notes(self.a, self.b)
            self._fill()
        self.video = PairedVideo(self.a, self.b, self.notes, self.speed.currentData(), 60.0)
        self.slider.setRange(0, self.video.count - 1)
        self._show(self.slider.value())

    MOMENTS = {k: lb for k, lb, _, _ in PV.MOMENTS}
    JOINTS = ["", "left_hip", "left_knee", "left_ankle", "right_hip", "right_knee", "right_ankle"]
    JOINT_NAMES = {"": "—", "left_hip": "Cadera izq.", "left_knee": "Rodilla izq.", "left_ankle": "Tobillo izq.",
                   "right_hip": "Cadera der.", "right_knee": "Rodilla der.", "right_ankle": "Tobillo der."}

    def _fill(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.notes))
        for r, n in enumerate(self.notes):
            m = QComboBox()
            for k, lb in self.MOMENTS.items():
                m.addItem(lb, k)
            m.setCurrentIndex(list(self.MOMENTS).index(n["moment"]))
            m.currentIndexChanged.connect(lambda *_: self._notes_changed())
            self.table.setCellWidget(r, 0, m)
            v = QComboBox()
            v.addItem(self.labels[0], "a")
            v.addItem(self.labels[1], "b")
            v.setCurrentIndex(0 if n["panel"] == "a" else 1)
            v.currentIndexChanged.connect(lambda *_: self._notes_changed())
            self.table.setCellWidget(r, 1, v)
            j = QComboBox()
            for name in self.JOINTS:
                j.addItem(self.JOINT_NAMES.get(name, "—"), name)
            j.setCurrentIndex(self.JOINTS.index(n.get("joint", "")) if n.get("joint", "") in self.JOINTS else 0)
            j.currentIndexChanged.connect(lambda *_: self._notes_changed())
            self.table.setCellWidget(r, 2, j)
            self.table.setItem(r, 3, QTableWidgetItem(n["text"]))
        self.table.resizeRowsToContents()
        self.table.blockSignals(False)

    def _notes_changed(self):
        notes = []
        for r in range(self.table.rowCount()):
            text = self.table.item(r, 3).text() if self.table.item(r, 3) else ""
            notes.append({"moment": self.table.cellWidget(r, 0).currentData(), "panel": self.table.cellWidget(r, 1).currentData(),
                          "joint": self.table.cellWidget(r, 2).currentData(), "text": text})
        self.notes[:] = notes
        self._show(self.slider.value())

    def _add_note(self):
        self.notes.append({"moment": PV.moment_of(self.video.phase(self.slider.value())), "panel": "b", "joint": "", "text": "Nota nueva"})
        self._fill()
        self._show(self.slider.value())

    def _remove_note(self):
        r = self.table.currentRow()
        if 0 <= r < len(self.notes):
            del self.notes[r]
            self._fill()
            self._show(self.slider.value())

    def _reset(self):
        self.notes[:] = PV.default_notes(self.a, self.b)
        self._fill()
        self._show(self.slider.value())

    def _show(self, i: int):
        if not self.video:
            return
        img = self.video.frame(int(i))
        pm = QPixmap.fromImage(img).scaled(self.view.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        self.view.setPixmap(pm)

    def _play(self):
        if self.timer.isActive():
            self.timer.stop()
            self.play_btn.setText("▶")
        else:
            self.timer.start(int(1000 / 30))
            self.play_btn.setText("❚❚")

    def _tick(self):
        self.slider.setValue((self.slider.value() + 2) % self.video.count)

    def export(self):
        from PySide6.QtWidgets import QApplication, QProgressDialog
        path, _ = QFileDialog.getSaveFileName(self, "Exportar video comparativo", "comparacion.mp4", "MP4 (*.mp4)")
        if not path:
            return
        if not path.lower().endswith(".mp4"):
            path += ".mp4"
        self.timer.stop()
        dlg = QProgressDialog("Exportando el video comparativo…", "Cancelar", 0, self.video.count, self)
        dlg.setWindowTitle(APP_NAME)
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)

        def progress(done, total):
            dlg.setValue(done)
            QApplication.processEvents()
            return not dlg.wasCanceled()
        try:
            self.video.export(path, progress)
            Path(path).with_suffix(".notas.json").write_text(json.dumps(self.notes, ensure_ascii=False, indent=1), encoding="utf-8")
        except Exception as e:  # noqa: BLE001 - reported to the user
            dlg.close()
            QMessageBox.critical(self, APP_NAME, f"No se pudo exportar el video:\n{e}")
            return
        dlg.close()
        QMessageBox.information(self, APP_NAME, f"Video guardado: {path}\nLas notas quedaron en {Path(path).with_suffix('.notas.json').name}.")

    def closeEvent(self, e):
        self.timer.stop()
        if self.video:
            self.video.close()
        super().closeEvent(e)
