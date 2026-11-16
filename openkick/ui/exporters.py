"""Exports that need Qt rendering: video with drawings and the PDF report."""

from __future__ import annotations

import html
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from PySide6.QtCore import QMarginsF, QSizeF, QThread, QUrl, Signal
from PySide6.QtGui import QImage, QPageLayout, QPageSize, QPainter, QPdfWriter, QTextDocument

from openkick import AUTHOR, __version__
from openkick.core import analysis as A
from openkick.core import templates
from openkick.core.project import Project
from openkick.core.video import iter_frames
from openkick.i18n import tr
from openkick.plugins import PluginContext
from openkick.ui import overlay


class VideoExportWorker(QThread):
    progress = Signal(int, int)
    done = Signal(str)
    failed = Signal(str)

    def __init__(self, project: Project, path: str, layers: dict):
        super().__init__()
        self.project, self.path, self.layers = project, path, dict(layers)
        self._stop = False

    def stop(self):
        self._stop = True

    def run(self):
        try:
            self._run()
            self.done.emit("" if self._stop else self.path)
        except Exception as e:  # noqa: BLE001
            self.failed.emit(str(e))

    def _run(self):
        p = self.project
        meta = p.video
        w, h = meta.width - meta.width % 2, meta.height - meta.height % 2
        opts = overlay.Options(layers=self.layers, k=max(1.0, meta.width / 1100), show_markers=False)
        view = overlay.View(1.0, 0.0, 0.0)
        with av.open(self.path, "w") as out:
            codec = "libx264" if "libx264" in av.codecs_available else "mpeg4"
            stream = out.add_stream(codec, rate=Fraction(meta.fps).limit_denominator(100000))
            stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
            stream.time_base = meta.time_base
            # the encoder counts in the video's own ticks too: counting in frames of the mean rate,
            # two frames of a variable-rate video (phones, messaging apps) closer than the mean
            # would get the same time and the muxer refuses the second
            stream.codec_context.time_base = meta.time_base
            if codec == "libx264":
                stream.options = {"crf": "18", "preset": "medium"}
            else:
                stream.bit_rate = 8_000_000
            first = meta.first_pts
            last_pts = -1
            for i, rgb in iter_frames(meta):
                if self._stop:
                    break
                img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888).copy()
                painter = QPainter(img)
                overlay.paint(painter, p, i, view, opts)
                painter.end()
                img = img.convertToFormat(QImage.Format_RGB888)
                arr = np.frombuffer(img.constBits(), np.uint8).reshape(img.height(), img.bytesPerLine())
                arr = arr[:, : img.width() * 3].reshape(img.height(), img.width(), 3)[:h, :w]
                frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(arr), format="rgb24")
                pts = meta.pts[i] - first
                if pts <= last_pts:
                    pts = last_pts + 1
                last_pts = pts
                frame.pts = pts
                frame.time_base = meta.time_base
                for packet in stream.encode(frame):
                    out.mux(packet)
                self.progress.emit(i + 1, meta.frame_count)
            for packet in stream.encode():
                out.mux(packet)


# ── PDF report ─────────────────────────────────────────────────────────


CSS = """
body { font-family: 'IBM Plex Sans'; color: #1D2430; font-size: 9.5pt; }
h1 { font-size: 18pt; font-weight: 600; margin: 0 0 2pt 0; }
h2 { font-size: 12pt; font-weight: 600; margin: 14pt 0 5pt 0; }
h3 { font-size: 10pt; font-weight: 600; margin: 9pt 0 3pt 0; }
.meta { color: #6B6F78; }
table { border-collapse: collapse; width: 100%; }
th { background: #F2F2EF; color: #3D4550; text-align: left; font-weight: 600; }
th.num { text-align: right; }
td { border-bottom: 1px solid #E6E6E2; }
td.num { text-align: right; }
td.strong { font-weight: 600; }
td.key { color: #6B6F78; }
td.flag { color: #A4530C; font-weight: 600; white-space: nowrap; }
td.dot { color: #A4530C; font-weight: 600; }
.caption { color: #6B6F78; font-size: 8.5pt; }
.foot { color: #8E9099; font-size: 8pt; }
"""


def _table(cols, rows, num_from=1, marks=None) -> str:
    """A table: text in the first `num_from` columns, numbers (right-aligned) after. `marks`: a CSS
    class per row ("strong" for a summary row, "flag" to point a row out), or None."""
    e = html.escape

    def cls(i, extra=""):
        return " ".join(x for x in ("num" if i >= num_from else "", extra) if x)
    head = "".join(f"<th class='{cls(i)}'>{e(str(c))}</th>" for i, c in enumerate(cols))
    body = ""
    for k, r in enumerate(rows):
        mark = marks[k] if marks and k < len(marks) else ""
        cells = []
        for i, v in enumerate(r):
            extra = "dot" if "●" in str(v) else ("flag" if mark == "flag" and i == len(r) - 1 else
                                                  "strong" if mark == "strong" else "")
            cells.append(f"<td class='{cls(i, extra)}'>{e(str(v))}</td>")
        body += "<tr>" + "".join(cells) + "</tr>"
    return f"<table width='100%' cellspacing='0' cellpadding='5'><tr>{head}</tr>{body}</table>"   # Qt ignores CSS padding


def _pairs(pairs, per_row: int = 2) -> str:
    """Label and value, `per_row` pairs side by side (a patient record, the recording's quality)."""
    e = html.escape
    body = ""
    for k in range(0, len(pairs), per_row):
        cells = ""
        for label, value in pairs[k:k + per_row]:
            cells += f"<td class='key' width='{int(20 * 2 / per_row)}%'>{e(str(label))}</td><td width='{int(30 * 2 / per_row)}%'>{e(str(value))}</td>"
        cells += "<td></td><td></td>" * (per_row - len(pairs[k:k + per_row]))
        body += f"<tr>{cells}</tr>"
    return f"<table width='100%' cellspacing='0' cellpadding='4'>{body}</table>"


def write_pdf(project: Project, chart, path: str, appendix: bool = True, pictures: bool = True):
    """The PDF report of a 2D project (see ui/report.py, project_document)."""
    from openkick.ui.report import project_document
    project_document(project, chart, appendix, pictures).save(path)


def print_pdf(doc: QTextDocument, path: str, title: str, prepare=None):
    """An A4 PDF of a report written as HTML. `prepare(doc)` runs once the page size is set
    (to move what should not be split across pages)."""
    writer = QPdfWriter(path)
    writer.setPageSize(QPageSize(QPageSize.A4))
    writer.setPageMargins(QMarginsF(16, 16, 16, 16), QPageLayout.Millimeter)
    writer.setResolution(144)
    writer.setTitle(title)
    writer.setCreator(f"OpenKick {__version__} — {AUTHOR}")
    doc.setPageSize(QSizeF(writer.width(), writer.height()))
    if prepare is not None:
        prepare(doc)
    doc.print_(writer)
