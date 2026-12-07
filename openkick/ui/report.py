"""Reports of an open 3D session and of a comparison of analyses: PDF, plain text or JSON.

Both carry the patient's record, what was found, how far it can be trusted, and what the person
who reviewed it concludes (their name and observations, written just before exporting). The PDF
and the text are the same report (the text without pictures); the JSON has the numbers
unrounded, for a spreadsheet or a script (core/report_data.py)."""

from __future__ import annotations

import html
import json
from datetime import date
from pathlib import Path

import numpy as np
from PySide6.QtCore import QSettings, QUrl
from PySide6.QtGui import QTextDocument
from PySide6.QtWidgets import (QApplication, QDialog, QDialogButtonBox, QFormLayout, QLabel, QLineEdit, QMenu,
                               QPlainTextEdit, QVBoxLayout, QWidget)

from openkick.core import compare as K
from openkick.core import report_data as D
from openkick.core.subject import Subject, describe
from openkick.i18n import tr
from openkick.ui import icons, theme
from openkick.ui.exporters import CSS, _pairs, _table, print_pdf

MORE_CSS = """
.mark { font-size: 1pt; margin: 0; }
.notes { background: #F4F4F1; }
.warn { color: #A4530C; }
.small { color: #6B6F78; font-size: 8.5pt; }
"""
LIMITS = ("The 3D analysis is experimental. Knee, hip and ankle were checked against a motion capture laboratory "
          "in squats, sit-to-stand, drop jumps and walking (4 to 8 degrees of mean error); cycling has not been "
          "checked against one. "
          "Read the numbers as what changes between recordings made the same way, and check in the videos "
          "whatever looks odd.")
STAR = "* What the detector places least reliably (the foot)."
DOT = ("● The difference is larger than what changes from one cycle to the next. The first analysis is the reference. "
       "Between two recordings it does not include the error of placing the camera again, which alone can move "
       "an angle a few degrees.")
# format -> (menu entry, file filter)
FORMATS = {"pdf": ("PDF report…", "PDF (*.pdf)"), "txt": ("Report as text (.txt)…", "{text} (*.txt)"),
           "json": ("Data for research (.json)…", "JSON (*.json)")}
# what a report includes: key -> (menu entry, on unless the user turned it off)
OPTIONS = {"appendix": ("Include every pedal stroke or stride, as an appendix", True),
           "pictures": ("Include pictures of one moment in every video and in 3D (PDF)", True),
           "anonymous": ("Without what identifies the patient (name, date of birth, notes)", False),
           "series": ("JSON: also the values frame by frame", False)}


def option(key: str) -> bool:
    v = QSettings().value(f"report/{key}", OPTIONS[key][1])
    return v in (True, "true", "1", 1)


def report_menu(parent, export, options=tuple(OPTIONS)) -> QMenu:
    """The Report button's menu: each format makes the report at once; below, what it includes
    (remembered)."""
    m = QMenu(parent)
    for fmt, (label, _) in FORMATS.items():
        m.addAction(icons.icon({"pdf": "pdf", "txt": "text", "json": "table"}[fmt], theme.TEXT_2, 16), tr(label),
                    lambda f=fmt: export(f))
    m.addSeparator()
    for key in options:
        a = m.addAction(tr(OPTIONS[key][0]))
        a.setCheckable(True)
        a.setChecked(option(key))
        a.toggled.connect(lambda on, k=key: QSettings().setValue(f"report/{k}", bool(on)))
    return m


def ask_path(parent, fmt: str, default) -> str | None:
    """Where to save a report in this format."""
    from PySide6.QtWidgets import QFileDialog
    label, filt = FORMATS[fmt]
    path, _ = QFileDialog.getSaveFileName(parent, tr(label).rstrip("…"), str(Path(default).with_suffix("." + fmt)),
                                          filt.format(text=tr("Text")))
    if not path:
        return None
    return path if path.lower().endswith("." + fmt) else path + "." + fmt


class NotesDialog(QDialog):
    """The evaluator's name and observations: kept with the analysis, printed in its report."""

    def __init__(self, title: str, evaluator: str = "", notes: str = "", parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(560, 460)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 14)
        head = QLabel(title)
        head.setFont(theme.display(20))
        lay.addWidget(head)
        hint = QLabel(tr("Who evaluated this analysis and what they conclude. It is kept with it and goes into its "
                         "report (the Report button)."))
        hint.setWordWrap(True)
        hint.setStyleSheet(f"color: {theme.MUTED};")
        lay.addWidget(hint)
        form = QFormLayout()
        self.evaluator = QLineEdit(evaluator or str(QSettings().value("report/evaluator", "") or ""))
        self.evaluator.setPlaceholderText(tr("Name, profession, registration number"))
        form.addRow(tr("Evaluator"), self.evaluator)
        lay.addLayout(form)
        lay.addWidget(QLabel(tr("Observations and recommendations")))
        self.notes = QPlainTextEdit(notes)
        self.notes.setPlaceholderText(tr("What you conclude from the analysis: it goes into the report as you write it."))
        lay.addWidget(self.notes, 1)
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.button(QDialogButtonBox.Ok).setText(tr("Save"))
        buttons.button(QDialogButtonBox.Ok).setProperty("primary", True)
        buttons.button(QDialogButtonBox.Cancel).setText(tr("Cancel"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def values(self) -> tuple[str, str]:
        who = self.evaluator.text().strip()
        if who:
            QSettings().setValue("report/evaluator", who)          # the next analysis starts with it
        return who, self.notes.toPlainText().strip()


# ── a report, in sections ──────────────────────────────────────────────

PAGE_WIDTH = 990          # the text width of an A4 page with the reports' margins, in document pixels


class Report:
    """What a report says, in order: written out as HTML (for the PDF) or as plain text."""

    def __init__(self, title: str):
        self.title = title
        self.items: list[tuple] = []
        self.images: dict = {}

    def add(self, kind: str, *args):
        self.items.append((kind, *args))

    def picture(self, name: str, img, width: int):
        self.images[name] = img
        self.add("image", name, width)

    def html(self, doc: QTextDocument, breaks: frozenset = frozenset()) -> str:
        """`breaks`: the headings and figures (by anchor) that start a new page."""
        out, row = [], []
        self._figures, self._breaks, heads = 0, breaks, 0

        def flush():
            if row:
                out.append("<p>" + " ".join(row) + "</p>")       # pictures in their own paragraph
                row.clear()
        e = html.escape
        for kind, *a in self.items:
            if kind == "image":
                doc.addResource(QTextDocument.ImageResource, QUrl(a[0]), self.images[a[0]])
                row.append(f"<img src='{a[0]}' width='{a[1]}'>")
                continue
            flush()
            if kind in ("h2", "h3"):
                heads += 1
                brk = " style='page-break-before: always'" if f"h{heads}" in breaks else ""
                out.append(f"<{kind}{brk}><a name='h{heads}'></a>{e(a[0])}</{kind}>")
            elif kind == "h1":
                out.append(f"<h1>{e(a[0])}</h1>")
            elif kind == "meta":
                out.append(f"<p class='meta'>{e(a[0])}</p>")
            elif kind == "p":
                out.append(f"<p class='{a[1]}'>{e(a[0])}</p>")
            elif kind == "table":
                out.append(_table(a[0], a[1], a[2], a[3] if len(a) > 3 else None))
            elif kind == "kv":
                out.append(_pairs(a[0], a[1] if len(a) > 1 else 2))
            elif kind == "figure":
                out.append(self._figure(doc, *a))
            elif kind == "notes":
                out.append("<table width='100%' cellpadding='8' cellspacing='0'><tr><td class='notes'>"
                           + "<br>".join(e(line) for line in a[0].splitlines()) + "</td></tr></table>")
            elif kind == "foot":
                out.append(f"<p class='foot'>{e(a[0])}</p>")
        flush()
        return "<body>" + "".join(out) + "</body>"

    def _figure(self, doc: QTextDocument, title: str, pictures: list, caption: str, per_row: int = 2) -> str:
        """A heading, its pictures (as many to a row as fit, up to per_row) and a caption, between
        two markers: when the document is laid out, a figure that would cross a page goes to the
        next one whole (_keep_together)."""
        e = html.escape
        rows, line, used = [], [], 0
        for name, width in pictures:
            if line and (len(line) >= per_row or used + width > PAGE_WIDTH):
                rows.append(line)
                line, used = [], 0
            line.append((name, width))
            used += width + 8
        if line:
            rows.append(line)
        lines = []
        for line in rows:
            cells = ""
            for name, width in line:
                doc.addResource(QTextDocument.ImageResource, QUrl(name), self.images[name])
                cells += f"<td align='center'><img src='{name}' width='{width}'></td>"
            lines.append(f"<tr>{cells}</tr>")
        n = self._figures = getattr(self, "_figures", 0) + 1
        grid = f"<table cellspacing='0' cellpadding='3' align='center'>{''.join(lines)}</table>"
        head = f"<h2>{e(title)}</h2>" if title else ""
        foot = f"<p class='caption'>{e(caption)}</p>" if caption else ""
        brk = " style='page-break-before: always'" if f"fig{n}" in self._breaks else ""
        return (f"<p class='mark'{brk}><a name='fig{n}'></a>&#8203;</p>{head}{grid}{foot}"
                f"<p class='mark'><a name='fig{n}end'></a>&#8203;</p>")

    def figure(self, title: str, pictures: list, caption: str = "", per_row: int = 2, max_height: int = 330):
        """pictures: [(name, QImage, largest width)]; each is shrunk to `max_height` (a tall phone
        video would otherwise fill the page)."""
        sized = []
        for name, img, width in pictures:
            self.images[name] = img
            aspect = img.width() / max(1, img.height())
            sized.append((name, int(min(width, max_height * aspect))))
        self.add("figure", title, sized, caption, per_row)

    def text(self) -> str:
        out = []
        for kind, *a in self.items:
            if kind == "h1":
                out += [a[0], "=" * len(a[0]), ""]
            elif kind == "h2":
                out += ["", a[0], "-" * len(a[0])]
            elif kind == "h3":
                out += ["", a[0]]
            elif kind in ("meta", "p", "notes", "foot"):
                out += [a[0], ""]
            elif kind == "table":
                out += [text_table(a[0], a[1]), ""]
            elif kind == "kv":
                out += [text_table(["", ""], [list(x) for x in a[0]]).split("\n", 2)[-1], ""]
            elif kind == "figure" and a[0]:
                out += ["", a[0], "-" * len(a[0]), a[2], ""] if a[2] else ["", a[0], "-" * len(a[0])]
        return "\n".join(out).rstrip() + "\n"

    def save(self, path: str):
        if path.lower().endswith(".txt"):
            Path(path).write_text(self.text(), encoding="utf-8")
            return
        breaks: set = set()

        def lay_out(doc):                # find where to break, write the report again with the breaks
            for _ in range(60):
                doc.setHtml(self.html(doc, frozenset(breaks)))
                more = _break_before(doc, breaks)
                if more is None:
                    return
                breaks.add(more)
        doc = QTextDocument()
        doc.setDefaultStyleSheet(CSS + MORE_CSS)
        doc.setHtml(self.html(doc))
        print_pdf(doc, path, self.title, prepare=lay_out)


def _break_before(doc: QTextDocument, done: set) -> str | None:
    """On a document laid out on its pages: the first figure that would cross a page, or heading
    too near the foot of one, that should start a new page (its anchor), or None."""
    page = doc.pageSize().height()
    layout = doc.documentLayout()
    layout.documentSize()
    found = []                                   # (anchor, block) in order
    b = doc.begin()
    while b.isValid():
        it = b.begin()
        while not it.atEnd():
            names = it.fragment().charFormat().anchorNames()
            if names:
                found.append((names[0], b))
                break
            it += 1
        b = b.next()
    marks = dict(found)
    for name, block in found:
        if name in done:
            continue
        r = layout.blockBoundingRect(block)
        if name.startswith("fig") and not name.endswith("end"):
            end = marks.get(name + "end")
            if end is None:
                continue
            y1 = layout.blockBoundingRect(end).bottom()
            if int(r.top() // page) != int(y1 // page) and y1 - r.top() < 0.95 * page:
                return name
        elif name.startswith("h") and r.top() > 0.2 * page:
            if page - (r.bottom() % page) < 0.09 * page:
                return name
    return None


def text_table(columns: list, rows: list) -> str:
    """Columns lined up with spaces, for a plain text file."""
    cells = [[str(c) for c in columns]] + [[str(c) for c in r] for r in rows]
    width = [max(len(r[i]) if i < len(r) else 0 for r in cells) for i in range(len(columns))]
    lines = ["  ".join(c.ljust(width[i]) for i, c in enumerate(r)).rstrip() for r in cells]
    lines.insert(1, "  ".join("-" * w for w in width))
    return "\n".join(lines)


def _who(subject, anonymous: bool):
    if subject is None or not anonymous:
        return subject
    s = Subject.from_dict(subject.to_dict())
    s.name, s.notes = "", ""             # the age stays (reports show the age, not the date of birth)
    return s


def _observations(r: Report, evaluator: str, notes: str):
    if not evaluator and not notes:
        return
    r.add("h2", tr("Observations and recommendations"))
    if notes:
        r.add("notes", notes)
    if evaluator:
        r.add("p", f"{tr('Evaluator')}: {evaluator}", "")


def _foot(r: Report):
    from openkick import AUTHOR, __version__
    r.add("foot", f"{tr('Generated with OpenKick {v} · openkick project', v=__version__)} · "
                  f"{tr('Developed by {name}', name=AUTHOR)} · {date.today().isoformat()}")


def _charts(r: Report, prefix: str, lines: list, title: str = "", caption: str = "", width: int = 480):
    """Knee, hip and ankle over the cycle, two to a row and kept with their heading:
    `lines` [(label, colour, {"knee": curve...})]."""
    from openkick.ui.compare import CURVES, CycleChart
    pics = []
    for key, label in CURVES:
        items = [(name, color, curves.get(key)) for name, color, curves in lines if curves and curves.get(key)]
        if not items:
            continue
        chart = CycleChart(tr(label))
        chart.colors = CycleChart.PAPER
        chart.set_items(items)
        pics.append((f"{prefix}_{key}.png", chart.image(560, 260), width))
    if pics:
        r.figure(title, pics, caption)


# ── a 3D session ───────────────────────────────────────────────────────

def _representative_row(ctl) -> int:
    """A moment worth showing: the bottom of a typical pedal stroke, the start of a stride, else
    the middle of the clip."""
    s = ctl.session
    kind = ctl.activity_kind()
    if kind == "cycling":
        c = ctl.cycling()
        if c is not None and c.strokes:
            st = c.strokes[len(c.strokes) // 2]
            knee = c.series.get(c.side, {}).get("knee")
            a, b = int(st.get("first", st.get("a", 0))), int(st.get("last", st.get("b", 0)))
            if knee is not None and b > a and np.isfinite(knee[a:b + 1]).any():
                return a + int(np.nanargmax(knee[a:b + 1]))
            return a
    if kind == "gait":
        g = ctl.gait()
        if g is not None and g.phases:
            return int(g.phases[len(g.phases) // 2].start)
    if kind == "kick" and hasattr(ctl, "kick"):
        k = ctl.kick()
        if k is not None and "BI" in getattr(k, "events", {}):
            return int(k.events["BI"])
    return s.frame_count // 2


def _activity(ctl):
    """(kind, the activity's analysis, its Result, its compare.Analysis) of the open session."""
    s = ctl.session
    kind = ctl.activity_kind()
    name = s.path.stem if s.path else tr("3D session")
    obj = ctl.cycling() if kind == "cycling" else ctl.gait() if kind == "gait" else None
    res = obj.result if obj is not None else ctl.template_result() if kind == "template" else None
    if kind == "kick":                 # the template's 3D angles, then what the kick analysis adds
        from openkick.core import templates
        from openkick.multiview.template3d import report as angles_report
        from openkick.plugins import Result
        obj = ctl.kick() if hasattr(ctl, "kick") else None
        tpl = templates.find(s.template)
        base = angles_report(s.X, s.t, tpl) if tpl else None
        extra = obj.result if obj is not None and obj.result is not None else None
        res = Result(title=(extra or base).title if (extra or base) else "",
                     summary=(base.summary if base else "") + ("\n" + extra.summary if extra and extra.summary else ""),
                     tables=(base.tables if base else []) + (extra.tables if extra else []))
    item = K.from_session(s, str(s.path or ""), name, kind) if kind in ("cycling", "gait") else None
    return kind, obj, res, item


def _template_angles(s):
    from openkick.core import templates
    from openkick.multiview.template3d import angles
    t = templates.find(s.template) if s.template else None
    return angles(s.X, s.t, t) if t else []


def session_report(window, path: str, evaluator: str = "", notes: str = "", appendix: bool = True,
                   pictures: bool = True, anonymous: bool = False, series: bool = False):
    """The report of the 3D session open in `window` (a MultiviewWindow), as the ending of `path`
    says: .pdf, .txt or .json. `series`: in the JSON, the per-frame values too."""
    ctl = window.ctl
    s = ctl.session
    kind, obj, res, item = _activity(ctl)
    if path.lower().endswith(".json"):
        found = _template_angles(s) if kind in ("template", "kick") else None
        frames = None
        if series:
            frames = {"t_s": s.t - s.t[0]}
            if kind == "cycling" and obj is not None:
                frames.update({side: obj.series[side] for side in ("left", "right") if obj.series.get(side)})
            elif kind in ("template", "kick"):
                frames.update(dict(found))
        data = D.session(s, kind, obj, res, item, evaluator, notes, anonymous, frames, found)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    session_document(window, kind, res, item, evaluator, notes, appendix,
                     pictures and path.lower().endswith(".pdf"), anonymous).save(path)


def session_document(window, kind, res, item, evaluator, notes, appendix, pictures, anonymous) -> Report:
    from openkick.ui.multiview import FEET, LEVELS, SMOOTHING, num
    ctl = window.ctl
    s = ctl.session
    name = s.path.stem if s.path else tr("3D session")
    r = Report(f"{tr('3D analysis')} · {name}")
    what = {"cycling": tr("Cycling"), "gait": tr("Gait"), "template": tr("Template angles"),
            "kick": tr("Kick")}.get(kind, tr("3D reconstruction"))
    smooth = next((t for hz, t in SMOOTHING if abs(hz - (s.smooth_hz or 0.0)) < 1e-6), SMOOTHING[0][1])
    settings = [f"{tr('3D smoothing')}: {tr(smooth)}",
                f"{tr('Feet')}: {tr(dict(FEET).get(s.feet or '', FEET[0][1]))}"]
    r.add("h1", f"{tr('3D analysis')}: {name}")
    r.add("meta", f"{what} · {tr('{n} videos', n=len(s.views))} · {date.today().isoformat()}")
    who = _who(s.subject, anonymous)
    if who and not who.empty:
        r.add("h2", tr("Patient"))
        r.add("kv", [tuple(x) for x in describe(who, tr)], 2)
    _observations(r, evaluator, notes)

    def _clean_fname(fn: str) -> str:
        name = Path(fn).name
        if len(name) > 34:
            stem, ext = Path(name).stem, Path(name).suffix
            return stem[:26] + "…" + ext
        return name

    rows = [[tr("Video {n}", n=i + 1), _clean_fname(v.meta.path), f"{v.meta.width}×{v.meta.height}", f"{v.meta.fps:.2f}",
             f"{s.offsets[i]:+.3f} s" if s.offsets else "—", tr("handheld, compensated") if v.handheld else tr("still")]
            for i, v in enumerate(s.views)]
    r.add("h2", tr("Recording"))
    r.add("table", [tr("Video"), tr("File"), tr("Size"), tr("fps"), tr("Offset"), tr("Camera")], rows, 2)
    r.add("p", f"{tr('Settings')}: {' · '.join(settings)}", "small")
    q = s.quality()
    doubtful = [side for side, ok in (item.reliable.items() if item else []) if not ok]
    pending = sum(1 for e in s.stretches() if not e["reviewed"])
    r.add("h2", tr("How far it can be trusted"))
    r.add("kv", [(tr("Overall"), tr(LEVELS[q["level"]][0])), (tr("The videos disagree"), f"{num(q['mismatch_cm'])} cm"),
                 (tr("The leg bones change length"), f"{num(q['legs_variation'], 0)} %"),
                 (tr("Points reconstructed"), f"{num(100 * q['reconstructed'], 0)} %"),
                 (tr("Points corrected by hand"), str(q["manual"])), (tr("Doubtful stretches left to check"), str(pending))], 2)
    if doubtful:
        legs = " / ".join(tr("left") if d == "left" else tr("right") for d in doubtful)
        r.add("p", tr("The 3D of the {side} leg is doubtful: its thigh or shank changes length by more than 10 %. "
                      "Read its numbers with care.", side=legs), "warn")

    later = []
    r.add("h2", tr("What was found"))
    if res is not None:
        if res.summary:
            r.add("p", res.summary, "")
        main = []
        for tb in res.tables:
            (later if tb.title in (tr("Stroke by stroke"), tr("Stride by stride")) else main).append(tb)
        for tb in main:
            r.add("h3", tb.title)
            r.add("table", tb.columns, tb.rows, 1)
        if pictures and kind == "cycling" and item is not None and item.curves:
            _charts(r, "cycle", [(tr("Right leg"), theme.RIGHT_PRINT, item.curves.get("right")),
                                 (tr("Left leg"), theme.LEFT_PRINT, item.curves.get("left"))],
                    tr("The mean pedal stroke"),
                    tr("From 0 to 100 % of the stroke; the band is how much it varies from one stroke to the next."))
        if any("*" in str(row[0]) for tb in main for row in tb.rows):
            r.add("p", tr(STAR), "small")
    else:
        r.add("p", tr("No activity analysed in this session: only its reconstruction."), "")

    if pictures:
        row = _representative_row(ctl)
        keep = ctl.row
        ctl.set_row(row)
        QApplication.processEvents()
        pics = []
        for i, cv in enumerate(window.canvases):
            buttons = [b for b in cv.findChildren(QWidget) if b.isVisible()]   # its own buttons stay out
            for b in buttons:
                b.hide()
            pics.append((f"view{i}.png", cv.grab().toImage(), 480))
            for b in buttons:
                b.show()
        pics.append(("view3d.png", window.view3d.grab().toImage(), 480))
        ctl.set_row(keep)
        r.figure(tr("One moment, in every video and in 3D"), pics,
                 tr("At {t} s. Coloured skeleton: what the detector saw; white lines: the 3D seen from that camera.",
                    t=num(s.t[row] - s.t[0], 2)), per_row=min(4, len(pics)), max_height=300)
    if appendix:
        for tb in later:
            r.add("h2", tr("Appendix") + " · " + tb.title)
            r.add("table", tb.columns, tb.rows, 1)
    r.add("h2", tr("Limits"))
    r.add("p", tr(LIMITS), "small")
    _foot(r)
    return r


# ── a comparison ───────────────────────────────────────────────────────

def comparison_report(window, path: str, evaluator: str = "", notes: str = "", anonymous: bool = False):
    """The report of what the comparison window (CompareWindow) shows: .pdf, .txt or .json."""
    items = window.items
    per_height = bool(window.people.currentData())
    if path.lower().endswith(".json"):
        data = D.comparison(items, window.legs(), per_height, evaluator, notes, anonymous)
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return
    from openkick.ui.compare import COLORS
    labels = [i.label for i in items]
    r = Report(f"{tr('Comparison')} · {' · '.join(labels)}")
    r.add("h1", f"{tr('Comparison')}: {' · '.join(labels)}")
    r.add("meta", f"{tr('Different people') if per_height else tr('The same person')} · {date.today().isoformat()}")
    people = [_who(i.subject, anonymous) for i in items]
    rows = [[i.label, i.kind, tr({"cycling": "Cycling", "gait": "Gait"}.get(i.activity, i.activity or "—")),
             Path(i.path).name, (p.name if p and p.name else "—")] for i, p in zip(items, people)]
    r.add("h2", tr("Analyses"))
    r.add("table", [tr("Name"), tr("Kind"), tr("Activity"), tr("File"), tr("Patient")], rows, 9)
    who = K.subjects_table([K.Analysis(i.path, i.label, i.kind, i.activity, p) for i, p in zip(items, people)])
    if who is not None:
        r.add("h2", who.title)
        r.add("table", who.columns, who.rows, 1)
    _observations(r, evaluator, notes)
    lines = K.summary(items)
    if len({i.activity for i in items}) > 1:
        lines.insert(0, tr("These analyses are of different activities: only what they share can be compared."))
    if lines:
        r.add("h2", tr("What was found"))
        for x in lines:
            r.add("p", x, "")
    pictures = path.lower().endswith(".pdf")
    for side in window.legs():
        t = K.table(items, side, per_height)
        r.add("h3", t.title)
        r.add("table", t.columns, t.rows, 1)
        if pictures and items and items[0].activity == "cycling":
            _charts(r, f"cmp_{side}", [(i.label, COLORS[k % len(COLORS)], (i.curves.get(side) or {}))
                                       for k, i in enumerate(items)])
    r.add("p", tr(DOT), "small")
    r.add("p", tr(STAR), "small")
    if any(i.kind == "3D" for i in items):
        r.add("h2", tr("Limits"))
        r.add("p", tr(LIMITS), "small")
    _foot(r)
    r.save(path)


# ── a 2D project ───────────────────────────────────────────────────────

LIMITS_2D = ("Measured on one video. Against a motion capture laboratory, the 2D angles of the leg nearer the "
             "camera come out with 7 to 10 degrees of mean error at the knee and 6 to 8 at the hip; the ankle "
             "(12 to 20) is not reliable with one camera and the elbow is not valid. They depend on the camera "
             "being square to the plane of the movement. OpenKick measures; it is not a medical device.")


def _fmt(value, spread=None, sign=False) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    text = f"{value:+.0f}°" if sign else f"{value:.0f}°"
    if spread is not None and np.isfinite(spread):
        text += f" ± {spread:.0f}"
    return text


def _frame_picture(p, frame: int, width: int = 900):
    """One frame of the video with the skeleton and the measurements drawn on it."""
    from PySide6.QtGui import QImage, QPainter

    from openkick.core.video import VideoReader
    from openkick.ui import overlay
    try:
        with VideoReader(p.video) as reader:
            rgb = np.ascontiguousarray(reader.frame(frame))
    except Exception:  # noqa: BLE001 - a missing video only leaves the picture out
        return None
    img = QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1], QImage.Format_RGB888).copy()
    layers = {"skeleton": True, "angles": True, "trajectories": True, "distances": True, "markers": False, "notes": False}
    painter = QPainter(img)
    overlay.paint(painter, p, frame, overlay.View(1.0, 0.0, 0.0),
                  overlay.Options(layers=layers, k=max(1.0, p.video.width / 1100), show_markers=False))
    painter.end()
    return img.scaledToWidth(min(width * 2, img.width()))


def _moment(p) -> int:
    """A frame worth showing: in the middle phase, where its first angle bends most; else mid-clip."""
    from openkick.ui import results as R
    phases = R.usable_phases(p)
    angles = [m for m in p.measurements if m.kind == "angle" and m.visible]
    if phases and angles:
        ph = phases[len(phases) // 2]
        from openkick.core import analysis as A
        v = A.series(p, angles[0]).value[ph.start:ph.end + 1]
        if np.isfinite(v).any():
            return ph.start + int(np.nanargmax(v))
    return p.frame_count // 2


def project_document(p, chart, appendix: bool = True, pictures: bool = True, angles3d=None) -> Report:
    """The report of a 2D project, in the order of its Results page: summary, average phase, the
    whole video, the phases, the template's analysis; the long tables as an appendix.
    `angles3d` [(name, per-frame value)]: a video taken from a 3D session; its real 3D angles go
    next to the 2D ones seen from this camera."""
    from openkick.core import analysis as A
    from openkick.core import templates
    from openkick.core.cycling import typical
    from openkick.plugins import PluginContext
    from openkick.ui import results as R
    tpl = templates.find(p.template)
    r = Report(p.title)
    r.add("h1", p.title)
    v = p.video
    meta = [Path(v.path).name, f"{v.duration:.2f} s", f"{v.fps:.0f} fps"]
    if tpl:
        meta.append(tr("template “{name}”", name=tpl.label))
    meta.append(tr("calibrated 1 m = {px} px", px=round(p.calibration.px_per_m)) if p.calibration
                else tr("not calibrated (speeds in px/s)"))
    meta.append(date.today().isoformat())
    r.add("meta", " · ".join(meta))
    if not p.subject.empty:
        r.add("h2", tr("Patient"))
        r.add("kv", [tuple(x) for x in describe(p.subject, tr)], 2)

    phases = R.usable_phases(p)
    paper = {"left": theme.LEFT_PRINT, "right": theme.RIGHT_PRINT}

    # 1. summary, joint by joint
    found = R.joint_summary(p, paper)
    if found:
        r.add("h2", tr("Summary"))
        rows, marks = [], []
        for title, sides in found:
            for k, row in enumerate(sides):
                diff = row.get("bold") is False
                label = row["label"] + (f" ({row['note']})" if row.get("note") else "")
                rows.append([title if k == 0 else "", label,
                             _fmt(row["min"][0], row["min"][1], diff), _fmt(row["max"][0], row["max"][1], diff),
                             _fmt(row["rom"][0], row["rom"][1], diff)])
                marks.append("")
        r.add("table", [tr("Joint"), tr("Side"), tr("Min."), tr("Max."), tr("Range of motion")], rows, 2, marks)
        r.add("p", tr("Typical phase ± how much it changes from one phase to the next ({n} phases).", n=len(phases))
              if len(phases) >= 2 else tr("Over the whole clip. Mark phases to see the typical one and how much it varies."),
              "small")

    # 1b. a video of a 3D session: the real angles against those seen from this camera
    if angles3d:
        rows = []
        by_name = {m.name: m for m in p.measurements if m.kind == "angle"}
        with np.errstate(invalid="ignore"):
            for name, real in angles3d:
                m = by_name.get(name)
                seen = A.series(p, m).value if m is not None else np.full(len(real), np.nan)
                ok3, ok2, both = np.isfinite(real), np.isfinite(seen), np.isfinite(real) & np.isfinite(seen)
                if not ok3.any():
                    continue
                diff = float(np.mean(np.abs(seen[both] - real[both]))) if both.any() else np.nan
                rows.append([name, _fmt(np.nanmin(real)), _fmt(np.nanmax(real)), _fmt(np.ptp(real[ok3])),
                             _fmt(np.nanmin(seen)) if ok2.any() else "—", _fmt(np.nanmax(seen)) if ok2.any() else "—",
                             _fmt(np.ptp(seen[ok2])) if ok2.any() else "—", _fmt(diff)])
        if rows:
            r.add("h2", tr("Real 3D angles and the 2D seen from this camera"))
            r.add("table", [tr("Angle"), tr("3D min."), tr("3D max."), tr("3D range"), tr("2D min."), tr("2D max."),
                            tr("2D range"), tr("Mean difference")], rows, 1)
            r.add("p", tr("This video is one of the views of a 3D session: its skeleton is the 3D reconstruction seen "
                          "from this camera. The 3D angles are the real ones, the same in every view; the 2D ones are "
                          "what this camera sees, and their difference is how much its viewpoint distorts them. "
                          "The rest of the report measures the 2D ones."), "small")

    # 2. the average phase
    curves = R.cycle_curves(p, paper)
    if curves:
        pics = [(f"cycle_{k}.png", R.CycleChart(title, cv).image(560, 260), 480) for k, (title, cv) in enumerate(curves)]
        r.figure(tr("Average phase"), pics,
                 tr("Each phase stretched from 0 to 100 %. Line: mean of the phases; band: ± 1 standard deviation."))

    # 3. the whole video, and one moment of it
    if chart is not None:
        old = chart.mode
        shown = []
        for mode in ("angle", "speed"):
            chart.mode = mode
            if chart.series():
                shown.append((f"chart_{mode}.png", chart.render_image(1000, 300, light=True), 980))
        chart.mode = old
        if shown:
            r.figure(tr("Over the whole video"), shown, "", 1, max_height=400)
    if pictures and p.pose.has_data:
        f = _moment(p)
        img = _frame_picture(p, f)
        if img is not None:
            r.figure(tr("One moment of the video"), [("frame.png", img, 640)],
                     tr("Frame {n} · {t} s.", n=f + 1, t=f"{A.times(p)[f]:.2f}"), 1)

    # 4. phase by phase: the typical one and those far from it
    ms = [m for m in p.measurements if m.kind in ("angle", "trajectory") and m.visible]
    t = A.times(p)

    def cells(m, a, b):
        s = A.stats(p, m, a, b)
        return (f"{A.format_value(s.minimum, '°')} – {A.format_value(s.maximum, '°')}" if m.kind == "angle"
                else A.format_value(s.maximum, A.series(p, m).unit))
    cols = [tr("Phase"), tr("Interval"), tr("Duration")] + \
        [f"{m.name} " + (tr("min–max") if m.kind == "angle" else tr("peak speed")) for m in ms]
    every = [[ph.name, f"{t[ph.start]:.2f} – {t[ph.end]:.2f} s", f"{t[ph.end] - t[ph.start]:.2f} s"]
             + [cells(m, ph.start, ph.end) for m in ms] for ph in phases]
    if ms and len(phases) >= 2:
        flags = R.flagged(p, phases)
        typ = [tr("Typical"), "", f"{typical(t[ph.end] - t[ph.start] for ph in phases)[0]:.2f} s"]
        for m in ms:
            if m.kind == "angle":
                lo, hi = R.per_phase(p, m, phases)
                typ.append(f"{A.format_value(typical(lo)[0], '°')} – {A.format_value(typical(hi)[0], '°')}")
            else:
                typ.append(A.format_value(typical(A.stats(p, m, ph.start, ph.end).maximum for ph in phases)[0],
                                          A.series(p, m).unit))
        rows = [typ + [""]] + [every[i] + [tr("Review")] for i in sorted(flags)]
        r.add("h2", tr("By phase"))
        r.add("table", cols + [""], rows, 1, ["strong"] + ["flag"] * len(flags))
        r.add("p", (tr("Phases far from the typical one, worth checking in the video: {list}.",
                       list=", ".join(f"{phases[i].name} ({flags[i][0]})" for i in sorted(flags)))
                    if flags else tr("No phase is far from the typical one.")) + " "
              + (tr("Every phase is in the appendix.") if appendix else ""), "small")
    elif ms:
        r.add("h2", tr("By phase"))
        rows = every + [[tr("Whole clip"), f"{t[0]:.2f} – {t[-1]:.2f} s", f"{t[-1] - t[0]:.2f} s"]
                        + [cells(m, 0, p.frame_count - 1) for m in ms]]
        r.add("table", cols, rows, 1)

    # 5. the template's analysis
    later = []
    if p.template in ("cycling", "gait", "kick"):
        import importlib
        try:
            plugin = importlib.import_module(f"openkick.plugins.builtin.{p.template}").PLUGINS[0]
            res = plugin.run(PluginContext(p))
        except Exception:  # noqa: BLE001 - a failing analysis leaves its part out, not the report
            res = None
        if res is not None:
            r.add("h2", res.title or plugin.label)
            lines = (res.summary or "").split("\n")
            if lines and lines[0]:
                r.add("p", lines[0], "")
            warn = [ln for ln in lines[1:] if ln.startswith("•") or ln.endswith(":")]
            if warn:
                r.add("p", " ".join(warn), "warn")
            for tb in res.tables:
                if not tb.rows:
                    continue
                if tb.detail:
                    later.append(tb)
                    continue
                r.add("h3", tb.title)
                r.add("table", tb.columns, tb.rows, 1)
            notes = [ln for ln in lines[1:] if ln and ln not in warn]
            if notes:
                r.add("p", " ".join(notes), "small")

    # 6. appendix
    if appendix:
        if len(phases) >= 2 and ms:
            r.add("h2", tr("Appendix") + " · " + tr("Every phase"))
            r.add("table", cols, every, 1)
        for tb in later:
            r.add("h2", tr("Appendix") + " · " + tb.title)
            r.add("table", tb.columns, tb.rows, 1)
    r.add("h2", tr("Limits"))
    r.add("p", tr(LIMITS_2D), "small")
    _foot(r)
    return r
