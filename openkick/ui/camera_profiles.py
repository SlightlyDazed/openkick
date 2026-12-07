"""Advanced per-video lens settings for the 3D setup screen."""

from pathlib import Path

from PySide6.QtWidgets import (QDialog, QDialogButtonBox, QFileDialog, QFormLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton,
                               QTabWidget, QVBoxLayout, QWidget)

from openkick.core.video import probe
from openkick.i18n import tr
from openkick.multiview.camera_calibration import LensProfile


class CameraProfileDialog(QDialog):
    def __init__(self, videos, parent=None):
        super().__init__(parent)
        self.setWindowTitle(tr("Camera profiles"))
        self.fields = []
        self.profiles = []
        layout = QVBoxLayout(self)
        intro = QLabel(tr("Use a profile made with the same lens, zoom and video mode. Enter values in pixels for the upright video."))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        tabs = QTabWidget()
        layout.addWidget(tabs)
        labels = ("Profile name", "Image width", "Image height", "Horizontal focal length",
                  "Vertical focal length", "Optical center X", "Optical center Y", "OpenCV distortion (optional)")
        for index, path in enumerate(videos):
            meta = probe(path)
            page = QWidget()
            form = QFormLayout(page)
            form.addRow(QLabel(Path(path).name))
            load = QPushButton(tr("Load profile JSON…"))
            form.addRow(load)
            fields = [QLineEdit(value) for value in ("", str(meta.width), str(meta.height), "", "",
                                                     str(meta.width/2), str(meta.height/2), "")]
            self.fields.append((meta, fields))
            for label, field in zip(labels, fields):
                form.addRow(tr(label), field)
            load.clicked.connect(lambda _checked=False, i=index: self.load(i))
            tabs.addTab(page, tr("Video {n}", n=index + 1))
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def load(self, index):
        path, _ = QFileDialog.getOpenFileName(self, tr("Load profile JSON…"), "", "JSON (*.json)")
        if not path:
            return
        meta, fields = self.fields[index]
        try:
            profile = LensProfile.read(path)
            profile.camera(meta)
        except (OSError, ValueError) as error:
            QMessageBox.warning(self, self.windowTitle(), tr(str(error)))
            return
        values = (profile.name or Path(path).stem, profile.width, profile.height,
                  profile.focal_x, profile.focal_y, profile.center_x, profile.center_y,
                  " ".join(map(str, profile.distortion)))
        for field, value in zip(fields, values):
            field.setText(str(value))

    def accept(self):
        profiles = []
        for index, (meta, fields) in enumerate(self.fields):
            name, width, height, fx, fy, cx, cy, dist = [field.text().strip() for field in fields]
            try:
                profile = LensProfile(int(width), int(height), float(fx), float(fy), float(cx), float(cy),
                                      tuple(map(float, dist.split())), name)
                profile.camera(meta)
            except ValueError:
                QMessageBox.warning(self, self.windowTitle(),
                                    tr("Check the numbers and image size for video {n}. Use spaces between distortion coefficients.",
                                       n=index + 1))
                return
            profiles.append(profile)
        self.profiles = profiles
        super().accept()
