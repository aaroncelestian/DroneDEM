#!/usr/bin/env python3
"""Choose the overlays drawn on fly-through movies."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QGridLayout, QHBoxLayout,
                               QLabel, QLineEdit, QPushButton, QVBoxLayout)

from flythrough import OVERLAY_TEXT, OVERLAYS, Overlay, overlay_settings, render_scene
from gui_support import BUTTON_SPACING, make_primary, match_fields

TIPS = {
    "details": "Whether the movie shows the ortho or the DEM, the ground size of one pixel "
               "in that map, and how much heights are stretched.",
    "compass": "An arrow that points north.",
    "position": "Where the camera is and its altitude above sea level, updated as it flies.",
    "project": "The name of the project. You can edit the text.",
    "drone": "Read from the survey images. You can edit the text.",
    "date": "Read from the survey images. You can edit the text.",
}


PREVIEW = (720, 405)


def _cover(image, width, height):
    """Scale and centre-crop a QImage into an RGB array, or None without one."""
    if image is None or image.isNull():
        return None
    image = image.scaled(width, height, Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
    image = image.copy((image.width() - width) // 2, (image.height() - height) // 2,
                       width, height).convertToFormat(QImage.Format_RGB888)
    rows = np.frombuffer(image.constBits(), np.uint8).reshape(height, image.bytesPerLine())
    return rows[:, :width * 3].reshape(height, width, 3).copy()


class OverlayDialog(QDialog):
    """Checkboxes for each overlay, with a preview of one movie frame."""

    def __init__(self, scene, camera, settings, facts, parent=None, backdrop=None):
        super().__init__(parent)
        self.setWindowTitle("Movie overlays")
        self.scene, self.camera, self.facts = scene, camera, facts
        self.size_px = (1280, 720)
        self.frame = _cover(backdrop, *self.size_px)
        if self.frame is None:
            eye, aim, fov, bank = camera
            self.frame = render_scene(scene, eye, aim, self.size_px, fov=fov, bank=bank)
        settings = overlay_settings(settings)

        layout = QVBoxLayout(self)
        self.preview = QLabel()
        self.preview.setFixedSize(*PREVIEW)
        layout.addWidget(self.preview, 0, Qt.AlignHCenter)

        grid = QGridLayout()
        grid.setVerticalSpacing(6)
        grid.setHorizontalSpacing(12)
        grid.setContentsMargins(0, 6, 0, 6)
        grid.setColumnStretch(1, 1)
        self.checks, self.edits = {}, {}
        for row, (key, label) in enumerate(OVERLAYS):
            check = QCheckBox(label)
            check.setToolTip(TIPS[key])
            check.setChecked(key in settings["show"])
            check.toggled.connect(self.refresh)
            self.checks[key] = check
            if key in OVERLAY_TEXT:
                edit = QLineEdit(settings["text"].get(key) or facts.get(key, ""))
                edit.setPlaceholderText(facts.get(key) or "Not found in the survey images. Type it here.")
                edit.textChanged.connect(self.refresh)
                match_fields(edit)
                self.edits[key] = edit
                grid.addWidget(check, row, 0)
                grid.addWidget(edit, row, 1)
            else:
                grid.addWidget(check, row, 0, 1, 2)
        layout.addLayout(grid)

        bottom = QHBoxLayout()
        bottom.setSpacing(BUTTON_SPACING)
        for text, on in (("All", True), ("None", False)):
            button = QPushButton(text)
            button.setAutoDefault(False)
            button.clicked.connect(lambda _=False, on=on: self.set_all(on))
            bottom.addWidget(button)
        bottom.addStretch()
        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        make_primary(buttons.button(QDialogButtonBox.Ok))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        bottom.addWidget(buttons)
        layout.addLayout(bottom)
        self.refresh()

    def set_all(self, on):
        for check in self.checks.values():
            check.blockSignals(True)
            check.setChecked(on)
            check.blockSignals(False)
        self.refresh()

    def settings(self):
        """The choices, keeping only text the user changed."""
        text = {}
        for key, edit in self.edits.items():
            value = edit.text().strip()
            if value and value != self.facts.get(key, ""):
                text[key] = value
        return {"show": [key for key, check in self.checks.items() if check.isChecked()],
                "text": text}

    def refresh(self, *_):
        for key, edit in self.edits.items():
            edit.setEnabled(self.checks[key].isChecked())
        eye, aim, _fov, bank = self.camera
        width, height = self.size_px
        overlay = Overlay(width, height, self.settings(), self.scene,
                          self.scene["preview_job"], self.facts)
        frame = np.ascontiguousarray(overlay.draw(self.frame.copy(), eye, aim, bank))
        image = QImage(frame.data, width, height, 3 * width, QImage.Format_RGB888)
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap.fromImage(image).scaled(
            round(PREVIEW[0] * ratio), round(PREVIEW[1] * ratio), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pixmap.setDevicePixelRatio(ratio)
        self.preview.setPixmap(pixmap)
