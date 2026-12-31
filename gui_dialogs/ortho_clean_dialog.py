#!/usr/bin/env python3
"""Choose how to clean up an orthomosaic."""

from __future__ import annotations

from PySide6.QtWidgets import (QCheckBox, QDialog, QDialogButtonBox, QFormLayout, QLabel,
                               QSpinBox, QVBoxLayout)

from gui_support import make_primary


class OrthoCleanDialog(QDialog):
    """Options for evening out photo seams and filling gaps."""

    def __init__(self, parent=None, has_photos=True):
        super().__init__(parent)
        self.setWindowTitle("Clean up ortho")
        self.setMinimumWidth(460)
        layout = QVBoxLayout(self)
        intro = QLabel(
            "Make a cleaned copy of the ortho that looks like one continuous image. "
            "The original ortho is kept.")
        intro.setWordWrap(True)
        layout.addWidget(intro)

        self.balance = QCheckBox("Even out brightness and colour between images")
        self.balance.setChecked(True)
        layout.addWidget(self.balance)
        note = QLabel(
            "Overlapping images are compared to remove exposure changes, lens shading and "
            "the sun's bright spot." if has_photos else
            "The original images are missing from this run, so brightness is evened out "
            "from the ortho alone.")
        note.setWordWrap(True)
        note.setContentsMargins(22, 0, 0, 0)
        layout.addWidget(note)
        form = QFormLayout()
        form.setContentsMargins(22, 0, 0, 8)
        self.strength = QSpinBox()
        self.strength.setRange(10, 100)
        self.strength.setSingleStep(10)
        self.strength.setValue(100)
        self.strength.setSuffix(" %")
        form.addRow("Strength:", self.strength)
        layout.addLayout(form)

        self.fill = QCheckBox("Fill gaps")
        self.fill.setChecked(True)
        layout.addWidget(self.fill)
        note = QLabel(
            "Gaps are filled from the images wherever an image saw that ground. "
            "Any remaining gap is filled with texture borrowed from its surroundings.")
        note.setWordWrap(True)
        note.setContentsMargins(22, 0, 0, 0)
        layout.addWidget(note)
        form = QFormLayout()
        form.setContentsMargins(22, 0, 0, 8)
        self.gap = QSpinBox()
        self.gap.setRange(0, 2000)
        self.gap.setSingleStep(10)
        self.gap.setValue(100)
        self.gap.setSuffix(" m")
        self.gap.setSpecialValueText("All enclosed gaps")
        self.gap.setToolTip("Largest gap to fill. Set to 0 to fill every gap enclosed by imagery.")
        form.addRow("Largest gap:", self.gap)
        layout.addLayout(form)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        self.ok = buttons.button(QDialogButtonBox.Ok)
        self.ok.setText("Clean up")
        make_primary(buttons.button(QDialogButtonBox.Ok))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.balance.toggled.connect(self.update_state)
        self.fill.toggled.connect(self.update_state)
        self.update_state()

    def update_state(self):
        self.strength.setEnabled(self.balance.isChecked())
        self.gap.setEnabled(self.fill.isChecked())
        self.ok.setEnabled(self.balance.isChecked() or self.fill.isChecked())

    def options(self):
        return {"balance": self.balance.isChecked(), "strength": self.strength.value() / 100,
                "fill": self.fill.isChecked(), "gap": float(self.gap.value())}
