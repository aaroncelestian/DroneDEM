#!/usr/bin/env python3
"""Settings that the DroneDEM window actually uses."""

from pathlib import Path

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QDoubleSpinBox,
                               QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLineEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

import reconstruction_runner as runner
from gui_support import match_fields, make_primary


class SettingsDialog(QDialog):
    """Application settings that change startup, closing, defaults and paths."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.settings = QSettings("DroneDEM", "MainApp")
        self.setWindowTitle("DroneDEM settings")
        self.setMinimumSize(520, 360)
        self.setModal(True)
        layout = QVBoxLayout(self)

        general = QGroupBox("General")
        form = QFormLayout(general)
        self.auto_load_check = QCheckBox("Open the last project when DroneDEM starts")
        self.confirm_close_check = QCheckBox("Ask before closing")
        self.max_log_spin = QSpinBox()
        self.max_log_spin.setRange(100, 10000)
        form.addRow(self.auto_load_check)
        form.addRow(self.confirm_close_check)
        form.addRow("Keep this many log lines:", self.max_log_spin)
        layout.addWidget(general)

        defaults = QGroupBox("Build defaults")
        form = QFormLayout(defaults)
        self.quality_combo = QComboBox()
        for key, info in runner.QUALITY_INFO.items():
            self.quality_combo.addItem(info["label"], key)
        self.dem_spin = QSpinBox()
        self.dem_spin.setRange(2, 200)
        self.dem_spin.setSuffix(" cm")
        self.ortho_spin = QSpinBox()
        self.ortho_spin.setRange(2, 200)
        self.ortho_spin.setSuffix(" cm")
        form.addRow("Point cloud:", self.quality_combo)
        form.addRow("DEM resolution:", self.dem_spin)
        form.addRow("Ortho resolution:", self.ortho_spin)
        layout.addWidget(defaults)

        paths = QGroupBox("Folders")
        form = QFormLayout(paths)
        form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.project_dir_edit = self._path_row(form, "Default project folder:")
        self.runs_dir_edit = self._path_row(form, "Reconstruction runs folder:")
        self.openmvs_edit = self._path_row(form, "OpenMVS folder:", directory=True)
        layout.addWidget(paths)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        make_primary(buttons.button(QDialogButtonBox.Ok))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.load_settings()

    def _path_row(self, form, label, directory=True):
        row = QWidget()
        layout = QHBoxLayout(row)
        layout.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit()
        browse = QPushButton("Browse")
        browse.clicked.connect(lambda: self._browse(edit, directory))
        layout.addWidget(edit, 1)
        layout.addWidget(browse)
        match_fields(edit, browse)
        form.addRow(label, row)
        return edit

    def _browse(self, edit, directory):
        if directory:
            path = QFileDialog.getExistingDirectory(self, "Select folder", edit.text())
        else:
            path, _ = QFileDialog.getOpenFileName(self, "Select file", edit.text())
        if path:
            edit.setText(path)

    def load_settings(self):
        self.auto_load_check.setChecked(self.settings.value("general/auto_load", True, type=bool))
        self.confirm_close_check.setChecked(
            self.settings.value("general/confirm_close", False, type=bool))
        self.max_log_spin.setValue(self.settings.value("general/max_log_entries", 1000, type=int))
        quality = str(self.settings.value("defaults/quality", runner.DEFAULT_OPTIONS["quality"]))
        index = self.quality_combo.findData(quality)
        self.quality_combo.setCurrentIndex(index if index >= 0 else self.quality_combo.findData("high"))
        self.dem_spin.setValue(self.settings.value("defaults/dem_cm", runner.DEFAULT_OPTIONS["dem_cm"], type=int))
        self.ortho_spin.setValue(
            self.settings.value("defaults/ortho_cm", runner.DEFAULT_OPTIONS["ortho_cm"], type=int))
        self.project_dir_edit.setText(self.settings.value(
            "paths/default_project_dir", str(Path.home() / "DroneDEM_Projects")))
        self.runs_dir_edit.setText(self.settings.value("paths/runs_dir", str(runner.RUNS_DIR)))
        self.openmvs_edit.setText(self.settings.value("tools/openmvs_path", ""))

    def save_settings(self):
        self.settings.setValue("general/auto_load", self.auto_load_check.isChecked())
        self.settings.setValue("general/confirm_close", self.confirm_close_check.isChecked())
        self.settings.setValue("general/max_log_entries", self.max_log_spin.value())
        self.settings.setValue("defaults/quality", self.quality_combo.currentData())
        self.settings.setValue("defaults/dem_cm", self.dem_spin.value())
        self.settings.setValue("defaults/ortho_cm", self.ortho_spin.value())
        self.settings.setValue("paths/default_project_dir", self.project_dir_edit.text().strip())
        self.settings.setValue("paths/runs_dir", self.runs_dir_edit.text().strip())
        self.settings.setValue("tools/openmvs_path", self.openmvs_edit.text().strip())

    def accept(self):
        self.save_settings()
        super().accept()
